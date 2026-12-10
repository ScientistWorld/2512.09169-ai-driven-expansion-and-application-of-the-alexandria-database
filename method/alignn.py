"""ALIGNN: Atomistic Line Graph Neural Network (Choudhary & DeCost 2021).

Pure-PyTorch re-implementation of the ALIGNN architecture used by the paper
to predict the DFT distance to the convex hull (default ALIGNN configuration):

* atom embedding -> hidden (256); bond length -> 80 RBFs on [0, 8] Å -> MLP
  64 -> 256; bond-angle cosine -> 40 RBFs on [-1, 1] -> MLP 64 -> 256;
* 4 ALIGNN layers, each an edge-gated graph convolution on the atomistic graph
  (atoms = nodes, bonds = edges) followed by an edge-gated graph convolution on
  the line graph (bonds = nodes, angles = edges);
* 4 further edge-gated graph convolutions on the atomistic graph;
* average pooling over atoms and a linear output.

Atoms are embedded with a learned per-element embedding instead of the
92-dimensional CGCNN one-hot table (both are fixed per element).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ALIGNNConfig:
    hidden: int = 256
    embedding: int = 64
    edge_bins: int = 80
    angle_bins: int = 40
    alignn_layers: int = 4
    gcn_layers: int = 4
    n_elements: int = 120

    def to_dict(self) -> dict:
        return asdict(self)


class RBFExpansion(nn.Module):
    def __init__(self, vmin: float, vmax: float, bins: int):
        super().__init__()
        centers = torch.linspace(vmin, vmax, bins)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / float((centers[1:] - centers[:-1]).mean())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (x.unsqueeze(-1) - self.centers) ** 2)


def mlp_layer(fin: int, fout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(fin, fout), nn.BatchNorm1d(fout), nn.SiLU())


class EdgeGatedGraphConv(nn.Module):
    """Residual edge-gated graph convolution (ALIGNN's EdgeGatedGraphConv)."""

    def __init__(self, features: int):
        super().__init__()
        self.src_gate = nn.Linear(features, features)
        self.dst_gate = nn.Linear(features, features)
        self.edge_gate = nn.Linear(features, features)
        self.bn_edges = nn.BatchNorm1d(features)
        self.src_update = nn.Linear(features, features)
        self.dst_update = nn.Linear(features, features)
        self.bn_nodes = nn.BatchNorm1d(features)

    def forward(self, src, dst, x, y):
        # edge gates from both end nodes and the edge itself
        m = self.src_gate(x)[src] + self.dst_gate(x)[dst] + self.edge_gate(y)
        sigma = torch.sigmoid(m)
        bh = self.dst_update(x)[src] * sigma
        sum_sigma_h = torch.zeros_like(x).index_add_(0, dst, bh)
        sum_sigma = torch.zeros_like(x).index_add_(0, dst, sigma)
        h = sum_sigma_h / (sum_sigma + 1e-6)
        x_new = F.silu(self.bn_nodes(self.src_update(x) + h))
        y_new = F.silu(self.bn_edges(m))
        return x + x_new, y + y_new


class ALIGNNConv(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.node_update = EdgeGatedGraphConv(features)
        self.edge_update = EdgeGatedGraphConv(features)

    def forward(self, g_src, g_dst, lg_src, lg_dst, x, y, z):
        x, m = self.node_update(g_src, g_dst, x, y)
        y, z = self.edge_update(lg_src, lg_dst, m, z)
        return x, y, z


class ALIGNN(nn.Module):
    def __init__(self, cfg: ALIGNNConfig):
        super().__init__()
        self.cfg = cfg
        h, e = cfg.hidden, cfg.embedding
        self.atom_embedding = nn.Embedding(cfg.n_elements, h)
        self.edge_embedding = nn.Sequential(
            RBFExpansion(0.0, 8.0, cfg.edge_bins), mlp_layer(cfg.edge_bins, e), mlp_layer(e, h)
        )
        self.angle_embedding = nn.Sequential(
            RBFExpansion(-1.0, 1.0, cfg.angle_bins), mlp_layer(cfg.angle_bins, e), mlp_layer(e, h)
        )
        self.alignn_layers = nn.ModuleList(ALIGNNConv(h) for _ in range(cfg.alignn_layers))
        self.gcn_layers = nn.ModuleList(EdgeGatedGraphConv(h) for _ in range(cfg.gcn_layers))
        self.fc = nn.Linear(h, 1)

    def forward(self, b: dict) -> torch.Tensor:
        vec = b["vec"]
        x = self.atom_embedding(b["z"])
        y = self.edge_embedding(vec.norm(dim=1))
        if len(self.alignn_layers):
            r1 = -vec[b["lg_src"]]
            r2 = vec[b["lg_dst"]]
            cos = (r1 * r2).sum(1) / (r1.norm(dim=1) * r2.norm(dim=1)).clamp_min(1e-8)
            z = self.angle_embedding(cos.clamp(-1.0, 1.0))
            for layer in self.alignn_layers:
                x, y, z = layer(b["src"], b["dst"], b["lg_src"], b["lg_dst"], x, y, z)
        for layer in self.gcn_layers:
            x, y = layer(b["src"], b["dst"], x, y)
        pooled = torch.zeros(b["n_graphs"], x.shape[1], device=x.device, dtype=x.dtype)
        pooled.index_add_(0, b["graph"], x)
        pooled = pooled / b["n_atoms"].unsqueeze(1).to(x.dtype)
        return self.fc(pooled).squeeze(-1)


def _segment_arange(starts: torch.Tensor, counts: torch.Tensor, total: int):
    offsets = torch.cumsum(counts, 0) - counts
    local = torch.arange(total, device=counts.device) - torch.repeat_interleave(
        offsets, counts, output_size=total
    )
    return torch.repeat_interleave(starts, counts, output_size=total) + local


class GPUGraphSet:
    """A GraphBundle resident on the GPU, with fast batch assembly."""

    def __init__(self, bundle, device: torch.device, need_angles: bool = True):
        t = lambda a, dtype=None: torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=dtype)
        self.device = device
        self.n = len(bundle)
        self.n_atoms = t(bundle.n_atoms, torch.long)
        self.n_edges = t(bundle.n_edges, torch.long)
        self.n_angles = t(bundle.n_angles, torch.long)
        self.atom_ptr = torch.cumsum(self.n_atoms, 0) - self.n_atoms
        self.edge_ptr = torch.cumsum(self.n_edges, 0) - self.n_edges
        self.angle_ptr = torch.cumsum(self.n_angles, 0) - self.n_angles
        self.z = t(bundle.z, torch.long)
        self.edge_src = t(bundle.edge_src)
        self.edge_dst = t(bundle.edge_dst)
        self.edge_vec = t(bundle.edge_vec, torch.float32)
        self.need_angles = need_angles
        if need_angles:
            self.angle_e1 = t(bundle.angle_e1)
            self.angle_e2 = t(bundle.angle_e2)
        # host copies of the sizes, to size the gathers without device syncs
        self._h_atoms = bundle.n_atoms
        self._h_edges = bundle.n_edges
        self._h_angles = bundle.n_angles

    def batch(self, idx: np.ndarray) -> dict:
        idx_h = np.asarray(idx)
        idx_t = torch.as_tensor(idx_h, device=self.device, dtype=torch.long)
        na, ne = self.n_atoms[idx_t], self.n_edges[idx_t]
        tot_a, tot_e = int(self._h_atoms[idx_h].sum()), int(self._h_edges[idx_h].sum())
        atom_idx = _segment_arange(self.atom_ptr[idx_t], na, tot_a)
        edge_idx = _segment_arange(self.edge_ptr[idx_t], ne, tot_e)
        a_off = torch.cumsum(na, 0) - na
        e_off = torch.cumsum(ne, 0) - ne
        a_off_e = torch.repeat_interleave(a_off, ne, output_size=tot_e)
        out = {
            "z": self.z[atom_idx],
            "src": self.edge_src[edge_idx].long() + a_off_e,
            "dst": self.edge_dst[edge_idx].long() + a_off_e,
            "vec": self.edge_vec[edge_idx],
            "graph": torch.repeat_interleave(
                torch.arange(len(idx_h), device=self.device), na, output_size=tot_a
            ),
            "n_atoms": na,
            "n_graphs": len(idx_h),
        }
        if self.need_angles:
            ng = self.n_angles[idx_t]
            tot_g = int(self._h_angles[idx_h].sum())
            angle_idx = _segment_arange(self.angle_ptr[idx_t], ng, tot_g)
            e_off_g = torch.repeat_interleave(e_off, ng, output_size=tot_g)
            out["lg_src"] = self.angle_e1[angle_idx].long() + e_off_g
            out["lg_dst"] = self.angle_e2[angle_idx].long() + e_off_g
        return out
