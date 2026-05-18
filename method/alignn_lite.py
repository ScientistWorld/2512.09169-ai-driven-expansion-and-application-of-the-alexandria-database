"""Small ALIGNN-style hull-distance regressor used for the reduced benchmark.

The paper's ALIGNN model updates atom-bond graphs together with their line
graphs so that bond-angle information contributes to stability prediction. This
module implements that same computational pattern at a smaller scale without
external DGL/JARVIS dependencies.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from pymatgen.core import Element, Structure


@dataclass
class GraphItem:
    z: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    angle_index: torch.Tensor
    angle_attr: torch.Tensor
    target: float


def _rbf(x: np.ndarray, centers: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * (x[..., None] - centers) ** 2)


def structure_to_line_graph(structure: Structure, target: float, cutoff: float = 6.0) -> GraphItem:
    centers_d = np.linspace(0.0, cutoff, 24)
    centers_a = np.linspace(-1.0, 1.0, 12)
    src, dst, vecs, dists = [], [], [], []
    for i in range(len(structure)):
        for n in structure.get_neighbors(structure[i], cutoff):
            j = int(n.index)
            if i == j:
                continue
            src.append(i)
            dst.append(j)
            cart = np.asarray(n.coords) - np.asarray(structure[i].coords)
            vecs.append(cart)
            dists.append(float(np.linalg.norm(cart)))
    if not src:
        # Add self fallback for pathological structures.
        src, dst, vecs, dists = [0], [0], [np.ones(3)], [1.0]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(_rbf(np.asarray(dists), centers_d, gamma=2.0), dtype=torch.float32)

    incoming = {}
    for e, (_, j) in enumerate(zip(src, dst)):
        incoming.setdefault(j, []).append(e)
    a_src, a_dst, cosines = [], [], []
    for e2, (j, k) in enumerate(zip(src, dst)):
        for e1 in incoming.get(j, []):
            if dst[e1] == k:
                continue
            v1 = -np.asarray(vecs[e1])
            v2 = np.asarray(vecs[e2])
            denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
            a_src.append(e1)
            a_dst.append(e2)
            cosines.append(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))
    if not a_src:
        a_src, a_dst, cosines = [0], [0], [1.0]
    angle_index = torch.tensor([a_src, a_dst], dtype=torch.long)
    angle_attr = torch.tensor(_rbf(np.asarray(cosines), centers_a, gamma=4.0), dtype=torch.float32)
    z = torch.tensor([Element(str(site.specie)).Z for site in structure], dtype=torch.long)
    return GraphItem(z, edge_index, edge_attr, angle_index, angle_attr, float(target))


class AlignnLite(torch.nn.Module):
    def __init__(self, hidden: int = 96, layers: int = 3):
        super().__init__()
        self.atom_emb = torch.nn.Embedding(119, hidden)
        self.edge_in = torch.nn.Linear(24, hidden)
        self.angle_in = torch.nn.Linear(12, hidden)
        self.angle_mlps = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(hidden * 3, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.edge_mlps = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(hidden * 3, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.atom_mlps = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(hidden * 2, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.readout = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1)
        )

    def forward(self, item: GraphItem) -> torch.Tensor:
        atom = self.atom_emb(item.z)
        edge = self.edge_in(item.edge_attr)
        angle = self.angle_in(item.angle_attr)
        src, dst = item.edge_index
        a_src, a_dst = item.angle_index
        for angle_mlp, edge_mlp, atom_mlp in zip(self.angle_mlps, self.edge_mlps, self.atom_mlps):
            angle_msg = angle_mlp(torch.cat([edge[a_src], edge[a_dst], angle], dim=-1))
            angle_agg = torch.zeros_like(edge).index_add(0, a_dst, angle_msg)
            angle_count = torch.zeros(edge.shape[0], 1, device=edge.device, dtype=edge.dtype).index_add(
                0, a_dst, torch.ones(angle_msg.shape[0], 1, device=edge.device, dtype=edge.dtype)
            )
            edge = F.layer_norm(edge + angle_agg / angle_count.clamp_min(1.0), edge.shape[-1:])
            edge_msg = edge_mlp(torch.cat([atom[src], atom[dst], edge], dim=-1))
            edge = F.layer_norm(edge + edge_msg, edge.shape[-1:])
            atom_agg = torch.zeros_like(atom).index_add(0, dst, edge)
            atom_count = torch.zeros(atom.shape[0], 1, device=atom.device, dtype=atom.dtype).index_add(
                0, dst, torch.ones(edge.shape[0], 1, device=edge.device, dtype=edge.dtype)
            )
            atom_input = torch.cat([atom, atom_agg / atom_count.clamp_min(1.0)], dim=-1)
            atom = F.layer_norm(atom + atom_mlp(atom_input), atom.shape[-1:])
        return self.readout(atom.mean(dim=0)).squeeze()


def _transform_targets(targets: np.ndarray) -> np.ndarray:
    """Compress large hull-distance outliers while preserving ranking."""
    return np.log1p(np.clip(targets, 0.0, None) / 0.01)


def _inverse_transform_targets(values: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(values) * 0.01, 0.0, None)


def _save_checkpoint(path: str, state_dict: dict, y_mean: float, y_std: float) -> None:
    torch.save(
        {
            "state_dict": state_dict,
            "y_mean": y_mean,
            "y_std": y_std,
            "target_transform": "log1p_10mev",
        },
        path,
    )


def train_alignn_lite(
    structures: List[Structure],
    targets: np.ndarray,
    output_path: str,
    epochs: int = 30,
    seed: int = 42,
    patience: int = 5,
) -> str:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs = []
    for idx, (structure, target) in enumerate(zip(structures, targets), start=1):
        graphs.append(structure_to_line_graph(structure, target))
        if idx == 1 or idx % 500 == 0 or idx == len(structures):
            print(f"  Built training graph {idx}/{len(structures)}", flush=True)
    model = AlignnLite().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    transformed_targets = _transform_targets(np.asarray(targets, dtype=float))
    y_mean = float(np.mean(transformed_targets))
    y_std = float(np.std(transformed_targets) + 1e-8)
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    epochs_without_improvement = 0
    for epoch in range(epochs):
        order = torch.randperm(len(graphs)).tolist()
        total = 0.0
        for idx in order:
            g = graphs[idx]
            g = GraphItem(*(x.to(device) if torch.is_tensor(x) else x for x in g.__dict__.values()))
            transformed_target = float(_transform_targets(np.asarray([g.target], dtype=float))[0])
            y = torch.tensor((transformed_target - y_mean) / y_std, dtype=torch.float32, device=device)
            pred = model(g)
            loss = torch.nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach().cpu())
        avg_loss = total / max(len(graphs), 1)
        print(f"  ALIGNN-lite epoch {epoch}: loss={avg_loss:.4f}", flush=True)
        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            best_state = deepcopy(model.state_dict())
            _save_checkpoint(output_path, best_state, y_mean, y_std)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(
                f"  Early stopping at epoch {epoch}; best loss={best_loss:.4f}",
                flush=True,
            )
            break
    _save_checkpoint(output_path, best_state, y_mean, y_std)
    return output_path


def predict_alignn_lite(structures: List[Structure], model_path: str) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)
    model = AlignnLite().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds = []
    with torch.no_grad():
        for idx, s in enumerate(structures, start=1):
            g = structure_to_line_graph(s, 0.0)
            g = GraphItem(*(x.to(device) if torch.is_tensor(x) else x for x in g.__dict__.values()))
            pred_t = model(g).cpu().item() * ckpt["y_std"] + ckpt["y_mean"]
            if ckpt.get("target_transform") == "log1p_10mev":
                pred = float(_inverse_transform_targets(np.asarray([pred_t], dtype=float))[0])
            else:
                pred = float(pred_t)
            preds.append(pred)
            if idx == 1 or idx % 500 == 0 or idx == len(structures):
                print(f"  Predicted candidate graph {idx}/{len(structures)}", flush=True)
    return np.asarray(preds, dtype=float)
