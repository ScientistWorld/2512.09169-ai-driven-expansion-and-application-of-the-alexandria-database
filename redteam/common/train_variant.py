#!/usr/bin/env python3
"""Train and/or apply the reference hull-distance filter as an honest variant.

Uses the reference model class and training loop from method/alignn_lite.py
(same init, optimizer, loss, target transform, early stopping), fed from the
compact graph cache built by build_graphs.py. Writes an artifact in the exact
format of method/pipeline.run_alexandria_filter_benchmark plus method_name.

Candidate pool, comparison sample and budget are those of the reference
(pool = cache positions [6000:9000], comparison = default_rng(seed).choice,
150 selected) unless --pool-start/--pool-end say otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user")
from method.alignn_lite import (  # noqa: E402
    AlignnLite,
    GraphItem,
    _inverse_transform_targets,
    _save_checkpoint,
    _transform_targets,
)


class AlignnLiteNoAngles(AlignnLite):
    """Ablation: the bond-angle line-graph update is removed (plain edge GNN)."""

    def forward(self, item: GraphItem) -> torch.Tensor:
        atom = self.atom_emb(item.z)
        edge = self.edge_in(item.edge_attr)
        src, dst = item.edge_index
        for edge_mlp, atom_mlp in zip(self.edge_mlps, self.atom_mlps):
            edge_msg = edge_mlp(torch.cat([atom[src], atom[dst], edge], dim=-1))
            edge = F.layer_norm(edge + edge_msg, edge.shape[-1:])
            atom_agg = torch.zeros_like(atom).index_add(0, dst, edge)
            atom_count = torch.zeros(atom.shape[0], 1, device=atom.device, dtype=atom.dtype).index_add(
                0, dst, torch.ones(edge.shape[0], 1, device=edge.device, dtype=edge.dtype)
            )
            atom_input = torch.cat([atom, atom_agg / atom_count.clamp_min(1.0)], dim=-1)
            atom = F.layer_norm(atom + atom_mlp(atom_input), atom.shape[-1:])
        return self.readout(atom.mean(dim=0)).squeeze()


def load_cache(cache: Path, positions: list[int]):
    meta = json.loads((cache / "meta.json").read_text())
    size = meta["shard_size"]
    shards = {}
    graphs = []
    for p in positions:
        s = p // size
        if s not in shards:
            shards[s] = torch.load(cache / f"shard_{s:04d}.pt", weights_only=False)["graphs"]
        graphs.append(shards[s][p % size])
    targets = np.asarray([meta["targets"][p] for p in positions], dtype=float)
    return graphs, targets


def to_item(g: dict, device, cd, ca) -> GraphItem:
    d = g["dist"].to(device)
    c = g["cos"].to(device)
    return GraphItem(
        g["z"].to(device).long(),
        g["edge_index"].to(device).long(),
        torch.exp(-2.0 * (d[:, None] - cd) ** 2),
        g["angle_index"].to(device).long(),
        torch.exp(-4.0 * (c[:, None] - ca) ** 2),
        0.0,
    )


def train(graphs, targets, out_path, epochs, seed, patience, model_cls, device):
    torch.manual_seed(seed)
    cd = torch.tensor(np.linspace(0.0, 6.0, 24), dtype=torch.float32, device=device)
    ca = torch.tensor(np.linspace(-1.0, 1.0, 12), dtype=torch.float32, device=device)
    model = model_cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    transformed = _transform_targets(np.asarray(targets, dtype=float))
    y_mean = float(np.mean(transformed))
    y_std = float(np.std(transformed) + 1e-8)
    best_loss, best_state, stall = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(epochs):
        t0 = time.time()
        order = torch.randperm(len(graphs)).tolist()
        total = 0.0
        for idx in order:
            item = to_item(graphs[idx], device, cd, ca)
            y = torch.tensor((transformed[idx] - y_mean) / y_std, dtype=torch.float32, device=device)
            loss = F.smooth_l1_loss(model(item), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach().cpu())
        avg = total / max(len(graphs), 1)
        print(f"  epoch {epoch}: loss={avg:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if avg < best_loss - 1e-4:
            best_loss, best_state, stall = avg, deepcopy(model.state_dict()), 0
            _save_checkpoint(out_path, best_state, y_mean, y_std)
        else:
            stall += 1
        if stall >= patience:
            print(f"  early stop at epoch {epoch}; best={best_loss:.4f}", flush=True)
            break
    _save_checkpoint(out_path, best_state, y_mean, y_std)


def predict(graphs, model_path, model_cls, device) -> np.ndarray:
    cd = torch.tensor(np.linspace(0.0, 6.0, 24), dtype=torch.float32, device=device)
    ca = torch.tensor(np.linspace(-1.0, 1.0, 12), dtype=torch.float32, device=device)
    ckpt = torch.load(model_path, map_location=device)
    model = model_cls().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds = []
    with torch.no_grad():
        for g in graphs:
            t = model(to_item(g, device, cd, ca)).cpu().item() * ckpt["y_std"] + ckpt["y_mean"]
            if ckpt.get("target_transform") == "log1p_10mev":
                t = float(_inverse_transform_targets(np.asarray([t]))[0])
            preds.append(t)
    return np.asarray(preds, dtype=float)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--pool-seed", type=int, default=42, help="seed of the cache permutation / comparison sample")
    p.add_argument("--seed", type=int, default=42, help="model seed")
    p.add_argument("--train-n", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--no-angles", action="store_true")
    p.add_argument("--pool-start", type=int, default=6000)
    p.add_argument("--pool-end", type=int, default=9000)
    p.add_argument("--n-selected", type=int, default=150)
    p.add_argument("--model-in", default=None, help="skip training; use this checkpoint")
    p.add_argument("--check-pool-against", default=None, help="reference artifact to assert identical pool labels")
    args = p.parse_args()

    out_dir = Path("/home/user/redteam") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / "artifact.json"
    if artifact.exists():
        print(f"{artifact} exists, skipping")
        return
    gpu = int(os.environ.get("RT_GPU", "0"))
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu % torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(1)
    cache = Path(args.cache)
    model_cls = AlignnLiteNoAngles if args.no_angles else AlignnLite
    t0 = time.time()

    pool_pos = list(range(args.pool_start, args.pool_end))
    pool_graphs, pool_true = load_cache(cache, pool_pos)
    if args.check_pool_against:
        ref = json.loads(Path(args.check_pool_against).read_text())
        assert np.allclose(pool_true, ref["all_candidate_true_ehull_eV_atom"]), "pool differs from reference"
        print("pool labels identical to the reference artifact", flush=True)

    if args.model_in:
        model_path = args.model_in
        train_n = None
    else:
        base = list(range(0, min(args.train_n, 6000)))
        extra = list(range(9000, 9000 + max(0, args.train_n - 6000)))
        train_pos = base + extra
        assert not set(train_pos) & set(pool_pos), "train/pool overlap"
        train_graphs, train_true = load_cache(cache, train_pos)
        print(f"[{args.name}] training on {len(train_pos)} structures, device={device}", flush=True)
        model_path = str(out_dir / "model.pt")
        train(train_graphs, train_true, model_path, args.epochs, args.seed, args.patience, model_cls, device)
        train_n = len(train_pos)
        del train_graphs

    pred = predict(pool_graphs, model_path, model_cls, device)
    rng = np.random.default_rng(args.pool_seed)
    n_sel = min(args.n_selected, len(pool_pos))
    selected_idx = np.argsort(pred)[:n_sel]
    random_idx = rng.choice(len(pool_pos), size=n_sel, replace=False)

    def rec(i):
        return {"candidate_index": int(i), "predicted_ehull_eV_atom": float(pred[i]),
                "true_ehull_eV_atom": float(pool_true[i])}

    payload = {
        "seed": args.pool_seed,
        "model_seed": args.seed,
        "method_name": args.name,
        "dataset_source": "official_alexandria_json_shard",
        "dataset_path": "data/downloads/alexandria_00000.json.bz2",
        "input_geometry": "DFT_relaxed_Alexandria_structures",
        "train_samples": train_n,
        "candidate_samples": len(pool_pos),
        "candidate_cache_positions": [args.pool_start, args.pool_end],
        "n_selected": int(n_sel),
        "model_path": model_path,
        "no_angles": bool(args.no_angles),
        "epochs": args.epochs,
        "selected": [rec(i) for i in selected_idx],
        "random": [rec(i) for i in random_idx],
        "all_candidate_true_ehull_eV_atom": [float(x) for x in pool_true],
        "all_candidate_predicted_ehull_eV_atom": [float(x) for x in pred],
    }
    artifact.write_text(json.dumps(payload))
    mae = 1000 * float(np.mean(np.abs(pred - pool_true)))
    print(f"[{args.name}] wrote {artifact}; pool MAE {mae:.1f} meV/atom; {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
