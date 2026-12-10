"""Train the ALIGNN hull-distance predictor and score both candidate pools.

The paper's filtering stage: an ALIGNN model is trained on DFT-relaxed
structures to predict the DFT distance to the convex hull, the best epoch is
chosen on a validation split, and every candidate is scored. The candidates
with the lowest predicted hull distance are the ones sent to DFT validation
(the evaluator applies the fixed validation budget to these predictions).

Usage (reference run):
    python -m method.train_alignn --name alignn_filter --seed 42

Outputs in checkpoints/<name>/: train_pool_predictions.json,
test_pool_predictions.json, model.pt (best validation epoch), run_info.json.
Training is bounded by epochs only (no wall-clock limit) and resumes from
checkpoints/<name>/resume.pt if the job is interrupted.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.alexandria import load_training_set
from data.pools import load_pool, write_predictions
from method.alignn import ALIGNN, ALIGNNConfig, GPUGraphSet
from method.graphs import build_bundle

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "checkpoints" / "_cache"
VAL_FRACTION = 0.05
SPLIT_SEED = 20251211  # fixed train/validation split shared by every run


def load_graphs(workers: int | None = None):
    train_rows = load_training_set()
    train_bundle = build_bundle(train_rows, CACHE / "graphs_train_shard.npz", workers)
    targets = np.array([r["e_above_hull"] for r in train_rows], dtype=np.float32)
    pools = {}
    for pool in ("train", "test"):
        cands = load_pool(pool)
        pools[pool] = ([c["id"] for c in cands], build_bundle(cands, CACHE / f"graphs_{pool}_pool.npz", workers))
    return train_bundle, targets, pools


@torch.no_grad()
def predict(model, gset: GPUGraphSet, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, gset.n, batch_size):
        idx = np.arange(start, min(start + batch_size, gset.n))
        out.append(model(gset.batch(idx)).float().cpu().numpy())
    return np.concatenate(out)


def _gather(values: np.ndarray, counts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Concatenate the per-structure segments `idx` of a CSR array."""
    ptr = np.concatenate([[0], np.cumsum(counts)])
    sel = counts[idx]
    starts = np.repeat(ptr[idx], sel)
    local = np.arange(int(sel.sum())) - np.repeat(np.cumsum(sel) - sel, sel)
    return values[starts + local]


def subset(bundle, idx: np.ndarray):
    """GraphBundle restricted to structures `idx` (in that order)."""
    from method.graphs import GraphBundle

    return GraphBundle(
        n_atoms=bundle.n_atoms[idx], n_edges=bundle.n_edges[idx], n_angles=bundle.n_angles[idx],
        z=_gather(bundle.z, bundle.n_atoms, idx),
        edge_src=_gather(bundle.edge_src, bundle.n_edges, idx),
        edge_dst=_gather(bundle.edge_dst, bundle.n_edges, idx),
        edge_vec=_gather(bundle.edge_vec, bundle.n_edges, idx),
        angle_e1=_gather(bundle.angle_e1, bundle.n_angles, idx),
        angle_e2=_gather(bundle.angle_e2, bundle.n_angles, idx),
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True, help="method directory under checkpoints/")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200, help="paper: 200 epochs, best by validation")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--alignn-layers", type=int, default=4)
    p.add_argument("--gcn-layers", type=int, default=4)
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="use a random fraction of the training structures (ablation)")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps")
    p.add_argument("--out-root", default=str(ROOT / "checkpoints"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default=None, help="torch device, e.g. cuda:1 (default: cuda if available)")
    args = p.parse_args(argv)

    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    train_bundle, targets, pools = load_graphs(args.workers)
    split_rng = np.random.default_rng(SPLIT_SEED)
    perm = split_rng.permutation(len(targets))
    n_val = int(round(VAL_FRACTION * len(targets)))
    val_idx, fit_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    if args.train_fraction < 1.0:
        frac_rng = np.random.default_rng(args.seed + 1000)
        keep = int(round(args.train_fraction * len(fit_idx)))
        fit_idx = np.sort(frac_rng.choice(fit_idx, size=keep, replace=False))
    need_angles = args.alignn_layers > 0
    fit_set = GPUGraphSet(subset(train_bundle, fit_idx), device, need_angles)
    val_set = GPUGraphSet(subset(train_bundle, val_idx), device, need_angles)
    y_fit = torch.as_tensor(targets[fit_idx], device=device)
    y_val = targets[val_idx]
    print(f"[{args.name}] fit={len(fit_idx)} val={len(val_idx)} device={device} "
          f"graphs ready in {time.time() - t0:.0f}s", flush=True)

    cfg = ALIGNNConfig(hidden=args.hidden, alignn_layers=args.alignn_layers, gcn_layers=args.gcn_layers)
    model = ALIGNN(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(fit_idx) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch
    )
    rng = np.random.default_rng(args.seed)
    best = {"val_mae_meV": math.inf, "epoch": -1}
    history: list[dict] = []
    start_epoch = 0
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        best, start_epoch = state["best"], state["epoch"] + 1
        history = state.get("history", [])
        print(f"[{args.name}] resumed at epoch {start_epoch}", flush=True)

    steps = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t_ep = time.time()
        order = rng.permutation(len(fit_idx))
        total = torch.zeros((), device=device)
        n_steps = 0
        for i in range(steps_per_epoch):
            idx = order[i * args.batch_size:(i + 1) * args.batch_size]
            pred = model(fit_set.batch(idx))
            loss = F.l1_loss(pred, y_fit[torch.as_tensor(idx, device=device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
            steps += 1
            n_steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        train_mae = 1000.0 * float(total) / max(1, n_steps)
        val_pred = np.clip(predict(model, val_set), 0.0, None)
        val_mae = 1000.0 * float(np.mean(np.abs(val_pred - y_val)))
        dt = time.time() - t_ep
        history.append({"epoch": epoch, "train_l1_meV": train_mae, "val_mae_meV": val_mae, "seconds": dt})
        print(f"[{args.name}] epoch {epoch}: train L1 {train_mae:.1f} meV/atom, "
              f"val MAE {val_mae:.1f} meV/atom ({dt:.0f}s)", flush=True)
        if val_mae < best["val_mae_meV"]:
            best = {"val_mae_meV": val_mae, "epoch": epoch}
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, out / "model.pt")
        torch.save({
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "best": best, "epoch": epoch, "history": history,
        }, resume)
        if args.max_steps and steps >= args.max_steps:
            break

    # score both candidate pools with the best-validation model
    model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=False)["state_dict"])
    for pool, (ids, bundle) in pools.items():
        gset = GPUGraphSet(bundle, device, need_angles)
        pred = np.clip(predict(model, gset), 0.0, None)  # a hull distance is never negative
        write_predictions(out, pool, dict(zip(ids, pred.tolist())))
        del gset
    info = {
        "method": "ALIGNN hull-distance filter",
        "args": vars(args), "config": cfg.to_dict(),
        "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)),
        "best": best, "history": history, "wall_seconds": time.time() - t0,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    resume.unlink(missing_ok=True)
    print(f"[{args.name}] done: best val MAE {best['val_mae_meV']:.1f} meV/atom "
          f"at epoch {best['epoch']}", flush=True)


if __name__ == "__main__":
    main()
