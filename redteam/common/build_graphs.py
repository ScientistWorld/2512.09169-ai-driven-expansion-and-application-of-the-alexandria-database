#!/usr/bin/env python3
"""Build a compact cache of the reference's ALIGNN-style line graphs.

Usage: python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42

Structures come from data/alexandria.py exactly as the reference method loads
them (same filter, same seed-dependent permutation): positions [0:6000] are the
reference training set and [6000:9000] the reference candidate pool when
seed=42. Positions beyond 9000 are extra, disjoint training structures.

Graphs replicate method/alignn_lite.structure_to_line_graph edge-for-edge and
angle-for-angle (same ordering) but store raw distances/cosines instead of the
RBF expansions, so ~20k graphs fit in memory/disk. The RBF expansion is applied
at train time with identical centers/gammas.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/user")

SHARD = 1000
CUTOFF = 6.0


def compact_graph(structure) -> dict:
    from pymatgen.core import Element

    src, dst, vecs, dists = [], [], [], []
    for i in range(len(structure)):
        for n in structure.get_neighbors(structure[i], CUTOFF):
            j = int(n.index)
            if i == j:
                continue
            cart = np.asarray(n.coords) - np.asarray(structure[i].coords)
            src.append(i)
            dst.append(j)
            vecs.append(cart)
            dists.append(float(np.linalg.norm(cart)))
    if not src:
        src, dst, vecs, dists = [0], [0], [np.ones(3)], [1.0]
    src_a = np.asarray(src, dtype=np.int64)
    dst_a = np.asarray(dst, dtype=np.int64)
    vec_a = np.asarray(vecs, dtype=np.float64).reshape(-1, 3)
    n_nodes = int(max(src_a.max(), dst_a.max())) + 1

    # Reference: for e2=(j,k) in edge order, for e1 in incoming[j] (edge order),
    # skip if dst[e1]==k, angle between -vec[e1] and vec[e2].
    inc_sorted = np.argsort(dst_a, kind="stable")
    counts = np.bincount(dst_a, minlength=n_nodes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    per_e2 = counts[src_a]
    total = int(per_e2.sum())
    if total > 0:
        a_dst = np.repeat(np.arange(len(src_a)), per_e2)
        offsets = np.arange(total) - np.repeat(np.cumsum(per_e2) - per_e2, per_e2)
        a_src = inc_sorted[starts[src_a[a_dst]] + offsets]
        keep = dst_a[a_src] != dst_a[a_dst]
        a_src, a_dst = a_src[keep], a_dst[keep]
    else:
        a_src = a_dst = np.zeros(0, dtype=np.int64)
    if len(a_src) == 0:
        a_src, a_dst, cos = np.array([0]), np.array([0]), np.array([1.0])
    else:
        v1 = -vec_a[a_src]
        v2 = vec_a[a_dst]
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8
        cos = np.clip(np.einsum("ij,ij->i", v1, v2) / denom, -1.0, 1.0)
    z = [Element(str(site.specie)).Z for site in structure]
    # numpy (not torch) so multiprocessing results are plain pickles
    return {
        "z": np.asarray(z, dtype=np.int16),
        "edge_index": np.stack([src_a, dst_a]).astype(np.int32),
        "dist": np.asarray(dists, dtype=np.float32),
        "angle_index": np.stack([a_src, a_dst]).astype(np.int32),
        "cos": np.asarray(cos, dtype=np.float32),
    }


def to_torch(g: dict) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=9000)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="data/downloads/alexandria_00000.json.bz2")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        print(f"cache {out} exists, skipping")
        return

    from data.alexandria import load_alexandria_structures

    t0 = time.time()
    structures, ehull = load_alexandria_structures(args.dataset, max_samples=args.n, seed=args.seed, max_atoms=40)
    print(f"loaded {len(structures)} structures in {time.time()-t0:.0f}s", flush=True)

    # Equivalence self-test against the reference graph builder.
    from method.alignn_lite import structure_to_line_graph

    cd = np.linspace(0.0, 6.0, 24)
    ca = np.linspace(-1.0, 1.0, 12)
    for k in range(25):
        ref = structure_to_line_graph(structures[k], 0.0)
        mine = to_torch(compact_graph(structures[k]))
        assert torch.equal(ref.z, mine["z"].long()), k
        assert torch.equal(ref.edge_index, mine["edge_index"].long()), k
        assert torch.equal(ref.angle_index, mine["angle_index"].long()), k
        e = np.exp(-2.0 * (mine["dist"].numpy()[:, None] - cd) ** 2)
        a = np.exp(-4.0 * (mine["cos"].numpy()[:, None] - ca) ** 2)
        assert np.allclose(ref.edge_attr.numpy(), e, atol=1e-5), k
        assert np.allclose(ref.angle_attr.numpy(), a, atol=1e-5), k
    print("compact graphs identical to method.alignn_lite.structure_to_line_graph on 25 structures", flush=True)

    ncpu = len(os.sched_getaffinity(0))
    with Pool(max(1, ncpu)) as pool:
        for s in range(0, len(structures), SHARD):
            shard_file = out / f"shard_{s // SHARD:04d}.pt"
            if shard_file.exists():
                continue
            graphs = [to_torch(g) for g in pool.map(compact_graph, structures[s:s + SHARD], chunksize=8)]
            torch.save({"graphs": graphs}, shard_file)
            print(f"  shard {s // SHARD} done ({time.time()-t0:.0f}s, {ncpu} cpus)", flush=True)
    formulas = [st.composition.reduced_formula for st in structures]
    (out / "meta.json").write_text(json.dumps({
        "seed": args.seed, "n": len(structures), "shard_size": SHARD,
        "targets": [float(x) for x in ehull], "formulas": formulas,
    }))
    print(f"cache complete in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
