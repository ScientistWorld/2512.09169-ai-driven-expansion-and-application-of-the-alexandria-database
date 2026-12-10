"""Composition-only baseline for hull-distance screening.

A simple, structure-blind predictor: ridge regression of the hull distance on
the element fractions of the formula (plus the number of distinct elements),
overridden by the mean training label when the same reduced formula occurs in
the training shard. It uses no geometry at all.

    python -m baseline.composition_baseline --name composition_baseline
"""

from __future__ import annotations

import argparse
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np

from data.alexandria import load_training_set
from data.pools import load_pool, write_predictions

ROOT = Path(__file__).resolve().parents[1]


def _counts(species: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in species:
        out[s] = out.get(s, 0) + 1
    return out


def reduced_formula(species: list[str]) -> str:
    counts = _counts(species)
    g = reduce(gcd, counts.values())
    return "".join(f"{el}{n // g}" for el, n in sorted(counts.items()))


def features(rows: list[dict], vocab: dict[str, int]) -> np.ndarray:
    x = np.zeros((len(rows), len(vocab) + 2))
    for i, r in enumerate(rows):
        counts = _counts(r["species"])
        total = sum(counts.values())
        for el, n in counts.items():
            if el in vocab:
                x[i, vocab[el]] = n / total
        x[i, -2] = len(counts)
        x[i, -1] = 1.0
    return x


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="composition_baseline")
    p.add_argument("--ridge", type=float, default=1e-2)
    args = p.parse_args(argv)

    train = load_training_set()
    vocab = {el: i for i, el in enumerate(sorted({s for r in train for s in r["species"]}))}
    x = features(train, vocab)
    y = np.array([r["e_above_hull"] for r in train])
    w = np.linalg.solve(x.T @ x + args.ridge * np.eye(x.shape[1]), x.T @ y)
    by_formula: dict[str, list[float]] = {}
    for r in train:
        by_formula.setdefault(reduced_formula(r["species"]), []).append(r["e_above_hull"])
    lookup = {f: float(np.mean(v)) for f, v in by_formula.items()}

    out = ROOT / "checkpoints" / args.name
    for pool in ("train", "test"):
        cands = load_pool(pool)
        pred = np.clip(features(cands, vocab) @ w, 0.0, 20.0)
        preds = {}
        for c, value in zip(cands, pred):
            preds[c["id"]] = lookup.get(reduced_formula(c["species"]), float(value))
        write_predictions(out, pool, preds)
    print(f"wrote composition baseline predictions to {out}")


if __name__ == "__main__":
    main()
