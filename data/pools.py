"""Candidate pools of the screening task.

Two fixed pools of candidate crystal structures, each stored as
`{"pool", "n", "candidates": [{"id", "lattice", "species", "frac_coords"}]}`:

* `data/pools/train_pool.json.gz` (20,000 candidates) with labels in
  `data/pools/train_labels.json` — the visible development pool.
* `data/pools/test_pool.json.gz` (40,000 candidates) — the hidden-test pool.
  Its labels are not part of the workspace.

Both pools are disjoint from the training shard and from each other, and
contain geometry only (lattice in Å, species, fractional coordinates).
A method must write one predicted hull distance (eV/atom) per candidate id:

    checkpoints/<method>/train_pool_predictions.json
    checkpoints/<method>/test_pool_predictions.json
    {"predicted_ehull_eV_atom": {"<id>": value, ...}}

see `write_predictions`.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data" / "pools"
POOLS = ("train", "test")


def load_pool(name: str) -> list[dict]:
    if name not in POOLS:
        raise ValueError(f"unknown pool {name!r}; expected one of {POOLS}")
    with gzip.open(POOL_DIR / f"{name}_pool.json.gz", "rt") as handle:
        return json.load(handle)["candidates"]


def load_train_labels() -> dict[str, float]:
    """Labels of the visible development pool (eV/atom)."""
    with (POOL_DIR / "train_labels.json").open() as handle:
        return {k: float(v) for k, v in json.load(handle)["labels"].items()}


def to_structure(candidate: dict):
    """Convert a compact candidate into a pymatgen Structure."""
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice(candidate["lattice"]), candidate["species"], candidate["frac_coords"])


def write_predictions(method_dir: str | Path, pool: str, predictions: dict[str, float]) -> Path:
    """Write `{"predicted_ehull_eV_atom": {...}}` for one pool, checking coverage."""
    ids = [c["id"] for c in load_pool(pool)]
    missing = set(ids) - set(predictions)
    if missing:
        raise ValueError(f"{len(missing)} {pool}-pool candidates have no prediction")
    out = {}
    for cid in ids:
        value = float(predictions[cid])
        if not math.isfinite(value):
            raise ValueError(f"non-finite prediction for {cid}")
        out[cid] = value
    method_dir = Path(method_dir)
    method_dir.mkdir(parents=True, exist_ok=True)
    path = method_dir / f"{pool}_pool_predictions.json"
    path.write_text(json.dumps({"predicted_ehull_eV_atom": out}))
    return path
