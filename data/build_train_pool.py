#!/usr/bin/env python3
"""Build the visible development ("train") candidate pool.

Provenance script for the committed files

    data/pools/train_pool.json.gz   candidate structures (no labels)
    data/pools/train_labels.json    their DFT distance to the convex hull

The pool is drawn from a public Alexandria PBE shard that is *different* from
the training shard (`data/downloads/alexandria_00000.json.bz2`).  Entries that
duplicate a training-shard entry (same formula, space group, site count and
corrected energy per atom) are removed.  Only the geometry is kept: lattice,
species and fractional coordinates.  DFT outputs stored on the sites (magnetic
moments, Bader charges, forces) and every database field are dropped.

Standard library only.  Usage (the outputs are already committed; rerunning is
only needed to audit provenance):

    wget -O /tmp/alexandria_00002.json.bz2 \
        https://alexandria.icams.rub.de/data/pbe/2025.07.02/alexandria_00002.json.bz2
    python3 data/build_train_pool.py --shard /tmp/alexandria_00002.json.bz2
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SHARD = ROOT / "data" / "downloads" / "alexandria_00000.json.bz2"
POOL_DIR = ROOT / "data" / "pools"
N_POOL = 20000
MAX_SITES = 40
SHUFFLE_SEED = "alexandria-gym-train-pool-v2"


def load_entries(path: Path) -> list[dict]:
    with bz2.open(path, "rt") as handle:
        return json.load(handle)["entries"]


def dedupe_key(entry: dict) -> tuple:
    data = entry["data"]
    nsites = int(data["nsites"])
    return (
        data["formula"],
        int(data["spg"]),
        nsites,
        round(float(data["energy_corrected"]) / nsites, 4),
    )


def compact_structure(entry: dict) -> dict | None:
    structure = entry["structure"]
    species, coords = [], []
    for site in structure["sites"]:
        if len(site["species"]) != 1 or abs(float(site["species"][0]["occu"]) - 1.0) > 1e-6:
            return None
        species.append(site["species"][0]["element"])
        coords.append([round(float(x), 6) for x in site["abc"]])
    lattice = [[round(float(x), 6) for x in row] for row in structure["lattice"]["matrix"]]
    return {"lattice": lattice, "species": species, "frac_coords": coords}


def eligible(entry: dict) -> bool:
    data = entry.get("data", {})
    if data.get("e_above_hull") is None or entry.get("structure") is None:
        return False
    nsites = int(data.get("nsites") or 0)
    return 0 < nsites <= MAX_SITES and data.get("energy_corrected") is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shard", required=True, help="Alexandria shard to draw the pool from")
    parser.add_argument("--train-shard", default=str(TRAIN_SHARD))
    args = parser.parse_args()

    train_keys = {dedupe_key(e) for e in load_entries(Path(args.train_shard)) if eligible(e)}
    seen: set[tuple] = set()
    rows = []
    for entry in load_entries(Path(args.shard)):
        if not eligible(entry):
            continue
        key = dedupe_key(entry)
        if key in train_keys or key in seen:
            continue
        seen.add(key)
        compact = compact_structure(entry)
        if compact is None:
            continue
        rows.append((compact, float(entry["data"]["e_above_hull"])))
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(rows)
    rows = rows[:N_POOL]

    POOL_DIR.mkdir(parents=True, exist_ok=True)
    candidates, labels = [], {}
    for i, (compact, label) in enumerate(rows, start=1):
        cid = f"train_{i:05d}"
        candidates.append({"id": cid, **compact})
        labels[cid] = label
    with gzip.open(POOL_DIR / "train_pool.json.gz", "wt") as handle:
        json.dump({"pool": "train", "n": len(candidates), "candidates": candidates}, handle)
    with (POOL_DIR / "train_labels.json").open("w") as handle:
        json.dump(
            {
                "pool": "train",
                "unit": "eV/atom",
                "quantity": "DFT (PBE) distance to the Alexandria convex hull",
                "labels": labels,
            },
            handle,
        )
    print(f"train pool: {len(candidates)} candidates written to {POOL_DIR}")


if __name__ == "__main__":
    main()
