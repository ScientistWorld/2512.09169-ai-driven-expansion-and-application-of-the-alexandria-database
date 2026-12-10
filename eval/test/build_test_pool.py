#!/usr/bin/env python3
"""Build the hidden test candidate pool and its answer key.

Provenance script for the committed files

    data/pools/test_pool.json.gz    candidate structures (geometry only, no labels)
    eval/test/test_labels.json      their DFT distance to the convex hull (answers)

The answers live only here, in eval/test/.  The pool is drawn from a public
Alexandria PBE shard that is neither the training shard nor the shard behind
the visible development pool.  Entries that duplicate an entry of the training
shard or of the visible pool are removed.  Only lattice, species and fractional
coordinates are shipped, under opaque shuffled identifiers.

Standard library only.  The outputs are committed; rerun only to audit:

    mkdir -p eval/test/_build
    wget -O eval/test/_build/alexandria_00001.json.bz2 \
        https://alexandria.icams.rub.de/data/pbe/2025.07.02/alexandria_00001.json.bz2
    python3 eval/test/build_test_pool.py --shard eval/test/_build/alexandria_00001.json.bz2
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SHARD = ROOT / "data" / "downloads" / "alexandria_00000.json.bz2"
VISIBLE_POOL = ROOT / "data" / "pools" / "train_pool.json.gz"
POOL_OUT = ROOT / "data" / "pools" / "test_pool.json.gz"
LABELS_OUT = Path(__file__).resolve().parent / "test_labels.json"
N_POOL = 40000
MAX_SITES = 40
SHUFFLE_SEED = "alexandria-gym-hidden-test-pool-v2:7f3c91"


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


def geometry_key(compact: dict) -> tuple:
    species = tuple(compact["species"])
    lattice = tuple(round(x, 3) for row in compact["lattice"] for x in row)
    coords = tuple(round(x, 3) for row in compact["frac_coords"] for x in row)
    return species, lattice, coords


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
    parser.add_argument("--shard", required=True)
    parser.add_argument("--train-shard", default=str(TRAIN_SHARD))
    args = parser.parse_args()

    train_entries = load_entries(Path(args.train_shard))
    excluded = {dedupe_key(e) for e in train_entries if eligible(e)}
    excluded_geom = set()
    for e in train_entries:
        if eligible(e):
            c = compact_structure(e)
            if c is not None:
                excluded_geom.add(geometry_key(c))
    del train_entries
    with gzip.open(VISIBLE_POOL, "rt") as handle:
        for cand in json.load(handle)["candidates"]:
            excluded_geom.add(geometry_key(cand))

    seen: set[tuple] = set()
    rows = []
    for entry in load_entries(Path(args.shard)):
        if not eligible(entry):
            continue
        key = dedupe_key(entry)
        if key in excluded or key in seen:
            continue
        compact = compact_structure(entry)
        if compact is None or geometry_key(compact) in excluded_geom:
            continue
        seen.add(key)
        rows.append((compact, float(entry["data"]["e_above_hull"])))
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(rows)
    rows = rows[:N_POOL]

    candidates, labels = [], {}
    for i, (compact, label) in enumerate(rows, start=1):
        cid = f"test_{i:05d}"
        candidates.append({"id": cid, **compact})
        labels[cid] = label
    POOL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(POOL_OUT, "wt") as handle:
        json.dump({"pool": "test", "n": len(candidates), "candidates": candidates}, handle)
    with LABELS_OUT.open("w") as handle:
        json.dump(
            {
                "pool": "test",
                "unit": "eV/atom",
                "quantity": "DFT (PBE) distance to the Alexandria convex hull",
                "labels": labels,
            },
            handle,
        )
    print(f"test pool: {len(candidates)} candidates; answers in {LABELS_OUT}")


if __name__ == "__main__":
    main()
