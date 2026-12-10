"""Load the Alexandria PBE training shard.

`data/downloads/alexandria_00000.json.bz2` (fetched by scripts/download.sh) is
the only labelled training data of this gym: 100,000 DFT-relaxed structures
with their DFT distance to the Alexandria convex hull (`e_above_hull`, eV/atom).

`load_training_set` returns structures in the same compact geometry-only form
as the candidate pools (see data/pools.py), so that a model sees identical
inputs at training and at prediction time.
"""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARD = ROOT / "data" / "downloads" / "alexandria_00000.json.bz2"
MAX_SITES = 40


def iter_alexandria_entries(path: str | Path = DEFAULT_SHARD) -> Iterable[dict]:
    """Yield the raw ComputedStructureEntry dictionaries of a shard."""
    with bz2.open(Path(path), "rt") as handle:
        payload = json.load(handle)
    yield from payload["entries"]


def compact_structure(entry: dict) -> dict | None:
    """Geometry only: lattice, species, fractional coordinates (no DFT outputs)."""
    structure = entry.get("structure")
    if structure is None:
        return None
    species, coords = [], []
    for site in structure["sites"]:
        if len(site["species"]) != 1 or abs(float(site["species"][0]["occu"]) - 1.0) > 1e-6:
            return None
        species.append(site["species"][0]["element"])
        coords.append([round(float(x), 6) for x in site["abc"]])
    lattice = [[round(float(x), 6) for x in row] for row in structure["lattice"]["matrix"]]
    return {"lattice": lattice, "species": species, "frac_coords": coords}


def load_training_set(path: str | Path = DEFAULT_SHARD, max_sites: int = MAX_SITES) -> list[dict]:
    """Return [{"id", "lattice", "species", "frac_coords", "e_above_hull"}] for the shard.

    Entries with more than `max_sites` sites, without a hull label or with
    partial occupancies are skipped. The order is the shard order.
    """
    rows = []
    for entry in iter_alexandria_entries(path):
        data = entry.get("data", {})
        label = data.get("e_above_hull")
        nsites = int(data.get("nsites") or 0)
        if label is None or nsites <= 0 or (max_sites and nsites > max_sites):
            continue
        compact = compact_structure(entry)
        if compact is None:
            continue
        rows.append({"id": data.get("mat_id"), **compact, "e_above_hull": float(label)})
    if not rows:
        raise RuntimeError(f"No usable Alexandria records found in {path}")
    return rows
