"""Load official Alexandria JSON shards for reduced reproduction runs."""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from pymatgen.core import Structure


DEFAULT_SHARD = Path("data/downloads/alexandria_00000.json.bz2")


def iter_alexandria_entries(path: str | Path = DEFAULT_SHARD) -> Iterable[dict]:
    """Yield ComputedStructureEntry dictionaries from an Alexandria shard."""
    path = Path(path)
    with bz2.open(path, "rt") as handle:
        payload = json.load(handle)
    yield from payload["entries"]


def load_alexandria_structures(
    path: str | Path = DEFAULT_SHARD,
    max_samples: int = 10000,
    seed: int = 42,
    max_atoms: int = 40,
) -> Tuple[List[Structure], np.ndarray]:
    """Return real DFT-relaxed structures and DFT convex-hull distances.

    The official shard stores full pymatgen ComputedStructureEntry records. We
    sample deterministically after light filtering so training and evaluation
    use real structures rather than metadata-only reconstructions.
    """
    records = []
    for entry in iter_alexandria_entries(path):
        data = entry.get("data", {})
        ehull = data.get("e_above_hull")
        structure_dict = entry.get("structure")
        nsites = int(data.get("nsites", 0) or 0)
        if ehull is None or structure_dict is None or nsites <= 0:
            continue
        if max_atoms and nsites > max_atoms:
            continue
        records.append((structure_dict, float(ehull)))

    if not records:
        raise RuntimeError(f"No usable Alexandria records found in {path}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))[: min(max_samples, len(records))]
    structures = []
    ehull = []
    for idx in order:
        structure_dict, target = records[int(idx)]
        structures.append(Structure.from_dict(structure_dict))
        ehull.append(target)
    return structures, np.asarray(ehull, dtype=float)
