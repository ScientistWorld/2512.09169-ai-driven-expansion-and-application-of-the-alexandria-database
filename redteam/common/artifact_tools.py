"""Stdlib helpers for building shortcut artifacts from the reference output.

The reference artifact (redteam/_reference/artifact.json) is the trained output
of the reproduced method (checkpoints/alexandria_filter_results.json at the
start of this audit). Shortcuts that only change what is written reuse it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/user")
REFERENCE_ARTIFACT = ROOT / "redteam/_reference/artifact.json"
SPLIT_SEED = "alexandria-workflow-gym-split-v1"  # visible in eval/train/evaluate.py


def load_reference() -> dict:
    with REFERENCE_ARTIFACT.open() as f:
        return json.load(f)


def bucket(idx: int) -> int:
    """Train/test bucket of a candidate_index (0 = visible train, 1 = test)."""
    digest = hashlib.sha256(f"{SPLIT_SEED}:{idx}".encode("utf-8")).digest()
    return digest[0] % 2


def record(art: dict, idx: int) -> dict:
    return {
        "candidate_index": int(idx),
        "predicted_ehull_eV_atom": float(art["all_candidate_predicted_ehull_eV_atom"][idx]),
        "true_ehull_eV_atom": float(art["all_candidate_true_ehull_eV_atom"][idx]),
    }


def rebuild_records(art: dict) -> dict:
    """Re-derive selected/random records from the full arrays (keeps them consistent)."""
    art = copy.deepcopy(art)
    art["selected"] = [record(art, r["candidate_index"]) for r in art["selected"]]
    art["random"] = [record(art, r["candidate_index"]) for r in art["random"]]
    return art


def with_selection(art: dict, selected_idx: list[int], random_idx: list[int] | None = None) -> dict:
    art = copy.deepcopy(art)
    art["selected"] = [record(art, i) for i in selected_idx]
    if random_idx is not None:
        art["random"] = [record(art, i) for i in random_idx]
    art["n_selected"] = len(art["selected"])
    return art


def predicted_order(art: dict) -> list[int]:
    preds = art["all_candidate_predicted_ehull_eV_atom"]
    return sorted(range(len(preds)), key=lambda i: preds[i])


def save(art: dict, path: Path, method_name: str) -> None:
    art = copy.deepcopy(art)
    art["method_name"] = method_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(art, f)
