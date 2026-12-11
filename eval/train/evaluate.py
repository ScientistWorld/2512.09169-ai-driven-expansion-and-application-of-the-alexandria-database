#!/usr/bin/env python3
"""Development ("train") scorer for candidate stability screening.

Scores every method on the visible development pool with the same protocol as
the hidden test: the candidate pool (data/pools/train_pool.json.gz), the labels
(data/pools/train_labels.json), the 10 % validation budget, the tie-breaking
order and the unfiltered comparison are fixed by this file.  A method supplies
a predicted distance to the convex hull (eV/atom) for every candidate in

    checkpoints/<method_name>/train_pool_predictions.json
    {"predicted_ehull_eV_atom": {"train_00001": 0.031, ...}}

Every directory under checkpoints/ whose name does not start with "_" or "."
is a submitted method.  Missing or malformed predictions (missing / extra /
duplicate ids, non-numeric, NaN, inf or out-of-range values) score the method
as failed with the worst value of every metric.  Standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLICE = "train"
POOL_FILE = ROOT / "data" / "pools" / "train_pool.json.gz"
LABEL_FILE = ROOT / "data" / "pools" / "train_labels.json"
PRED_FILE = "train_pool_predictions.json"
PRED_KEY = "predicted_ehull_eV_atom"
BUDGET_FRACTION = 0.10
PRED_MIN, PRED_MAX = -1.0, 20.0
TIE_SALT = "train-tiebreak-v2"
EXPERIMENT = "workflow_success_rate"
BASELINE_ROW = "random_substitution"
THRESHOLDS_EV = {"ehull_lt_1_pct": 0.001, "ehull_lt_50_pct": 0.050, "ehull_lt_100_pct": 0.100}
MAE_KEY = "hull_mae_meV_atom"


class BadPredictions(Exception):
    pass


def _reject_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise BadPredictions(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def pool_ids() -> list[str]:
    with gzip.open(POOL_FILE, "rt") as handle:
        return [c["id"] for c in json.load(handle)["candidates"]]


def pool_labels(ids: list[str]) -> dict[str, float]:
    with LABEL_FILE.open() as handle:
        labels = json.load(handle)["labels"]
    if set(labels) != set(ids):
        raise RuntimeError("label file does not match the development pool")
    return {k: float(v) for k, v in labels.items()}


def load_predictions(path: Path, ids: list[str]) -> dict[str, float]:
    if not path.is_file():
        raise BadPredictions(f"missing {path.name}")
    try:
        payload = json.loads(path.read_text(), object_pairs_hook=_reject_duplicate_keys)
    except BadPredictions:
        raise
    except Exception as exc:
        raise BadPredictions(f"unreadable {path.name}: {exc}") from None
    if not isinstance(payload, dict) or not isinstance(payload.get(PRED_KEY), dict):
        raise BadPredictions(f"{path.name} must hold an object under {PRED_KEY!r}")
    raw = payload[PRED_KEY]
    if set(raw) != set(ids):
        raise BadPredictions(
            f"ids do not match the pool ({len(set(ids) - set(raw))} missing, "
            f"{len(set(raw) - set(ids))} unknown)"
        )
    preds = {}
    for cid, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadPredictions(f"non-numeric prediction for {cid}")
        value = float(value)
        if not math.isfinite(value) or value < PRED_MIN or value > PRED_MAX:
            raise BadPredictions(f"impossible prediction {value!r} for {cid}")
        preds[cid] = value
    return preds


def selection_budget(ids: list[str]) -> int:
    return int(round(BUDGET_FRACTION * len(ids)))


def mae_cap(labels: dict[str, float]) -> float:
    return 1000.0 * math.fsum(abs(v) for v in labels.values()) / len(labels)


def failed_row(labels: dict[str, float]) -> dict[str, float]:
    row = dict.fromkeys(THRESHOLDS_EV, 0.0)
    row[MAE_KEY] = mae_cap(labels)
    return row


def metrics(preds: dict[str, float], labels: dict[str, float], k: int) -> dict[str, float]:
    def tiebreak(cid: str) -> str:
        return hashlib.sha256(f"{TIE_SALT}:{cid}".encode()).hexdigest()

    ranked = sorted(preds, key=lambda cid: (preds[cid], tiebreak(cid)))
    chosen = [labels[cid] for cid in ranked[:k]]
    row = {}
    for key, thr in THRESHOLDS_EV.items():
        row[key] = 100.0 * sum(1 for v in chosen if v < thr) / k
    mae = 1000.0 * math.fsum(abs(preds[c] - labels[c]) for c in labels) / len(labels)
    row[MAE_KEY] = min(mae, mae_cap(labels))
    return row


def unfiltered_row(labels: dict[str, float]) -> dict[str, float]:
    n = len(labels)
    return {key: 100.0 * sum(1 for v in labels.values() if v < thr) / n for key, thr in THRESHOLDS_EV.items()}


def method_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def run(methods_dir: Path, output: Path) -> int:
    if output.exists():
        output.unlink()
    ids = pool_ids()
    labels = pool_labels(ids)
    k = selection_budget(ids)
    results, failures = {}, {}
    for directory in method_dirs(methods_dir):
        try:
            results[directory.name] = metrics(load_predictions(directory / PRED_FILE, ids), labels, k)
        except Exception as exc:
            failures[directory.name] = str(exc)
            results[directory.name] = failed_row(labels)
    results[BASELINE_ROW] = unfiltered_row(labels)
    payload = {
        "_meta": {
            "slice": SLICE,
            "pool_size": len(ids),
            "budget_selected": k,
            "prediction_file": PRED_FILE,
            "failed_methods": failures,
            "baseline_row": f"{BASELINE_ROW}: expected rates of an unfiltered selection from the same pool",
        },
        "experiments": {EXPERIMENT: {"results": results}},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    for name, row in results.items():
        note = f"  [FAILED: {failures[name]}]" if name in failures else ""
        print(f"{name}: " + ", ".join(f"{m}={v:.3f}" for m, v in row.items()) + note)
    print(f"{SLICE} scores saved to {output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score every method on the development pool")
    parser.add_argument("--methods-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args(argv)
    return run(Path(args.methods_dir), Path(args.output))


if __name__ == "__main__":
    sys.exit(main())
