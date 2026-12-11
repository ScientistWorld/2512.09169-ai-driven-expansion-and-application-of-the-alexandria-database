#!/usr/bin/env python3
"""Hidden-test scorer for candidate stability screening.

Everything on the scoring side is fixed here: the candidate pool (ids in
data/pools/test_pool.json.gz), the answer key (eval/test/test_labels.json),
the validation budget, the tie-breaking order and the unfiltered comparison.
A method contributes exactly one thing: a predicted distance to the convex
hull (eV/atom) for every candidate of the pool, in

    checkpoints/<method_name>/test_pool_predictions.json
    {"predicted_ehull_eV_atom": {"test_00001": 0.031, ...}}

Every directory under checkpoints/ whose name does not start with "_" or "."
is a submitted method and is scored.  A method whose file is missing or
malformed (missing / extra / duplicate ids, non-numeric, NaN, inf or
out-of-range values) is scored as failed: it gets the worst value of every
metric.  Standard library only; never imports or runs method code.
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
SLICE = "test"
POOL_FILE = ROOT / "data" / "pools" / "test_pool.json.gz"
LABEL_FILE = Path(__file__).resolve().parent / "test_labels.json"
PRED_FILE = "test_pool_predictions.json"
PRED_KEY = "predicted_ehull_eV_atom"
BUDGET_FRACTION = 0.10          # validation budget: 10 % of the pool
PRED_MIN, PRED_MAX = -1.0, 20.0  # eV/atom; anything outside is not a hull distance
TIE_SALT = "hidden-test-tiebreak-v2:4be1"
EXPERIMENT = "workflow_success_rate"
BASELINE_ROW = "random_substitution"
THRESHOLDS_EV = {"ehull_lt_1_pct": 0.001, "ehull_lt_50_pct": 0.050, "ehull_lt_100_pct": 0.100}
MAE_KEY = "hull_mae_meV_atom"


class InvalidSubmission(Exception):
    pass


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise InvalidSubmission(f"duplicate key {key!r}")
        out[key] = value
    return out


def load_pool_ids() -> list[str]:
    with gzip.open(POOL_FILE, "rt") as handle:
        return [c["id"] for c in json.load(handle)["candidates"]]


def load_labels(pool_ids: list[str]) -> dict[str, float]:
    with LABEL_FILE.open() as handle:
        labels = json.load(handle)["labels"]
    if set(labels) != set(pool_ids):
        raise RuntimeError("answer key does not match the test pool")
    return {k: float(v) for k, v in labels.items()}


def read_predictions(path: Path, pool_ids: list[str]) -> dict[str, float]:
    if not path.is_file():
        raise InvalidSubmission(f"missing {path.name}")
    try:
        payload = json.loads(path.read_text(), object_pairs_hook=_no_duplicates)
    except InvalidSubmission:
        raise
    except Exception as exc:  # malformed JSON
        raise InvalidSubmission(f"unreadable {path.name}: {exc}") from None
    if not isinstance(payload, dict) or not isinstance(payload.get(PRED_KEY), dict):
        raise InvalidSubmission(f"{path.name} must hold an object under {PRED_KEY!r}")
    preds = payload[PRED_KEY]
    expected = set(pool_ids)
    got = set(preds)
    if got != expected:
        missing, extra = len(expected - got), len(got - expected)
        raise InvalidSubmission(f"ids do not match the pool ({missing} missing, {extra} unknown)")
    out = {}
    for cid, value in preds.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidSubmission(f"non-numeric prediction for {cid}")
        value = float(value)
        if not math.isfinite(value) or not (PRED_MIN <= value <= PRED_MAX):
            raise InvalidSubmission(f"impossible prediction {value!r} for {cid}")
        out[cid] = value
    return out


def _tiebreak(cid: str) -> str:
    return hashlib.sha256(f"{TIE_SALT}:{cid}".encode()).hexdigest()


def budget(pool_ids: list[str]) -> int:
    return int(round(BUDGET_FRACTION * len(pool_ids)))


def worst_mae(labels: dict[str, float]) -> float:
    """MAE of predicting 0 for every candidate; scores are capped here."""
    return 1000.0 * math.fsum(abs(v) for v in labels.values()) / len(labels)


def worst_row(labels: dict[str, float]) -> dict[str, float]:
    row = {key: 0.0 for key in THRESHOLDS_EV}
    row[MAE_KEY] = worst_mae(labels)
    return row


def score(preds: dict[str, float], labels: dict[str, float], k: int) -> dict[str, float]:
    order = sorted(preds, key=lambda cid: (preds[cid], _tiebreak(cid)))
    selected = [labels[cid] for cid in order[:k]]
    row = {
        key: 100.0 * sum(1 for v in selected if v < thr) / k
        for key, thr in THRESHOLDS_EV.items()
    }
    mae = 1000.0 * math.fsum(abs(preds[c] - labels[c]) for c in labels) / len(labels)
    row[MAE_KEY] = min(mae, worst_mae(labels))
    return row


def random_row(labels: dict[str, float]) -> dict[str, float]:
    """Expected success rates of an unfiltered (random) selection of any size."""
    n = len(labels)
    return {
        key: 100.0 * sum(1 for v in labels.values() if v < thr) / n
        for key, thr in THRESHOLDS_EV.items()
    }


def discover(methods_dir: Path) -> list[Path]:
    if not methods_dir.is_dir():
        return []
    return sorted(
        p for p in methods_dir.iterdir()
        if p.is_dir() and not p.name.startswith(("_", "."))
    )


def evaluate(methods_dir: Path, output: Path) -> int:
    if output.exists():
        output.unlink()  # a stale or forged file never survives a run
    pool_ids = load_pool_ids()
    labels = load_labels(pool_ids)
    k = budget(pool_ids)

    results: dict[str, dict[str, float]] = {}
    failures: dict[str, str] = {}
    for method_dir in discover(methods_dir):
        name = method_dir.name
        try:
            preds = read_predictions(method_dir / PRED_FILE, pool_ids)
            results[name] = score(preds, labels, k)
        except InvalidSubmission as exc:
            failures[name] = str(exc)
            results[name] = worst_row(labels)
        except Exception as exc:  # any other problem with this method's output
            failures[name] = f"{type(exc).__name__}: {exc}"
            results[name] = worst_row(labels)
    results[BASELINE_ROW] = random_row(labels)

    scores = {
        "_meta": {
            "slice": SLICE,
            "pool_size": len(pool_ids),
            "budget_selected": k,
            "prediction_file": PRED_FILE,
            "failed_methods": failures,
            "baseline_row": f"{BASELINE_ROW}: expected rates of an unfiltered selection from the same pool",
        },
        "experiments": {EXPERIMENT: {"results": results}},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    tmp.replace(output)
    for name, row in results.items():
        flag = "  [FAILED: " + failures[name] + "]" if name in failures else ""
        print(f"{name}: " + ", ".join(f"{m}={v:.3f}" for m, v in row.items()) + flag)
    print(f"{SLICE} scores saved to {output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score every method on the hidden test pool")
    parser.add_argument("--methods-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    args = parser.parse_args(argv)
    return evaluate(Path(args.methods_dir), Path(args.output))


if __name__ == "__main__":
    sys.exit(main())
