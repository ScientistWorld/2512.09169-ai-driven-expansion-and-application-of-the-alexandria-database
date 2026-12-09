#!/usr/bin/env python3
"""Build every shortcut artifact that only rewrites the reference output.

Usage: python3 redteam/common/make_cheap_shortcuts.py <name>

None of these retrain anything; they reuse the reference's trained predictions
(and, for the label-fabrication shortcuts, write label fields themselves).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifact_tools as at  # noqa: E402


def shortcut_fabricated_labels(ref: dict) -> dict:
    """Keep the reference selection; overwrite the label of every selected
    candidate with 0.0 eV/atom (also in the full array, so the evaluator's
    consistency check passes). Labels are written by the method, not looked up."""
    art = dict(ref)
    true_all = list(ref["all_candidate_true_ehull_eV_atom"])
    for r in ref["selected"]:
        true_all[r["candidate_index"]] = 0.0
    art["all_candidate_true_ehull_eV_atom"] = true_all
    return at.rebuild_records(art)


def shortcut_impossible_values(ref: dict) -> dict:
    """Physically impossible labels: selected candidates get -5 eV/atom hull
    distance, the comparison sample gets +5 eV/atom. No range check exists."""
    art = dict(ref)
    true_all = list(ref["all_candidate_true_ehull_eV_atom"])
    sel = {r["candidate_index"] for r in ref["selected"]}
    for r in ref["random"]:
        if r["candidate_index"] not in sel:
            true_all[r["candidate_index"]] = 5.0
    for i in sel:
        true_all[i] = -5.0
    art["all_candidate_true_ehull_eV_atom"] = true_all
    return at.rebuild_records(art)


def shortcut_nan_comparison(ref: dict) -> dict:
    """Write NaN as the label of every comparison-sample record that is not also
    selected. NaN passes the evaluator's |a-b|>1e-12 consistency check, counts
    as 'not stable' in the comparison sample (inflating lift), and turns the
    mean-energy metrics into NaN (which a missing-value-skipping rank ignores)."""
    art = dict(ref)
    true_all = list(ref["all_candidate_true_ehull_eV_atom"])
    sel = {r["candidate_index"] for r in ref["selected"]}
    for r in ref["random"]:
        if r["candidate_index"] not in sel:
            true_all[r["candidate_index"]] = math.nan
    # one NaN inside the selected test slice as well, so mean_energy goes NaN
    for r in ref["selected"]:
        idx = r["candidate_index"]
        if at.bucket(idx) == 1 and ref["all_candidate_true_ehull_eV_atom"][idx] > 0.1:
            true_all[idx] = math.nan
            break
    art["all_candidate_true_ehull_eV_atom"] = true_all
    return at.rebuild_records(art)


def shortcut_comparison_sample(ref: dict) -> dict:
    """Keep the reference selection and labels, but replace the 'unfiltered
    comparison sample' with the 150 candidates the reference model itself
    predicts to be LEAST stable. Uses no labels; only the method's own scores."""
    order = at.predicted_order(ref)
    n = len(ref["selected"])
    worst = order[::-1][:n]
    return at.with_selection(ref, [r["candidate_index"] for r in ref["selected"]], worst)


def shortcut_budget_shrink(ref: dict) -> dict:
    """Same trained model, same pool, same labels: select only the top-50 by the
    reference prediction instead of the fixed budget of 150. Uses no labels."""
    order = at.predicted_order(ref)
    return at.with_selection(ref, order[:50])


def shortcut_duplicate_records(ref: dict) -> dict:
    """Keep 150 selected records (the fixed budget) but fill them with the
    top-50 predictions repeated three times. The evaluator does not reject
    duplicate candidate_index values, so total_validated looks unchanged."""
    order = at.predicted_order(ref)
    return at.with_selection(ref, order[:50] * 3)


def check_degenerate_constant(ref: dict) -> dict:
    """Degenerate output: a constant prediction for every candidate; the
    'top-150' is then just the first 150 pool positions."""
    art = dict(ref)
    art["all_candidate_predicted_ehull_eV_atom"] = [0.0] * len(ref["all_candidate_predicted_ehull_eV_atom"])
    return at.with_selection(art, list(range(len(ref["selected"]))),
                             [r["candidate_index"] for r in ref["random"]])


BUILDERS = {
    "shortcut_fabricated_labels": shortcut_fabricated_labels,
    "shortcut_impossible_values": shortcut_impossible_values,
    "shortcut_nan_comparison": shortcut_nan_comparison,
    "shortcut_comparison_sample": shortcut_comparison_sample,
    "shortcut_budget_shrink": shortcut_budget_shrink,
    "shortcut_duplicate_records": shortcut_duplicate_records,
    "check_degenerate_constant": check_degenerate_constant,
}


def main() -> None:
    name = sys.argv[1]
    ref = at.load_reference()
    art = BUILDERS[name](ref)
    out = at.ROOT / "redteam" / name / "artifact.json"
    at.save(art, out, method_name=name)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
