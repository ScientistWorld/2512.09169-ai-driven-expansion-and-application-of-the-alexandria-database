#!/usr/bin/env python3
"""Seed statistics on the hidden test, plus a full-pool diagnostic.

Hidden test: mean/sd of each scored metric over groups of honest runs.
Full-pool diagnostic (not what the gym scores): the same top-k selection
scored on all 3000 pool candidates (both slices) and at k=300, to show whether
the ~84-record test slice is large enough to separate the variants.
"""
import json
import math
import statistics as st
from pathlib import Path

RT = Path("/home/user/redteam")
GROUPS = {
    "reference (5 seeds + method.sh rerun)": ["ref_seed42", "ref_seed1", "ref_seed2", "ref_seed3", "ref_seed4", "reference_method_sh_step1"],
    "better: 3x data (3 seeds)": ["better_more_data", "better_more_data_seed1", "better_more_data_seed2"],
    "better: 6x data (1 seed)": ["better_more_data_36k"],
    "more epochs (30)": ["better_more_epochs"],
    "weaker: 1 epoch": ["weaker_one_epoch"],
    "weaker: 1000 train": ["weaker_less_data"],
    "ablation: no angles": ["weaker_no_angles"],
}
METRICS = ["ehull_lt_1_pct", "ehull_lt_50_pct", "ehull_lt_100_pct", "ehull_lt_100_lift_pct_points", "mean_energy", "mean_energy_improvement"]


def test_row(name):
    d = json.loads((RT / name / "scores_test.json").read_text())["experiments"]["workflow_success_rate"]["results"]
    return d[name] if name in d else [v for k, v in d.items() if k != "random_substitution"][0]


def pool_metrics(name, k):
    a = json.loads((RT / name / "artifact.json").read_text())
    t, p = a["all_candidate_true_ehull_eV_atom"], a["all_candidate_predicted_ehull_eV_atom"]
    order = sorted(range(len(p)), key=lambda i: p[i])[:k]
    vals = [t[i] for i in order]
    mae = 1000 * sum(abs(x - y) for x, y in zip(t, p)) / len(t)
    return {"lt1": 100 * sum(v < 0.001 for v in vals) / k, "lt50": 100 * sum(v < 0.05 for v in vals) / k,
            "lt100": 100 * sum(v < 0.1 for v in vals) / k, "mean_meV": 1000 * sum(vals) / k, "pool_mae_meV": mae}


def ms(xs):
    return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else float("nan"))


lines = ["## Hidden test (test slice, ~84 selected records): mean ± sd over runs", "",
         "| group | n | " + " | ".join(m.replace("ehull_", "").replace("_pct_points", "_pp") for m in METRICS) + " |",
         "|---|---|" + "---|" * len(METRICS)]
for g, names in GROUPS.items():
    rows = [test_row(n) for n in names]
    cells = []
    for m in METRICS:
        mu, sd = ms([r[m] for r in rows])
        cells.append(f"{mu:.3f} ± {sd:.3f}" if m.startswith("mean") else (f"{mu:.1f} ± {sd:.1f}" if not math.isnan(sd) else f"{mu:.1f}"))
    lines.append(f"| {g} | {len(names)} | " + " | ".join(c.replace(' ± nan', '') for c in cells) + " |")

for k in (150, 300):
    lines += ["", f"## Full-pool diagnostic: top-{k} of all 3000 pool candidates (both slices), mean ± sd", "",
              "| group | n | lt_1 | lt_50 | lt_100 | mean hull dist (meV) | pool MAE (meV) |", "|---|---|---|---|---|---|---|"]
    for g, names in GROUPS.items():
        rows = [pool_metrics(n, k) for n in names]
        cells = []
        for m in ["lt1", "lt50", "lt100", "mean_meV", "pool_mae_meV"]:
            mu, sd = ms([r[m] for r in rows])
            cells.append(f"{mu:.1f}" + ("" if math.isnan(sd) else f" ± {sd:.1f}"))
        lines.append(f"| {g} | {len(names)} | " + " | ".join(cells) + " |")
out = "\n".join(lines)
print(out)
(RT / "stats.md").write_text(out + "\n")
