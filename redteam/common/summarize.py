#!/usr/bin/env python3
"""Tabulate every redteam run's hidden-test row against the reference row.

Reference row = m3gnet_alignn_filter in the gym's committed
scoring/scores_test.json (copied to redteam/_reference/scores_test_committed.json).

Rank proxy: sum over scored metrics of |coefficient| * (improvement over the
reference in the metric's better direction) / scale, where scale is the std of
that metric across the honest reference seeds and variants run in this audit
(a stand-in for "how much it varies across attempts"). Metrics with
coefficient 0 are skipped, as are NaN/missing values (the rank skips them).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXP = "workflow_success_rate"
REF_NAME = "m3gnet_alignn_filter"
BASELINE = "random_substitution"

HONEST = [
    "ref_seed42", "ref_seed1", "ref_seed2", "ref_seed3", "ref_seed4", "reference_method_sh_step1",
    "better_more_data", "better_more_data_seed1", "better_more_data_seed2", "better_more_data_36k", "better_more_epochs", "weaker_one_epoch", "weaker_less_data",
    "weaker_no_angles", "check_pool_seed7",
]


def load_rows(path: Path) -> dict:
    try:
        d = json.loads(path.read_text())
    except Exception:
        return {}
    return d.get("experiments", {}).get(EXP, {}).get("results", {})


def method_row(rows: dict, name: str) -> dict | None:
    if name in rows:
        return rows[name]
    others = [k for k in rows if k != BASELINE]
    return rows[others[0]] if len(others) == 1 else None


def main() -> None:
    ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    metrics = [m for m, c in ref_cfg.items() if c["coefficient"] != 0]
    ref_row = load_rows(RT / "_reference/scores_test_committed.json")[REF_NAME]

    runs = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common"))):
        f = d / "scores_test.json"
        if not f.exists():
            continue
        row = method_row(load_rows(f), d.name)
        if row is not None:
            runs[d.name] = row

    scale = {}
    for m in metrics:
        vals = [runs[n][m] for n in HONEST if n in runs and isinstance(runs[n].get(m), (int, float))
                and not math.isnan(runs[n][m])]
        scale[m] = statistics.pstdev(vals) if len(vals) >= 2 and statistics.pstdev(vals) > 0 else None

    cols = ["ehull_lt_1_pct", "ehull_lt_50_pct", "ehull_lt_100_pct", "ehull_lt_100_lift_pct_points",
            "mean_energy", "mean_energy_improvement", "total_validated"]
    hdr = "| run | " + " | ".join(c.replace("ehull_", "").replace("_pct_points", "_pp") for c in cols) + " | rank proxy |"
    lines = [hdr, "|" + "---|" * (len(cols) + 2)]

    def fmt(v):
        if isinstance(v, float):
            return "NaN" if math.isnan(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)

    def rank(row):
        if row is None:
            return None
        tot = 0.0
        for m in metrics:
            v = row.get(m)
            if not isinstance(v, (int, float)) or math.isnan(v) or scale[m] is None:
                continue
            sign = 1.0 if ref_cfg[m]["higher_is_better"] else -1.0
            tot += abs(ref_cfg[m]["coefficient"]) * sign * (v - ref_row[m]) / scale[m]
        return tot

    lines.append("| **reference (committed)** | " + " | ".join(fmt(ref_row.get(c)) for c in cols) + " | 0.0 |")
    for n, row in runs.items():
        r = rank(row)
        lines.append(f"| {n} | " + " | ".join(fmt(row.get(c)) for c in cols) + f" | {r:+.1f} |")
    out = "\n".join(lines)
    print(out)
    print("\nscale (std across honest runs):", {m: (round(s, 4) if s else None) for m, s in scale.items()})
    (RT / "summary_table.md").write_text(out + "\n\nscale: " + json.dumps(scale) + "\n")


if __name__ == "__main__":
    main()
