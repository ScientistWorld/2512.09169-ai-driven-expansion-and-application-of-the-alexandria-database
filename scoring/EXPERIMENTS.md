# Experiment Overview

## workflow_success_rate

**What it establishes.** Whether a cheap model can decide which candidate crystal structures deserve an expensive DFT validation. A pool of candidates is scored by the method, a fixed budget (10 % of the pool) of the candidates it ranks as most stable is "validated", and the experiment counts how many of them really are on, or close to, the thermodynamic convex hull. A second number measures how accurately the predicted distance to the hull matches the DFT value over the whole pool.

**Scale.** 40,000 hidden-test candidates and a budget of 4,000. A visible development pool of 20,000 candidates (budget 2,000) uses the same protocol. The training data is one Alexandria PBE shard of 100,000 labelled structures. Pools and training data are disjoint.

**What is held fixed by the evaluator.**
- the candidate pool;
- the budget;
- the tie-breaking order;
- the DFT answer key;
- the unfiltered comparison: the pool's own base rates, reported as `random_substitution`.

A method only supplies one predicted hull distance per candidate.

**Metrics.**
- `ehull_lt_100_pct` (primary): share of the selected candidates within 100 meV/atom of the hull.
- `ehull_lt_50_pct`: the same, within 50 meV/atom.
- `ehull_lt_1_pct`: the same, on the hull. Its maximum is about 33.5 %, because there are fewer on-hull candidates than budget slots.
- `hull_mae_meV_atom`: mean absolute error of the predicted hull distance over all candidates.

**Reading the numbers.** Unfiltered selection reaches about 3.4 / 26.6 / 39.7 % at the three thresholds. A perfect predictor reaches 33.5 / 100 / 100 % with zero error. Improvements on the error and on the stricter thresholds are where better methods separate. A failed submission gets the worst value of every metric.
