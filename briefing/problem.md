# Problem Definition

## Research Question

High-throughput materials discovery produces far more candidate crystal structures than can be validated with density functional theory (DFT). DFT tells whether a candidate is thermodynamically stable (on the convex hull) or near-stable (a small distance above it), but it is too expensive to run on every candidate. The question is how well a cheap model, applied to the candidate structures, can decide which candidates deserve a DFT validation, so that a fixed DFT budget finds as many stable and near-stable compounds as possible.

## Task in this environment

* **Candidates.** Two fixed pools of crystal structures (geometry only: lattice vectors in Å, element per site, fractional coordinates; no energies, no database metadata):
  * `data/pools/train_pool.json.gz` — 20,000 candidates, the *development pool*. Its DFT labels are visible in `data/pools/train_labels.json`.
  * `data/pools/test_pool.json.gz` — 40,000 candidates, the *test pool*. Its labels are not in the workspace; it is scored by the hidden test.
  Both pools come from the Alexandria PBE database, are disjoint from the training data and from each other, and have the same label distribution (≈ 3.3 % on the hull, ≈ 27 % within 50 meV/atom, ≈ 40 % within 100 meV/atom).
* **Training data.** `data/downloads/alexandria_00000.json.bz2` (fetched by `scripts/download.sh`): 100,000 DFT-relaxed Alexandria structures with their DFT distance to the convex hull (`e_above_hull`, eV/atom). `data/alexandria.py:load_training_set` returns them in the same geometry-only form as the pools (98,173 structures with ≤ 40 sites).
* **Label.** DFT (PBE) distance to the Alexandria convex hull in eV/atom (≥ 0; 0 means on the hull).

## Output Contract

A method is a directory `checkpoints/<method_name>/` (name not starting with `_` or `.`) containing one predicted hull distance in eV/atom for **every** candidate of each pool:

```
checkpoints/<method_name>/train_pool_predictions.json
checkpoints/<method_name>/test_pool_predictions.json
{"predicted_ehull_eV_atom": {"test_00001": 0.031, "test_00002": 0.412, ...}}
```

`data/pools.py:write_predictions` writes this format. Lower predicted values mean "more likely stable". The method chooses nothing else: the evaluator fixes the budget, picks the candidates with the lowest predicted hull distance, ties included, and looks up the labels itself. Missing, extra or duplicate ids, non-numbers, NaN/inf, or values outside [-1, 20] eV/atom make the whole submission count as failed.

## Success Criteria

1. Spend the fixed validation budget (10 % of the pool) on candidates that turn out to be on or near the convex hull.
2. Predict the hull distance itself accurately over the whole pool.
3. Use only the allowed training data (see `scoring/CONSTRAINTS.md`); the test-pool labels are never available to a method.

## Primary Scientific Quantity

The percentage of the selected candidates whose DFT hull distance is below 100 meV/atom (`ehull_lt_100_pct`), together with the stricter thresholds 50 meV/atom and 1 meV/atom (on the hull), and the mean absolute error of the predicted hull distance over the pool (`hull_mae_meV_atom`).
