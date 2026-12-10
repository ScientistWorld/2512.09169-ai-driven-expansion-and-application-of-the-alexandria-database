# Evaluation Targets

## workflow_success_rate

Select near-stable candidate crystal structures under a fixed validation budget (10 % of the pool), and predict their distance to the convex hull. Every metric below is in `scoring/scores_test.json` (hidden test pool) and `scoring/scores_train.json` (development pool).

Primary target:

- `ehull_lt_100_pct` (coefficient 1.0): % of the selected candidates with DFT hull distance below 100 meV/atom.

Secondary targets:

- `ehull_lt_50_pct` (1.0): % of the selected candidates below 50 meV/atom.
- `ehull_lt_1_pct` (0.5): % of the selected candidates on the convex hull (below 1 meV/atom). At most ≈ 33.5 %.
- `hull_mae_meV_atom` (1.0, lower is better): mean absolute error of the predicted hull distance over the whole pool.

Constraints, which the evaluator enforces and which a submission cannot change:

- The budget is fixed at 10 % of the pool, and ties are broken by the evaluator.
- Labels and the comparison row come from the evaluator, never from the method.
- A submission must predict every candidate with a finite value in [-1, 20] eV/atom. Otherwise all its metrics take their worst values.

Reference (ALIGNN filter, hidden test pool) and paper values: see `scoring/scores_test.json` and `scoring/reference.json`. The paper's Table I numbers come from much larger pools, budgets and training sets, so they are context, not targets.
