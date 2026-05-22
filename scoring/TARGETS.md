# Evaluation Targets

## workflow_success_rate

Optimize selection of near-stable generated crystal structures under a fixed validation budget.

Primary target:

- `ehull_lt_100_pct`: percentage of selected candidates with held-out hull distance below 100 meV/atom.

Secondary targets:

- `ehull_lt_1_pct`: stricter on-hull enrichment.
- `ehull_lt_50_pct`: stricter near-stability enrichment.
- `ehull_lt_100_lift_pct_points`: improvement over an unfiltered comparison sample from the same pool.
- `mean_energy`: average held-out hull distance of selected candidates.
- `mean_energy_improvement`: average hull-distance reduction relative to the comparison sample.
- `total_validated`: number of labeled selected candidates, held fixed in the default benchmark.

A meaningful improvement should raise near-stable enrichment and lift without changing the environment-provided candidate pool, held-out validation labels, structural label-matching rule, or selected-count budget.
