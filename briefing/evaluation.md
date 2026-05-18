# Evaluation

This document defines the reusable scoring protocol for candidate stability screening. It describes what is measured, not how any particular method should produce its candidates or scores.

## Active Scored Experiment

`workflow_success_rate` evaluates whether a method's selected candidates are more likely to be thermodynamically stable or near-stable than an unfiltered sample from the same held-out candidate pool.

The evaluator reads method outputs from `checkpoints/alexandria_filter_results.json` by default. It does not import from `method/`, train a model, regenerate candidates, or rerun the selection logic.

## Required Artifact Fields

The result artifact must provide:

- `dataset_source`: identifies the data source used for the artifact.
- `selected`: list of selected candidate records.
- `random`: list of unfiltered comparison records from the same pool.
- `true_ehull_eV_atom`: true held-out hull distance in eV/atom for each evaluated candidate.
- `predicted_ehull_eV_atom`: predicted hull distance in eV/atom when prediction-quality metrics are computed.

Candidate records should include stable identifiers such as `candidate_index` so train/test slices can be assigned deterministically.

## Metrics

| Metric | Meaning | Direction |
| --- | --- | --- |
| `ehull_lt_1_pct` | Percentage of selected candidates with hull distance below 1 meV/atom. | Higher is better |
| `ehull_lt_50_pct` | Percentage below 50 meV/atom. | Higher is better |
| `ehull_lt_100_pct` | Percentage below 100 meV/atom; primary metric. | Higher is better |
| `ehull_lt_100_lift_pct_points` | Percentage-point improvement over the unfiltered comparison sample at 100 meV/atom. | Higher is better |
| `mean_energy` | Mean true hull distance of selected candidates in eV/atom. | Lower is better |
| `mean_energy_improvement` | Reduction in mean true hull distance relative to the comparison sample. | Higher is better |
| `total_validated` | Number of selected candidates with held-out labels in the scored slice. | Higher is better when the selection budget is not fixed |

Train/test auxiliary scoring may also report ranking quality:

| Metric | Meaning | Direction |
| --- | --- | --- |
| `candidate_mae_meV_atom` | Mean absolute error of predicted hull distances over the candidate slice. | Lower is better |
| `candidate_rank_corr` | Rank correlation between predicted and true hull distances. | Higher is better |
| `candidate_top_decile_overlap_pct` | Overlap between predicted and true best deciles. | Higher is better |

## Baseline

The required baseline is unfiltered selection from the same candidate pool with the same number of evaluated candidates. This baseline checks that the candidate pool is non-trivial and that the method is actually enriching for near-stable structures.

## Protocol

1. Run a method to produce the required artifact.
2. Run `scripts/evaluate.sh` to compute `scoring/scores.json`.
3. Optionally run `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` to score the visible and held-out slices.
4. Compare method results against the baseline under the experiment weights and metric coefficients in `scoring/reference.json`.

Fair comparisons must keep the candidate pool, selected-count budget, held-out labels, and preprocessing contract fixed. Future methods may change their ranking or filtering logic, but they must not change the evaluation labels or selection budget to improve their score.
