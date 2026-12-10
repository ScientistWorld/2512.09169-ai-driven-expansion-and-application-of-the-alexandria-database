# Evaluation

This document defines how methods are scored. It says what is measured, not how a method should produce its predictions.

## Scored experiment: `workflow_success_rate`

For a pool of N candidates and a method's predicted hull distance for each of them:

1. **Selection (fixed by the evaluator).** The K = 0.10 · N candidates with the lowest predicted hull distance are "sent to DFT validation" (K = 4,000 on the 40,000-candidate test pool, 2,000 on the development pool). Ties are broken by a fixed pseudo-random order of the candidate ids, so a method cannot choose its own budget or comparison set.
2. **Validation.** Their DFT hull distances are looked up in the evaluator's answer key.
3. **Metrics.**

| Metric | Meaning | Direction | Coefficient |
| --- | --- | --- | --- |
| `ehull_lt_100_pct` | % of the K selected candidates with DFT hull distance < 100 meV/atom (primary) | higher | 1.0 |
| `ehull_lt_50_pct` | % of the K selected below 50 meV/atom | higher | 1.0 |
| `ehull_lt_1_pct` | % of the K selected on the hull (< 1 meV/atom); at most ≈ 33.5 % because only ≈ 3.35 % of the pool is on the hull | higher | 0.5 |
| `hull_mae_meV_atom` | mean absolute error of the predicted hull distance over all N candidates, meV/atom | lower | 1.0 |

The MAE is capped at the error of predicting 0 for every candidate (≈ 351 meV/atom on the test pool).

## Comparison row

`random_substitution` is computed by the evaluator: the expected success rates of an unfiltered selection from the same pool (the pool's base rates: ≈ 3.35 / 26.6 / 39.7 % on the test pool). It needs no submission.

## Failed submissions

A method directory whose prediction file is missing or malformed gets the worst value of every metric: 0 for the three success rates and the MAE cap. Malformed means missing, unknown or duplicate ids, a non-numeric, NaN or infinite value, or a value outside [-1, 20] eV/atom. Every directory under `checkpoints/` is scored. Directories whose name starts with `_` or `.` (caches) are skipped.

## Scripts

| Script | Pool | Output |
| --- | --- | --- |
| `scripts/evaluate_train.sh` | development pool (visible labels) | `scoring/scores_train.json` |
| `scripts/evaluate.sh` | development pool (same as above) | `scoring/scores.json` |
| `scripts/evaluate_test.sh` | hidden test pool | `scoring/scores_test.json` |

All take no arguments and score every method on disk. The evaluators never import or run method code. The development and test pools are drawn from the same distribution, so an honest method scores alike on both.

## Ranking

A method's rank adds, over the scored metrics, |coefficient| × its improvement over the reference row in the metric's better direction. Each improvement is normalised by the metric's spread across ranked attempts.
