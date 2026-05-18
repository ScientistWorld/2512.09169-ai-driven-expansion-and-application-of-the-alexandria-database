# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-18 12:15] - none
- Replaced unsupported estimated scores with an evaluator that reads actual held-out validation artifacts.
- Added a reduced ALIGNN-style line-graph hull-distance benchmark for the next submitted job.

### [2026-05-18 12:55] - method_runs
- The reduced ALIGNN-style hull-distance filtering pipeline ran end-to-end on a GPU test node.
- It wrote `checkpoints/alexandria_filter_results.json` and real held-out scores from Alexandria `e_above_hull` labels.
- First run enriched `E_hull < 100 meV/atom` candidates from 40.5% random to 48.0% selected, but the effect is not strong enough to claim `core_claim`.

### [2026-05-18 13:50] - method_runs
- Cancelled the 10k/5k follow-up because it stayed silent in graph construction for 40 minutes.
- Added graph construction progress logging and resized the next job to 6k train, 3k candidate, top 150 selection, 20 epochs.

## Stop Justification
- Not stopped. Next action submits a larger filtering job to improve the core-claim result.
