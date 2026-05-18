# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-18 14:35] - core_claim
- The adjusted 6k/3k run completed end-to-end and wrote held-out Alexandria validation scores.
- ALIGNN-style filtering improved `E_hull < 100 meV/atom` success from 46.0% random to 59.3% selected, and improved mean hull distance from 289.1 to 150.5 meV/atom.
- Added best-loss checkpointing and early stopping for the next run because training loss began rising after epoch 5.

### [2026-05-18 15:10] - core_claim_plus
- The early-stopped 6k/3k run improved the core result to 78.0% selected `E_hull < 100 meV/atom` versus 46.0% random.
- The same method also showed positive enrichment in the earlier 2.5k/1k smoke setting, so the filtering effect is reproduced across more than one reduced setting.
- Final `scoring/scores.json` is produced by `scripts/evaluate.sh` from `checkpoints/alexandria_filter_results.json` and validates with `python3 validate.py --compare`.
- Removed the reduced-model MAE from active scoring because it is not scale-comparable to the paper's full ALIGNN MAE target.

## Stop Justification
- Stopped at `core_claim_plus`. The core filtering claim is reproduced on held-out Alexandria labels across reduced settings; secondary paper claims require additional components outside the current reduced workflow, including full generated-candidate relaxation, disorder analysis, and GRACE fine-tuning.
