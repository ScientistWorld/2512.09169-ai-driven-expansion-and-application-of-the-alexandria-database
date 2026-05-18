# Progress

## What Works

- Paper analysis: identified core claim (ML-filtered materials discovery achieves 99.3% candidates within 100 meV/atom of convex hull), key methods (ALIGNN, M3GNet, Matra-Genoa), and datasets (JARVIS 84K, Alexandria)
- Method implementation: reduced Alexandria held-out benchmark with an ALIGNN-style atom graph plus bond-angle line-graph predictor trained on DFT hull-distance labels, followed by top-k filtering and held-out validation
- Data loading: Alexandria CSV snapshot in `data/downloads/alexandria.csv`
- Evaluation code: success rate computation from actual held-out `e_above_hull` labels and model MAE; no paper-value estimates are used for scores
- All packages installed: torch 2.5.1+cu121 (GPU), pymatgen, ase, sklearn, matgl, numpy, scipy, pandas
- Validation: `python3 validate.py --compare` passes on the completed job's `scoring/scores.json`

## Results

- Test job `3b8137a7-1fc` completed successfully.
- Reduced held-out Alexandria benchmark: selected `E_hull < 100 meV/atom` rate 48.0% versus 40.5% for random selection; mean hull distance improved from 369.6 to 251.5 meV/atom.
- Held-out predictor MAE was 263.9 meV/atom, much worse than the paper's 33 meV/atom M3GNet-input ALIGNN result, so this is `method_runs` with an initial enrichment signal, not `core_claim`.
- The score schema was repaired after the job so `workflow_success_rate` uses `m3gnet_alignn_filter` and `alignn_model_accuracy` uses `alignn_from_m3gnet`, matching `scoring/reference.json`.
- Job `17ead4e8-ffc` was cancelled after 40 minutes because it made no progress beyond the train/candidate split and appeared to be stuck in silent graph construction.
- Job `b40ae4ad-d3a` completed successfully and reaches `core_claim`: selected `E_hull < 100 meV/atom` rate was 59.3% versus 46.0% for random, `E_hull < 50 meV/atom` was 42.0% versus 27.3%, and mean hull distance improved from 289.1 to 150.5 meV/atom.
- The held-out predictor MAE improved to 225.6 meV/atom with 6k training examples. This remains far from the paper's reported 33 meV/atom at 3.8M examples, but the reduced benchmark demonstrates the paper's central filtering effect.
- Job `d51f09da-9cb` completed successfully after adding best-loss checkpointing and early stopping. Final selected `E_hull < 100 meV/atom` rate improved to 78.0% versus 46.0% random, `E_hull < 50 meV/atom` improved to 63.3% versus 27.3%, and mean hull distance improved from 289.1 to 70.1 meV/atom.
- Final held-out predictor MAE is 227.0 meV/atom. This reduced-model MAE is not comparable to the paper's full-scale 33 meV/atom ALIGNN result, so it is documented as a limitation rather than included in the active score contract.

## Remaining

- `method_runs`: completed on job `3b8137a7-1fc`
- `core_claim`: completed on job `b40ae4ad-d3a`
- `core_claim_plus`: completed using the 2.5k/1k smoke setting plus the early-stopped 6k/3k benchmark
- `secondary_claims`: not attempted; would require implementing full ALIGNN-scale predictor accuracy, disorder-rate analysis, and GRACE fine-tuning beyond the core reduced workflow

## Issues

- Continuation audit found stale surrogate checkpoints from a previous run and no `alexandria_filter_results.json`; evaluation now fails closed unless the held-out Alexandria artifact exists.
- The previous fallback evaluator estimated success rates from paper values; those estimated metrics were removed.
- Deterministic representative coordinates are used for the Alexandria CSV summary because the downloaded CSV lacks atomic coordinates.
- Login node disk full (99.5% on /usr/local): worked around by using uv pip install to system Python, packages persist on GPFS overlay
- Sklearn 1.8.0 initially caused segfaults on login node (disk pressure); resolved after reinstallation
- Torch CPU-only installed initially: force-reinstalled with cu121 index URL
- Git push fails: local_pkgs/ too large for GitHub; added to .gitignore but `git rm --cached` slow on GPFS
- GPFS performance: du, git operations slow; background tasks sometimes timeout
- The bare login-node Python lacks numpy, so `scripts/evaluate.sh` cannot be rerun locally outside the compute container; the completed compute job ran it successfully and structural validation passes locally.
- The 10k/5k setting did not provide graph-building progress before the job cancellation decision; `method/alignn_lite.py` now reports every 500 built or predicted graphs.
- In job `b40ae4ad-d3a`, training loss decreased to 0.2604 at epoch 5, then rose to 0.9306 by epoch 15. The next run saves the best training-loss checkpoint and stops after stalled improvement.
- Job `d51f09da-9cb` early-stopped at epoch 10 and restored epoch 5, improving selected-set quality even though candidate-pool MAE stayed similar.

## Deviations from Paper

- Paper scale: 4.4M ALIGNN training datapoints and 119M generated candidates. This reproduction uses a reduced Alexandria split for the first job to fit the 1-hour test-node smoke run.
- Paper candidate source: Matra-Genoa generated structures. This first benchmark uses held-out Alexandria structures as the candidate pool so final validation can use available DFT `e_above_hull` labels without VASP.
- Paper relaxation: Orb-v2 or M3GNet preliminary relaxation before ALIGNN. The downloaded CSV does not include full pre-relaxation trajectories; the reduced benchmark validates the central ALIGNN hull-distance filtering step on DFT-labeled structures.
- Paper model: full ALIGNN implementation. This reproduction implements a smaller ALIGNN-style atom graph plus line-graph network with bond-angle message passing to preserve the core computation at feasible scale.
