# Progress

## What Works

- Paper analysis: identified core claim (ML-filtered materials discovery achieves 99.3% candidates within 100 meV/atom of convex hull), key methods (ALIGNN, M3GNet, Matra-Genoa), and datasets (JARVIS 84K, Alexandria)
- Method implementation: reduced Alexandria held-out benchmark with an ALIGNN-style atom graph plus bond-angle line-graph predictor trained on DFT hull-distance labels, followed by top-k filtering and held-out validation
- Data loading: Alexandria CSV snapshot in `data/downloads/alexandria.csv`
- Evaluation code: success rate computation from actual held-out `e_above_hull` labels and model MAE; no paper-value estimates are used for scores
- All packages installed: torch 2.5.1+cu121 (GPU), pymatgen, ase, sklearn, matgl, numpy, scipy, pandas
- Validation: reference.json passes validation (4 experiments, weights=1.0)

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->

## Remaining

- `method_runs`: Submit GPU job, verify pipeline executes end-to-end
- `core_claim`: Confirm filtered candidates improve `E_hull < 100 meV/atom` and mean hull distance over random held-out selection
- `core_claim_plus`: Test additional settings (different n_candidates, n_selected)
- `secondary_claims`: Reproduce disorder rate and GRACE fine-tuning experiments
- Build `scripts/reproduce.sh` end-to-end script
- Complete `scoring/scores.json` with actual job results

## Issues

- Continuation audit found stale surrogate checkpoints from a previous run and no `alexandria_filter_results.json`; evaluation now fails closed unless the held-out Alexandria artifact exists.
- The previous fallback evaluator estimated success rates from paper values; those estimated metrics were removed.
- Deterministic representative coordinates are used for the Alexandria CSV summary because the downloaded CSV lacks atomic coordinates.
- Login node disk full (99.5% on /usr/local): worked around by using uv pip install to system Python, packages persist on GPFS overlay
- Sklearn 1.8.0 initially caused segfaults on login node (disk pressure); resolved after reinstallation
- Torch CPU-only installed initially: force-reinstalled with cu121 index URL
- Git push fails: local_pkgs/ too large for GitHub; added to .gitignore but `git rm --cached` slow on GPFS
- GPFS performance: du, git operations slow; background tasks sometimes timeout

## Deviations from Paper

- Paper scale: 4.4M ALIGNN training datapoints and 119M generated candidates. This reproduction uses a reduced Alexandria split for the first job to fit the 1-hour test-node smoke run.
- Paper candidate source: Matra-Genoa generated structures. This first benchmark uses held-out Alexandria structures as the candidate pool so final validation can use available DFT `e_above_hull` labels without VASP.
- Paper relaxation: Orb-v2 or M3GNet preliminary relaxation before ALIGNN. The downloaded CSV does not include full pre-relaxation trajectories; the reduced benchmark validates the central ALIGNN hull-distance filtering step on DFT-labeled structures.
- Paper model: full ALIGNN implementation. This reproduction implements a smaller ALIGNN-style atom graph plus line-graph network with bond-angle message passing to preserve the core computation at feasible scale.
