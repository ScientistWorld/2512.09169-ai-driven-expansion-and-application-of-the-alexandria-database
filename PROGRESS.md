# Progress

## What Works

- Paper analysis: identified core claim (ML-filtered materials discovery achieves 99.3% candidates within 100 meV/atom of convex hull), key methods (ALIGNN, M3GNet, Matra-Genoa), and datasets (JARVIS 84K, Alexandria)
- Method implementation: multi-stage pipeline with structure generation, MLIP relaxation, ALIGNN/surrogate scoring, ML-filtered selection
- Data loading: JARVIS 84K (83,421 entries, 456MB), Alexandria CSV (262K entries, 1.4GB)
- Evaluation code: success rate computation, baseline comparison, scoring
- All packages installed: torch 2.5.1+cu121 (GPU), pymatgen, ase, sklearn, matgl, numpy, scipy, pandas
- Validation: reference.json passes validation (4 experiments, weights=1.0)

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->

## Remaining

- `method_runs`: Submit GPU job, verify pipeline executes end-to-end
- `core_claim`: Get ML-filtered candidates with better formation energies than random selection
- `core_claim_plus`: Test additional settings (different n_candidates, n_selected)
- `secondary_claims`: Reproduce disorder rate and GRACE fine-tuning experiments
- Build `scripts/reproduce.sh` end-to-end script
- Complete `scoring/scores.json` with actual results
- Complete `scoring/TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`

## Issues

- Login node disk full (99.5% on /usr/local): worked around by using uv pip install to system Python, packages persist on GPFS overlay
- Sklearn 1.8.0 initially caused segfaults on login node (disk pressure); resolved after reinstallation
- Torch CPU-only installed initially: force-reinstalled with cu121 index URL
- Git push fails: local_pkgs/ too large for GitHub; added to .gitignore but `git rm --cached` slow on GPFS
- GPFS performance: du, git operations slow; background tasks sometimes timeout

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

