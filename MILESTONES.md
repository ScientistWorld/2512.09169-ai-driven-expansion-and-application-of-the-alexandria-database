# Reproduction Milestones

**Current: none** (GPU job queued — awaiting execution)

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-04-07] - none
- Workspace initialized with partial implementation from previous session
- Paper 2512.09169 (Alexandria Database) analyzed
- Method implementation in `method/`: pipeline.py, alignn_model.py, data_loader.py, structure_generator.py, mlip_relaxation.py
- Evaluation code in `eval/evaluate.py`
- Baseline in `baseline/random_substitution.py`
- `scoring/reference.json` with 4 experiments (workflow_success_rate, alignn_model_accuracy, disorder_rate_comparison, grace_finetuning)
- `scripts/run.sh` for GPU job execution
- `scripts/evaluate.sh` for evaluation
- `scripts/download.sh` for data download
- JARVIS 84K dataset downloaded (456MB parquet)
- Alexandria CSV downloaded (1.4GB CSV with 262K entries)
- Package installation: torch 2.5.1+cu121, pymatgen, ase, sklearn 1.8.0, matgl, numpy, scipy, pandas
- Validation passes: reference.json OK (4 experiments, weights sum to 1.0)
- GPU job submitted for method_runs milestone

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Write a brief explanation of WHY you are stopping at this milestone.
     What blocked you to reach the next milestone and you decided to stop?
     This is NOT a progress summary — the Progress Log above covers that.
     Example: "Stopping at core_claim because the full dataset requires
     proprietary access. Core claim validated on the public subset." -->

<!-- ALWAYS fill in this section when you wrap up. NEVER remove this section. -->
