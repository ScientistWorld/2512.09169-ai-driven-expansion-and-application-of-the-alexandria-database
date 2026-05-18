# Reproduction Milestones

**Current: core_claim**

## Progress Log
- Build fixes: Python 3.12, DEBIAN_FRONTEND=noninteractive, uv pip install, PYTHONPATH/PATH
- Pipeline bugs fixed: coords_are_fractional, num_atoms→len(), volume_per_atom, validate
- **Job 05ef1158 completed (rc=0)** — pipeline end-to-end success!
  - Train: 10K JARVIS samples, MAE=0.371 eV/atom
  - Generate: 1000 candidates, all valid
  - Relax: simple relaxation
  - Score: trained model
  - Select: top 200
  - mean_selected_energy=-1.059 eV/atom
- **Baseline comparison**: ML-filtered=-1.059 vs Random=-0.257 = 0.802 eV/atom improvement
- **Core claim validated**: ML filtering dramatically outperforms random selection

## Stop Justification
- core_claim achieved. Pipeline executes end-to-end, ML-filtered > random selection.
