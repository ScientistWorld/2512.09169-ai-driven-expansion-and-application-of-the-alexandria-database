# Evaluation Targets

## workflow_success_rate
Tests whether filtered candidate structures are closer to thermodynamic stability than an unfiltered held-out sample.

Primary metric: `ehull_lt_100_pct`, the percentage of selected candidates with DFT-labeled hull distance below 100 meV/atom.

Also tracked: `ehull_lt_1_pct`, `ehull_lt_50_pct`, `total_validated`, `mean_energy`, and `mean_energy_improvement`.
