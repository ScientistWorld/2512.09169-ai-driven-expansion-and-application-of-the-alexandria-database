# Evaluation Targets

## workflow_success_rate
Tests whether filtered candidate structures are closer to thermodynamic stability than an unfiltered held-out sample.

Primary metric: `ehull_lt_100_pct`, the percentage of selected candidates with DFT-labeled hull distance below 100 meV/atom.

Also tracked: `ehull_lt_1_pct`, `ehull_lt_50_pct`, `total_validated`, `mean_energy`, and `mean_energy_improvement`.

## alignn_model_accuracy

Tests whether the hull-distance predictor itself learns useful DFT convex-hull labels on held-out structures.

Primary metric: `mae_meV_atom`, the mean absolute error between predicted and DFT-labeled hull distance over the held-out candidate pool.

Also tracked: `training_samples_M`, the number of supervised DFT training examples in millions.
