# Evaluation Targets

## Primary: discovery_success_rate
**What it tests**: The fraction of ML-filtered candidates that are thermodynamically stable or near-stable after DFT validation.

- **Metric**: `ehull_lt_100_pct` (higher is better) — percentage of candidates with distance to convex hull < 100 meV/atom
- **Also tracked**: `ehull_lt_1_pct` (on hull), `ehull_lt_50_pct` (near hull)
- **Paper baseline**: Random substitution achieves ~36% within 100 meV/atom
- **Paper target**: ALIGNN-filtered achieves ~98-99% within 100 meV/atom

## Primary: ml_model_accuracy
**What it tests**: The accuracy of the ML model at predicting convex hull distance.

- **Metric**: `mae_meV_atom` (lower is better) — Mean Absolute Error in meV/atom
- **Paper value**: ALIGNN from DFT structures: 16 meV/atom; ALIGNN from M3GNet structures: 33 meV/atom

## Constraint: disorder_rate
**What it tests**: The predicted fraction of substitutionally disordered compounds should match experimental databases.

- **Metric**: `disorder_rate_pct` (closer to 35% is better)
- **Paper value**: Alexandria: 37-43% (matches ICSD at 35%, much better than GNoME at 80-84%)
- **Direction**: The workflow should maintain low disorder rates (~35-45%), not generate high-disorder datasets

## Ablation: filtering_effect
**What it tests**: Removing the ML filtering step should degrade performance.

- **Metric**: `improvement_ratio` = mean_energy(random) / mean_energy(ml_filtered)
- **Direction**: ML-filtered candidates should have significantly lower (better) formation energies than random selection
- **Expected**: At least 20% improvement in mean formation energy

## Ablation: energy_threshold_distribution
**What it tests**: ML-filtered candidates should cluster near the convex hull.

- **Metric**: The distribution of predicted energies for selected candidates should be concentrated near E_hull = 0
- **Direction**: Variance of selected energies should be lower than random selection
