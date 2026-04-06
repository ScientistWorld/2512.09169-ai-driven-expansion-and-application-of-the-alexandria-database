# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The core evaluation metric is the **success rate** of the candidate screening pipeline, measured as the fraction of DFT-validated structures at or below various convex hull distance thresholds:

| Metric | Description | Threshold | Higher is Better |
|--------|-----------|----------|-----------------|
| `ehull_lt_1_pct` | % of structures on/near the convex hull | E_hull < 1 meV/atom | Yes |
| `ehull_lt_50_pct` | % of structures very close to stable | E_hull < 50 meV/atom | Yes |
| `ehull_lt_100_pct` | % of structures near stable | E_hull < 100 meV/atom | Yes |

These thresholds define progressively relaxed definitions of "thermodynamically accessible" compounds.

Additional metrics for the dataset characterization:
- **disorder_rate**: Predicted fraction of substitutionally disordered compounds (should be 35-45% to match experimental databases)
- **space_group_diversity**: Number of distinct space groups represented
- **coordination_prevalence**: Distribution of coordination numbers across elements
- **convex_hull_connectivity**: Average degree and nobility of nodes in the stability network

For ML model evaluation (training/fine-tuning):
- **MAE**: Mean Absolute Error of energy predictions (lower is better)
- **F1 score**: Classification F1 for stability prediction (higher is better)

## Baselines and Targets

**Baseline (random substitution)**: Chemical substitution guided by random element choices yields only ~0.8% of candidates on the hull and ~36% within 100 meV/atom.

**ML-filtered targets** (from the paper's reported results):
- ALIGNN-filtered candidates: ~27% on hull, ~98% within 100 meV/atom
- This represents a ~3x improvement over baseline

**Comparison to other databases**:
- ICSD (experimental reference): ~35% disorder rate
- Materials Project: 25-31% disorder rate
- GNoME: 80-84% disorder rate
- Alexandria: 37-43% disorder rate (matches experimental databases)

## Evaluation Protocol

### For the discovery pipeline:
1. Generate a pool of candidate crystal structures (using any generation method)
2. Optionally pre-relax structures with an ML interatomic potential
3. Apply a filtering model to predict distance to the convex hull
4. Select the top-K candidates by predicted hull distance
5. Validate selected candidates (via DFT or by comparison to known stable compounds)
6. Report the fraction of validated candidates meeting each threshold

### For model training/fine-tuning:
1. Split available DFT data into train/val/test sets
2. Train the prediction model on the training set
3. Evaluate MAE on the test set
4. Report test-set performance

### Fair comparison:
- The baseline and proposed method must be evaluated on **the same candidate pool** to ensure a fair comparison.
- The number of DFT validations should be comparable across methods.
- The candidate pool should be large enough to be representative.
