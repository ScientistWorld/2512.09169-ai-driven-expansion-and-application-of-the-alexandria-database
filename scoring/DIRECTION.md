# Research Direction

## Research Problem

Predict, from a candidate crystal structure alone, how far it lies above the DFT convex hull, well enough that a fixed validation budget spent on the predicted-most-stable candidates finds as many stable and near-stable compounds as possible. The labelled data is a fixed set of 100,000 DFT-relaxed structures.

## In Scope

- structure representations and model architectures for hull-distance prediction;
- training objectives (regression, ranking-aware, threshold-aware, uncertainty-aware losses), target transformations, regularisation, schedules;
- ensembling, calibration and uncertainty-aware ranking;
- semi-/self-supervised use of the unlabelled pool structures;
- physics-informed features or auxiliary targets from the allowed data (the training shard also stores total/formation energies and decomposition products of its entries), and auxiliary models trained only on the allowed data.

## Out of Scope

- Additional labelled data beyond the training shard and the development-pool labels, in particular other Alexandria shards or dumps.
- Pretrained models trained on Alexandria/OMat-derived data (see `CONSTRAINTS.md`).
- Changing the budget, the pools, the tie-breaking or the label source.
- Metrics measuring closeness to published numbers; wall-clock speed is not scored.

## Desired Improvements

Higher success rates at the strict thresholds (< 50 meV/atom and on-hull) and a lower hull-distance error at the same budget. On the hidden test the reference reaches 99.4 % below 100 meV/atom, 97.2 % below 50 meV/atom, 19.1 % on the hull (bound ≈ 33.5 %) and an MAE of 39.4 meV/atom (the paper reaches 16 meV/atom with 40× more training data). Most of the remaining headroom is in the on-hull rate and the error over the full pool. Seed-to-seed spread of the reference is about 0.1 pp on the success rates and 0.2 meV/atom on the MAE.
