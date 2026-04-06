# Research Direction

<!-- Do not edit this unless you decide to stop -->

## Research Problem

The core question in computational materials discovery is: **given a large pool of candidate crystal structures, how do we efficiently identify the subset most likely to be thermodynamically stable?** Direct DFT validation is too expensive to apply to all candidates, so we need ML-based filtering. The challenge is that predicting thermodynamic stability requires understanding the entire energy landscape — not just local atomic environments.

## Core Contribution

The paper's key innovation is using a **dedicated convex-hull distance predictor** (ALIGNN) instead of relying on ML interatomic potential (MLIP) energies directly. The insight is that ALIGNN focuses on local energy minima (where structures relax to) rather than the full potential energy surface, making it far more accurate for stability prediction.

The scientist should work on improving **the accuracy of convex-hull distance prediction** from crystal structures.

## Approach Scope

The scientist may work on:

### Improving the distance predictor
- Better graph neural network architectures for crystal structure representation
- Training procedures (data augmentation, curriculum learning, loss functions)
- Multi-fidelity approaches (combining MLIP and DFT data)
- Incorporating additional structural information (symmetry, coordination, bonding)

### Improving the generation pipeline
- Better candidate generation strategies
- Pre-filtering before the ML prediction step
- Iterative generation with active learning

### Improving the relaxation pipeline
- Better ML interatomic potentials
- Ensemble approaches combining multiple MLIPs

## Out of Bounds

- **Replacing GNN with composition-only models**: The paper explicitly shows that composition-only features are insufficient (random substitution baseline uses composition implicitly and achieves 36% vs 98%+)
- **Using experimental energies instead of DFT**: The entire evaluation is based on DFT-calculated convex hull distances
- **Skipping the ML filtering step**: Random selection on the same pool is the baseline
- **Generating candidates from pre-existing databases without modification**: The point is to discover NEW materials, not find existing ones
