# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper's main contribution is a **multi-stage computational materials discovery workflow** that achieves unprecedented success rates in identifying thermodynamically stable crystal structures. The key innovation is not a single model, but the strategic orchestration of complementary ML tools: a generative model for structure proposal, a universal ML interatomic potential (uMLIP) for fast geometry relaxation, and a specialized graph neural network for predicting proximity to the convex hull.

## Approach

The workflow consists of four stages:

### Stage 1: Structure Generation
Candidate crystal structures are proposed using **Matra-Genoa**, an autoregressive transformer generative model built on invertible tokenized representations of symmetrized crystals. Unlike random or prototype-based generation, this learns the distribution of stable crystal structures from existing databases and can propose entirely new compositions and structures.

### Stage 2: Preliminary Relaxation
Generated structures are pre-relaxed using a **universal machine learning interatomic potential (uMLIP)**, specifically **Orb-v2**. This brings structures close to their energy minimum at a fraction of the cost of DFT. Orb-v2 replaced the earlier M3GNet model due to superior accuracy-cost trade-off.

### Stage 3: Distance-to-Hull Prediction
Structures are scored by a specialized **ALIGNN** (Atomistic Line Graph Neural Network) model trained to predict the DFT-calculated distance to the convex hull. The paper shows that ALIGNN predictions are far more accurate than directly using MLIP energies for this purpose — ALIGNN achieves 33 meV/atom MAE (vs much worse for direct energy-based methods). Candidates are filtered by a threshold (typically 25-200 meV/atom) based on predicted hull distance.

### Stage 4: DFT Validation
The top candidates are finally validated with full DFT calculations and inserted into the Alexandria database.

## Main Claims

1. **Primary claim (core)**: The multi-stage ML-filtered workflow achieves ~99% of DFT-validated candidates within 100 meV/atom of the convex hull, compared to ~36% for random chemical substitution — a nearly 3x improvement.

2. **Key insight**: Using a specialized convex-hull-distance predictor (ALIGNN) is far more effective than using MLIP energies directly. ALIGNN focuses on local energy minima rather than the entire potential energy surface, effectively reducing the input space.

3. **Scale**: The workflow generated 119 million candidate structures and added 1.3 million DFT-validated compounds, including 74 thousand new thermodynamically stable materials, to the Alexandria database.

4. **Quality**: The predicted disorder rate (37-43%) closely matches experimental databases (ICSD: 35%), confirming the workflow generates physically realistic ordered structures — unlike other large-scale AI-generated datasets.

5. **Dataset contribution**: The expanded Alexandria database now contains 5.8 million structures with 175 thousand compounds on the convex hull. A subsampled version (sAlex25) with 14 million out-of-equilibrium structures along relaxation trajectories is released for training universal force fields.
