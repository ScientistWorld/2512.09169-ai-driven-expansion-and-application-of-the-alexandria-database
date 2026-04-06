# Overview

- **Paper ID:** 2512.09169
- **Title:** AI-Driven Expansion and Application of the Alexandria Database
- **Domain:** Computational Materials Science / Materials Discovery
- **TL;DR:** A multi-stage workflow combining generative models, ML interatomic potentials, and graph neural networks achieves 99% success rate in identifying thermodynamically stable materials — 3x better than random chemical substitution.

## Short Summary

This paper presents a major expansion of the Alexandria database (now 5.8 million DFT-calculated structures) and an optimized multi-stage workflow for computational materials discovery. The workflow uses Matra-Genoa for generative structure prediction, Orb-v2 for fast geometry relaxation, and ALIGNN for predicting proximity to the thermodynamic convex hull. This combination filters 119 million candidates down to the most promising ones for expensive DFT validation, achieving 99.3% of validated structures within 100 meV/atom of the convex hull — compared to only 36.2% for random substitution baselines.

## Key Results

- **99.3%** of ALIGNN-filtered candidates are within 100 meV/atom of the DFT convex hull (vs 36.2% for random substitution)
- **27.4%** of ALIGNN-filtered candidates are on the convex hull itself (vs 0.8% for random)
- The expanded Alexandria database contains **5.8 million structures** with **175 thousand** thermodynamically stable compounds
- Predicted disorder rates (37-43%) match experimental databases (ICSD: 35%), confirming physically realistic ordered structures
- Fine-tuning GRACE on the new sAlex25 dataset achieves F1=0.895 and MAE=21.2 meV/atom on the WBM benchmark
