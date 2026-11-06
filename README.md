# AI-Driven Expansion and Application of the Alexandria Database

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.09169"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.09169-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.09169](https://arxiv.org/abs/2512.09169) |
|:---|:---|
| **Domain** | Computational Materials Science / Materials Discovery |
| **TL;DR** | A multi-stage workflow combining generative models, ML interatomic potentials, and graph neural networks achieves 99% success rate in identifying thermodynamically stable materials — 3x better than random chemical substitution. |

## Summary

This paper presents a major expansion of the Alexandria database (now 5.8 million DFT-calculated structures) and an optimized multi-stage workflow for computational materials discovery. The workflow uses Matra-Genoa for generative structure prediction, Orb-v2 for fast geometry relaxation, and ALIGNN for predicting proximity to the thermodynamic convex hull. This combination filters 119 million candidates down to the most promising ones for expensive DFT validation, achieving 99.3% of validated structures within 100 meV/atom of the convex hull — compared to only 36.2% for random substitution baselines.

## Problem

Computational materials discovery often produces far more candidate crystal structures than can be validated with density functional theory (DFT). DFT hull-distance calculations are accurate enough to decide whether a candidate is thermodynamically stable or near-stable, but they are too expensive to apply indiscriminately to every generated structure.

The benchmark problem is to rank or filter a large pool of candidate crystal structures so that a fixed validation budget is spent on candidates most likely to lie near the thermodynamic convex hull.

## The paper's method

The paper's main contribution is a **multi-stage computational materials discovery workflow** that achieves unprecedented success rates in identifying thermodynamically stable crystal structures. The key innovation is not a single model, but the strategic orchestration of complementary ML tools: a generative model for structure proposal, a universal ML interatomic potential (uMLIP) for fast geometry relaxation, and a specialized graph neural network for predicting proximity to the convex hull.

## Key results of the paper

- **99.3%** of ALIGNN-filtered candidates are within 100 meV/atom of the DFT convex hull (vs 36.2% for random substitution)
- **27.4%** of ALIGNN-filtered candidates are on the convex hull itself (vs 0.8% for random)
- The expanded Alexandria database contains **5.8 million structures** with **175 thousand** thermodynamically stable compounds
- Predicted disorder rates (37-43%) match experimental databases (ICSD: 35%), confirming physically realistic ordered structures
- Fine-tuning GRACE on the new sAlex25 dataset achieves F1=0.895 and MAE=21.2 meV/atom on the WBM benchmark

## Run it

```bash
pip install sciworld
sw research 2512.09169 --mode innovate --agent claude-code
sw evaluate 2512.09169
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

