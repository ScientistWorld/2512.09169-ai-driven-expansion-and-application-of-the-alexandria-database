# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12] - none
- Read paper thoroughly: Alexandria database expansion with ML-driven materials discovery
- Core claim: Multi-stage ML workflow achieves 99% success rate (within 100 meV/atom of convex hull)
- Key methods: M3GNet + Orb-v2 relaxation, ALIGNN scoring, Matra-Genoa generation

### [2026-04-12] - method_runs
- Environment setup blocked by login node disk (64MB /fuse partition)
- Root cause identified: All Python packages install to /usr/local which is on 64MB /fuse
- Key fix: Use local_pkgs on GPFS (500TB) with PYTHONPATH=/home/user/local_pkgs
- Compute container will have proper CUDA base image + GPU packages from nvidia/cuda
- Pipeline: M3GNet relaxation via matgl + PyTorch surrogate model training on JARVIS 84K
- Submitting first GPU test job

## Stop Justification
- Completed at milestone `method_runs`.
