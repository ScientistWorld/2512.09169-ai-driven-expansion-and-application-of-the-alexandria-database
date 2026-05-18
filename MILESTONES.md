# Reproduction Milestones

**Current: none**

## Progress Log
- Build fix #1: Added Python 3.12 via deadsnakes PPA — previous container.sif (Apr17) predates fix
- Build fix #2: Removed python3.12-distutils (not in deadsnakes for jammy) — previous build failed at install step
- Build fix #3: Touched container.def to trigger rebuild

## Stop Justification
- Awaiting GPU job run with Python 3.12 container (rebuild triggered)
