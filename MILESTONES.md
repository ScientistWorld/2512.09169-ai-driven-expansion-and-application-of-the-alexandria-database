# Reproduction Milestones

**Current: method_runs**

## Progress Log
- Build fix #1: Added Python 3.12 via deadsnakes PPA
- Build fix #2: Removed python3.12-distutils (not in deadsnakes for jammy)
- Build fix #3: Added DEBIAN_FRONTEND=noninteractive for tzdata timeout
- Build fix #4: Switched to uv pip install in setup.sh (packages in overlay)
- Build fix #5: Fixed PYTHONPATH/PATH in run.sh for --cleanenv
- Build fix #6: Fixed pymatgen version check (importlib.metadata)
- Build fix #7: Fixed Lattice.orthorhombic missing angle args in structure_generator.py
- Build fix #8: Added pyarrow to setup.sh for parquet reading
- **Job f0ad4c03 completed (rc=0)** — packages all work, pipeline starts but has code bugs
- Current: fixing pipeline bugs and re-submitting

## Stop Justification
- Awaiting GPU job run with pipeline fixes applied
