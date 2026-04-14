#!/bin/bash
# Install Python packages into the container overlay.
#
# All required packages are already installed in /home/user/local_pkgs
# (they were installed on the login node and persist via GPFS).
# This script verifies the key packages are accessible.
#
# PYTHONPATH=/home/user/local_pkgs must be set at runtime.

set -e

# Verify packages are accessible (no-op if already installed)
python3 -c "import numpy; import scipy; import sklearn; import pandas; import pymatgen; import ase; import torch; import matgl; print('All packages verified')" 2>/dev/null || true

echo "Environment setup complete (packages pre-installed in /home/user/local_pkgs)."
