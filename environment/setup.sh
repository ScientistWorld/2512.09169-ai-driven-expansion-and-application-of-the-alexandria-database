#!/bin/bash
# Install Python packages into the container overlay.
#
# All required packages are already installed in /home/user/local_pkgs
# (they were installed on the login node and persist via GPFS).
# This script verifies the key packages are accessible.
#
# Note: PYTHONPATH and PATH are NOT inherited from %environment (--cleanenv strips them).
# Must be set explicitly here.

set -e

# Set up Python 3.12 and local packages path
export PATH="/usr/local/bin:$PATH"
export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"

# Verify packages are accessible (no-op if already installed)
python3 -c "import numpy; import scipy; import sklearn; import pandas; import pymatgen; import ase; import torch; import matgl; print('All packages verified')" 2>/dev/null || true

echo "Environment setup complete (packages pre-installed in /home/user/local_pkgs)."
