#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

# Create tmp directory for UV cache (on GPFS with space)
mkdir -p /home/user/tmp

export UV_CACHE_DIR=/home/user/tmp
export UV_TOOL_DIR=/home/user/tmp
export UV_BUILD_DIR=/home/user/tmp
export UV_LINK_MODE=copy

UV="/usr/local/bin/uv"

# Step 1: Install numpy FIRST to avoid circular import with scipy
# scipy 1.17.1 requires numpy<2, so we pin numpy 1.26.4
$UV pip install --system "numpy==1.26.4"

# Step 2: Core scientific computing packages
$UV pip install --system \
    scipy \
    scikit-learn \
    pandas \
    networkx \
    joblib \
    pyarrow \
    matplotlib

# Step 3: Deep learning framework (GPU version with CUDA 12.1 support)
$UV pip install --system \
    "torch==2.5.1+cu121" \
    torchvision \
    --index-url https://download.pytorch.org/whl/cu121

# Step 4: Materials science packages
$UV pip install --system \
    pymatgen \
    ase \
    monty \
    matgl

# Step 5: IDNA and certifi (commonly corrupted by UV --link-mode=copy)
$UV pip install --system idna certifi

echo "Environment setup complete."
