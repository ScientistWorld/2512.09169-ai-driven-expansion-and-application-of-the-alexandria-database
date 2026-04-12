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

# Core scientific computing packages (install to system)
$UV pip install --system \
    numpy \
    scipy \
    scikit-learn \
    pandas \
    networkx \
    joblib \
    pyarrow \
    matplotlib

# Deep learning framework (GPU version with CUDA 12.1 support)
$UV pip install --system \
    torch \
    torchvision \
    --index-url https://download.pytorch.org/whl/cu121

# Materials science packages
$UV pip install --system \
    pymatgen \
    ase \
    pyxtal \
    monty \
    matgl

# HuggingFace datasets for loading materials data
$UV pip install --system \
    datasets \
    huggingface_hub

echo "Environment setup complete."
