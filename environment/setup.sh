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

# Create tmp directory for UV
mkdir -p /home/user/tmp

# Set UV cache to local directory to avoid /tmp space issues
export UV_CACHE_DIR=/home/user/tmp
export UV_TOOL_DIR=/home/user/tmp
export UV_BUILD_DIR=/home/user/tmp

# Core scientific computing packages
uv pip install --system \
    numpy \
    scipy \
    scikit-learn \
    pandas \
    matplotlib \
    networkx

# Deep learning framework (CPU version for broad compatibility)
# GPU version will use CUDA if available
uv pip install --system \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# Materials science packages
uv pip install --system \
    pymatgen \
    ase \
    pyxtal \
    monty \
    matgl

# HuggingFace datasets for loading materials data
uv pip install --system \
    datasets \
    huggingface_hub

echo "Environment setup complete."
