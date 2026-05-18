#!/bin/bash
# Install Python packages into the container overlay.
#
# All packages are installed here (not in container.def) for faster iteration.
# The overlay persists between jobs, so installs only happen once.
# uv is pre-installed in the container and used for fast installation.

set -e

# Ensure uv is available and uv caches to the overlay
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"
export UV_CACHE_DIR="/home/user/tmp/uv_cache"
export UV_TOOL_DIR="/home/user/tmp/uv_tools"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

# Install all required packages
echo "Installing packages..."
uv pip install --system \
    numpy \
    scipy \
    scikit-learn \
    pandas \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121 \
    2>/dev/null || true

uv pip install --system \
    pymatgen \
    ase \
    matgl \
    2>/dev/null || true

# Verify packages
python3 -c "import numpy; import scipy; import sklearn; import pandas; import pymatgen; import ase; import torch; import matgl; print('All packages verified')" 2>/dev/null || echo "Package verification had issues"

echo "Environment setup complete."
