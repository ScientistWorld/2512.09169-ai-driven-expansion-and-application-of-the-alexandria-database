#!/bin/bash
# Install Python packages into the container overlay.
#
# All packages are installed here (not in container.def) for faster iteration.
# The overlay persists between jobs, so installs only happen once.
# uv is pre-installed in the container and used for fast installation.

set -e

mkdir -p /home/user/tmp
export UV_CACHE_DIR="/home/user/tmp/uv_cache"
export UV_TOOL_DIR="/home/user/tmp/uv_tools"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

# Install all required packages (don't redirect errors - we need to see failures)
echo "Installing packages..."
echo "Installing core packages..."
uv pip install --system \
    numpy \
    scipy \
    scikit-learn \
    pandas \
    pyarrow

echo "Installing PyTorch with CUDA 12.1..."
uv pip install --system \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

echo "Installing materials science packages..."
uv pip install --system \
    pymatgen \
    ase \
    matgl

# Verify packages
echo "Verifying packages..."
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sklearn; print('sklearn:', sklearn.__version__)"
python3 -c "import pandas; print('pandas:', pandas.__version__)"
python3 -c "import pyarrow; print('pyarrow:', pyarrow.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.version.cuda)"
python3 -c "import pymatgen; import importlib.metadata; print('pymatgen:', importlib.metadata.version('pymatgen'))"
python3 -c "import ase; print('ase:', ase.__version__)"
python3 -c "import matgl; print('matgl:', matgl.__version__)"
echo "All packages verified successfully!"

echo "Environment setup complete."
