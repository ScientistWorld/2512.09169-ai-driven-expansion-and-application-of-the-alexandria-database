#!/bin/bash
# Job submission script for the Alexandria materials discovery workflow.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (all data must be pre-downloaded)
#   - Packages installed via setup.sh in /home/user/local_pkgs/ (overlay, read-write)

set -e

cd /home/user

# Packages are in the overlay at /home/user/local_pkgs
export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"

mkdir -p checkpoints logs

echo "======================================"
echo "Alexandria Discovery — Job Start"
echo "======================================"
echo "Job started at: $(date)"

# Verify core packages
echo ""
echo "[0] Verifying packages..."
python3 -c "import numpy; import scipy; import sklearn; import pandas; import pymatgen; import ase; import torch; import matgl; print('numpy:', numpy.__version__, '| torch:', torch.__version__, '| CUDA:', torch.version.cuda, '| matgl:', matgl.__version__)"

# Verify data
echo ""
echo "[1] Verifying data..."
ls -lh data/downloads/alexandria_00000.json.bz2
ls -lh data/downloads/MatraGenoa3M.tar.gz

# ============================================================
# Step 1: Run reduced Alexandria filter benchmark on real structures
# ============================================================
echo ""
echo "[1/3] Training hull-distance predictor and filtering held-out candidates..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_alexandria_filter_benchmark

run_alexandria_filter_benchmark(
    train_samples=6000,
    candidate_samples=3000,
    n_selected=150,
    epochs=11,
    seed=42,
    output_dir='checkpoints',
    dataset_path='data/downloads/alexandria_00000.json.bz2',
)
" 2>&1 | tee logs/train.log

# ============================================================
# Step 2: Evaluate and save primary scores before optional demos
# ============================================================
echo ""
echo "[2/3] Evaluating primary held-out results..."
bash scripts/evaluate.sh m3gnet_alignn_filter checkpoints

# ============================================================
# Step 3: Exercise generated-candidate workflow path
# ============================================================
echo ""
echo "[3/3] Running Matra-Genoa generated-candidate filtering demo..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_generated_relaxed_filtering_demo

run_generated_relaxed_filtering_demo(
    model_path='checkpoints/alignn_lite_hull.pt',
    archive_path='data/downloads/MatraGenoa3M.tar.gz',
    max_candidates=64,
    n_selected=16,
    relax_method='simple',
    max_relax_steps=5,
    output_dir='checkpoints',
)
" 2>&1 | tee logs/generated_workflow.log

echo ""
echo "Job completed at: $(date)"
echo "======================================"
