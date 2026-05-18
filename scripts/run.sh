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
ls -lh data/jarmat/jarvis_84k.parquet

# ============================================================
# Step 1: Train stability prediction model
# ============================================================
echo ""
echo "[1/3] Training stability prediction model..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import train_model_on_dataset, run_discovery_pipeline, run_baseline_comparison
model_path = train_model_on_dataset(
    dataset_name='jarvis',
    max_samples=20000,
    epochs=50,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
)
print(f'Model saved to: {model_path}')
" 2>&1 | tee logs/train.log

# ============================================================
# Step 2: Run ML-filtered discovery pipeline
# ============================================================
echo ""
echo "[2/3] Running ML-filtered discovery pipeline..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_discovery_pipeline, run_baseline_comparison

print('=== Running ML-filtered pipeline ===')
pipeline_results = run_discovery_pipeline(
    n_candidates=5000,
    n_selected=500,
    generation_method='random',
    relax_method='simple',
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Pipeline: mean_selected_energy={pipeline_results.get(\"mean_selected_energy\", \"N/A\")}')

print('=== Running baseline comparison ===')
comparison_results = run_baseline_comparison(
    n_candidates=5000,
    n_selected=500,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Comparison: mean_improvement={comparison_results.get(\"improvement\", {}).get(\"mean_energy_delta\", \"N/A\")}')
" 2>&1 | tee logs/pipeline.log

# ============================================================
# Step 3: Evaluate and save scores
# ============================================================
echo ""
echo "[3/3] Evaluating results..."
bash scripts/evaluate.sh ml_filtered checkpoints

echo ""
echo "Job completed at: $(date)"
echo "======================================"
