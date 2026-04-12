#!/bin/bash
# Job submission script for the Alexandria materials discovery workflow.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (all data must be pre-downloaded)
#   - local_pkgs contains numpy, scipy, sklearn, pandas, pymatgen, ase, matgl

set -e

cd /home/user

# Add local packages to PYTHONPATH (before system path for version control)
export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"

echo "======================================"
echo "Alexandria Discovery — Job Start"
echo "======================================"
echo "Job started at: $(date)"
echo "Python: $(which python3)"
echo "PYTHONPATH: $PYTHONPATH"

# Verify core packages
echo ""
echo "[0] Verifying packages..."
python3 -c "
import sys
# Test local packages
import numpy; import scipy; import sklearn; import pandas
import pymatgen; import ase
print('numpy:', numpy.__version__)
print('scipy:', scipy.__version__)
print('sklearn:', sklearn.__version__)
print('pandas:', pandas.__version__)
print('pymatgen: OK')
print('ase:', ase.__version__)

# Test torch from container
import torch
print('torch:', torch.__version__, '| CUDA:', torch.version.cuda)

# Test matgl
import matgl
print('matgl:', matgl.__version__)
"

# Verify data
echo ""
echo "[1] Verifying data..."
ls -lh data/jarmat/jarvis_84k.parquet
ls -lh data/alexandria/alexandria.csv 2>/dev/null || echo "  (alexandria.csv not present, using JARVIS only)"

# ============================================================
# Step 1: Train stability prediction model
# ============================================================
echo ""
echo "[1/3] Training stability prediction model..."
mkdir -p checkpoints

python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.pipeline import train_model_on_dataset

model_path = train_model_on_dataset(
    dataset_name='jarvis',
    max_samples=10000,
    epochs=30,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
)
print(f'Model saved to: {model_path}')
" 2>&1 | tee logs/train.log

echo ""
echo "[1/3] Complete. Checking model..."
ls -lh checkpoints/

# ============================================================
# Step 2: Run ML-filtered discovery pipeline
# ============================================================
echo ""
echo "[2/3] Running ML-filtered discovery pipeline..."

python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.pipeline import run_discovery_pipeline, run_baseline_comparison

# Run ML-filtered pipeline
print('=== Running ML-filtered pipeline ===')
pipeline_results = run_discovery_pipeline(
    n_candidates=1000,
    n_selected=200,
    generation_method='random',
    relax_method='simple',
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Pipeline: mean_selected_energy={pipeline_results.get(\"mean_selected_energy\", \"N/A\")}')

# Run baseline comparison
print('=== Running baseline comparison ===')
comparison_results = run_baseline_comparison(
    n_candidates=1000,
    n_selected=200,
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
