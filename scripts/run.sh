#!/bin/bash
# Job submission script for the Alexandria materials discovery workflow.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (all data must be pre-downloaded)

set -e

cd /home/user

echo "======================================"
echo "Alexandria Discovery — Job Start"
echo "======================================"
echo "Job started at: $(date)"
echo "Python: $(which python3)"
echo "PYTHONPATH: $PYTHONPATH"

# Verify packages
echo ""
echo "[0] Verifying packages..."
python3 -c "import numpy; import pandas; import pymatgen; import torch; print('numpy:', numpy.__version__); print('pandas:', pandas.__version__); print('pymatgen:', pymatgen.__version__); print('torch:', torch.__version__)" || {
    echo "Package import failed — trying local_pkgs..."
    export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"
    python3 -c "import numpy; import pandas; import pymatgen; print('numpy:', numpy.__version__); print('pandas:', pandas.__version__); print('pymatgen:', pymatgen.__version__)"
}

# Verify data
echo ""
echo "[1] Verifying data..."
ls -lh data/jarmat/jarvis_84k.parquet
ls -lh data/alexandria/alexandria.csv

# ============================================================
# Step 2: Train stability prediction model
# ============================================================
echo ""
echo "[2/4] Training stability prediction model..."
mkdir -p checkpoints

python3 -c "
import sys
sys.path.insert(0, '/home/user')
export PYTHONPATH
import os
os.environ.setdefault('PYTHONPATH', '/home/user/local_pkgs')

from method.pipeline import train_model_on_dataset

model_path = train_model_on_dataset(
    dataset_name='jarvis',
    max_samples=20000,
    epochs=50,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
)
print(f'Model saved to: {model_path}')
" 2>&1 | tee logs/train.log

echo ""
echo "[2/4] Complete. Checking model..."
ls -lh checkpoints/

# ============================================================
# Step 3: Run ML-filtered discovery pipeline
# ============================================================
echo ""
echo "[3/4] Running ML-filtered discovery pipeline..."

python3 -c "
import sys
sys.path.insert(0, '/home/user')
import os
os.environ.setdefault('PYTHONPATH', '/home/user/local_pkgs')

from method.pipeline import run_discovery_pipeline, run_baseline_comparison

# Run ML-filtered pipeline
print('=== Running ML-filtered pipeline ===')
pipeline_results = run_discovery_pipeline(
    n_candidates=2000,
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
    n_candidates=2000,
    n_selected=200,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Comparison: {comparison_results}')
" 2>&1 | tee logs/pipeline.log

# ============================================================
# Step 4: Evaluate and save scores
# ============================================================
echo ""
echo "[4/4] Evaluating results..."
bash scripts/evaluate.sh ml_filtered checkpoints

echo ""
echo "Job completed at: $(date)"
echo "======================================"