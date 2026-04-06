#!/bin/bash
# Job submission script for the Alexandria materials discovery workflow.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (all data must be pre-downloaded)
#
# Make sure all data, code, and dependencies are already in the
# workspace before submitting.

set -e

cd /home/user

echo "======================================"
echo "Alexandria Discovery — Job Start"
echo "======================================"
echo "Job started at: $(date)"

# Add local packages to Python path
export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"

# ============================================================
# Step 1: Download data (if not already done)
# ============================================================
echo ""
echo "[1/4] Checking data..."
if [ ! -d "data/jarmat" ] || [ -z "$(ls -A data/jarmat 2>/dev/null)" ]; then
    echo "Downloading JARVIS dataset..."
    python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import train_model_on_dataset
# This will download the data as part of training
"
else
    echo "Data already present."
fi

# ============================================================
# Step 2: Train stability prediction model
# ============================================================
echo ""
echo "[2/4] Training stability prediction model..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.pipeline import train_model_on_dataset

model_path = train_model_on_dataset(
    dataset_name='jarvis',
    max_samples=20000,
    epochs=50,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
)
print(f'Model saved to: {model_path}')
"

# ============================================================
# Step 3: Run ML-filtered discovery pipeline
# ============================================================
echo ""
echo "[3/4] Running ML-filtered discovery pipeline..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')

from method.pipeline import run_discovery_pipeline, run_baseline_comparison

# Run ML-filtered pipeline
print('Running ML-filtered pipeline...')
pipeline_results = run_discovery_pipeline(
    n_candidates=2000,
    n_selected=200,
    generation_method='random',
    relax_method='simple',
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Pipeline results: mean_selected_energy={pipeline_results.get(\"mean_selected_energy\", \"N/A\")}')

# Run baseline comparison
print('Running baseline comparison...')
comparison_results = run_baseline_comparison(
    n_candidates=2000,
    n_selected=200,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Comparison results: {comparison_results}')
"

# ============================================================
# Step 4: Evaluate and save scores
# ============================================================
echo ""
echo "[4/4] Evaluating results..."
bash scripts/evaluate.sh ml_filtered checkpoints

echo ""
echo "Job completed at: $(date)"
echo "======================================"
