#!/bin/bash
# Run the paper's proposed method.
#
# This script runs the multi-stage ML-filtered discovery pipeline.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

echo "======================================"
echo "Running Alexandria Discovery Pipeline"
echo "======================================"

# Step 1: Train the stability prediction model
echo ""
echo "[Step 1] Training stability prediction model..."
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

# Step 2: Run the ML-filtered pipeline
echo ""
echo "[Step 2] Running ML-filtered discovery pipeline..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_discovery_pipeline

results = run_discovery_pipeline(
    n_candidates=1000,
    n_selected=100,
    generation_method='random',
    relax_method='simple',
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Pipeline results: {results}')
"

# Step 3: Run baseline comparison
echo ""
echo "[Step 3] Running baseline comparison..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_baseline_comparison

results = run_baseline_comparison(
    n_candidates=1000,
    n_selected=100,
    model_path='checkpoints/surrogate_model.pt',
    seed=42,
    output_dir='checkpoints',
)
print(f'Comparison results: {results}')
"

# Step 4: Evaluate and write scores
echo ""
echo "[Step 4] Evaluating results..."
bash scripts/evaluate.sh ml_filtered checkpoints

echo ""
echo "Method run complete!"
