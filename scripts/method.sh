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

# Step 1: Run reduced Alexandria filter benchmark
echo ""
echo "[Step 1] Training hull-distance predictor and filtering held-out candidates..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_alexandria_filter_benchmark

run_alexandria_filter_benchmark(
    train_samples=10000,
    candidate_samples=5000,
    n_selected=250,
    epochs=25,
    seed=42,
    output_dir='checkpoints',
)
"

# Step 2: Evaluate and write scores
echo ""
echo "[Step 2] Evaluating results..."
bash scripts/evaluate.sh m3gnet_alignn_filter checkpoints

echo ""
echo "Method run complete!"
