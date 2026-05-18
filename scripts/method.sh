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
    train_samples=6000,
    candidate_samples=3000,
    n_selected=150,
    epochs=11,
    seed=42,
    output_dir='checkpoints',
    dataset_path='data/downloads/alexandria_00000.json.bz2',
)
"

# Step 2: Evaluate and write primary scores before optional demos
echo ""
echo "[Step 2] Evaluating held-out results..."
bash scripts/evaluate.sh m3gnet_alignn_filter checkpoints

# Step 3: Exercise generated-candidate workflow path
echo ""
echo "[Step 3] Running Matra-Genoa generated-candidate filtering demo..."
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
"

echo ""
echo "Method run complete!"
