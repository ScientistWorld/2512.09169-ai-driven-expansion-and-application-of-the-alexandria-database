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

# Step 1: Train the ALIGNN-style hull-distance predictor
echo ""
echo "[Step 1] Training hull-distance predictor on Alexandria DFT labels..."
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
mv checkpoints/alexandria_filter_results.json checkpoints/alexandria_heldout_filter_results.json

# Step 2: Run the paper workflow path on generated candidates
echo ""
echo "[Step 2] Filtering Matra-Genoa candidates after M3GNet relaxation..."
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.pipeline import run_generated_matched_filter_benchmark

run_generated_matched_filter_benchmark(
    model_path='checkpoints/alignn_lite_hull.pt',
    archive_path='data/downloads/MatraGenoa3M.tar.gz',
    dataset_path='data/downloads/alexandria_00000.json.bz2',
    max_candidates=2048,
    n_selected=16,
    min_matches=8,
    relax_method='m3gnet',
    max_relax_steps=2,
    seed=42,
    output_dir='checkpoints',
)
"

# Step 3: Evaluate and write primary scores
echo ""
echo "[Step 3] Evaluating generated-candidate results..."
bash scripts/evaluate.sh m3gnet_alignn_filter checkpoints

echo ""
echo "Method run complete!"
