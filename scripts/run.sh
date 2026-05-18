#!/bin/bash
# Compute-node entrypoint for the ResearchGym train/test evaluation split.
#
# The method artifact is already produced under /home/user/checkpoints. This job
# performs post-hoc scoring only; it does not retrain, regenerate predictions, or
# call the legacy single-method evaluator.

set -e

cd /home/user

export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"

mkdir -p logs scoring

echo "======================================"
echo "ResearchGym Train/Test Evaluation"
echo "======================================"
echo "Job started at: $(date)"

echo ""
echo "[1/3] Verifying frozen method artifact..."
test -f checkpoints/alexandria_filter_results.json
python3 - <<'PY'
import json
from pathlib import Path

artifact = Path("checkpoints/alexandria_filter_results.json")
with artifact.open() as f:
    data = json.load(f)

print("artifact:", artifact)
print("dataset_source:", data.get("dataset_source"))
print("selected:", len(data.get("selected", [])))
print("random:", len(data.get("random", [])))
print("candidate_true:", len(data.get("all_candidate_true_ehull_eV_atom", [])))
print("candidate_pred:", len(data.get("all_candidate_predicted_ehull_eV_atom", [])))
PY

echo ""
echo "[2/3] Evaluating visible train slice..."
bash scripts/evaluate_train.sh 2>&1 | tee logs/evaluate_train.log

echo ""
echo "[3/3] Evaluating held-out test slice..."
bash scripts/evaluate_test.sh 2>&1 | tee logs/evaluate_test.log

echo ""
echo "Job completed at: $(date)"
echo "======================================"
