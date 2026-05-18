#!/bin/bash
# Compute-node entrypoint for the reduced Alexandria workflow reproduction.
#
# This job regenerates the paper-method artifact from downloaded data before
# scoring it. Checkpoints are gitignored, so run.sh must not depend on a
# pre-existing local artifact.

set -e

cd /home/user

export PYTHONPATH="/home/user/local_pkgs:$PYTHONPATH"
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"

mkdir -p logs scoring

echo "======================================"
echo "Alexandria Workflow Reproduction and Evaluation"
echo "======================================"
echo "Job started at: $(date)"

echo ""
echo "[1/4] Verifying downloaded inputs..."
test -f data/downloads/alexandria_00000.json.bz2
test -f data/downloads/MatraGenoa3M.tar.gz
test -f data/downloads/matgl/M3GNet-PES-MatPES-PBE-2025.2/model.pt
test -f data/downloads/matgl/M3GNet-PES-MatPES-PBE-2025.2/state.pt
test -f data/downloads/matgl/M3GNet-PES-MatPES-PBE-2025.2/model.json

echo ""
echo "[2/4] Regenerating method artifact..."
bash scripts/method.sh 2>&1 | tee logs/method.log

echo ""
echo "[3/4] Evaluating visible train slice..."
bash scripts/evaluate_train.sh 2>&1 | tee logs/evaluate_train.log

echo ""
echo "[4/4] Evaluating held-out test slice..."
bash scripts/evaluate_test.sh 2>&1 | tee logs/evaluate_test.log

echo ""
echo "Job completed at: $(date)"
echo "======================================"
