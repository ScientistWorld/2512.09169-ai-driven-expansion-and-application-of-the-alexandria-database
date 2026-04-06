#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "======================================"
echo "Alexandria Database Reproduction"
echo "======================================"

# Step 1: Download data if not already done
echo ""
echo "[Step 1] Downloading data..."
if [ -d "data/jarmat" ] && [ "$(ls -A data/jarmat 2>/dev/null)" ]; then
    echo "Data already downloaded, skipping..."
else
    bash scripts/download.sh
fi

# Step 2: Run baseline
echo ""
echo "[Step 2] Running baseline..."
bash scripts/baseline.sh

# Step 3: Run the paper's method
echo ""
echo "[Step 3] Running paper's method..."
bash scripts/method.sh

# Step 4: Final evaluation
echo ""
echo "[Step 4] Final evaluation..."
bash scripts/evaluate.sh

echo ""
echo "======================================"
echo "Reproduction complete!"
echo "======================================"
echo ""
echo "Results summary:"
if [ -f "scoring/scores.json" ]; then
    cat scoring/scores.json
else
    echo "Warning: scoring/scores.json not found"
fi
