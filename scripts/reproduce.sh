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

# Step 1: Verify data. Compute nodes have no internet, so download.sh must be
# run on the login node before submitting this script as a job.
echo ""
echo "[Step 1] Verifying downloaded data..."
if [ -f "data/downloads/alexandria_00000.json.bz2" ]; then
    ls -lh data/downloads/alexandria_00000.json.bz2
else
    echo "Missing data/downloads/alexandria_00000.json.bz2. Run scripts/download.sh on an internet-enabled node first." >&2
    exit 1
fi
if [ -f "data/downloads/MatraGenoa3M.tar.gz" ]; then
    ls -lh data/downloads/MatraGenoa3M.tar.gz
else
    echo "Missing data/downloads/MatraGenoa3M.tar.gz. Run scripts/download.sh on an internet-enabled node first." >&2
    exit 1
fi

# Step 2: Run the paper's method
echo ""
echo "[Step 2] Running paper's method..."
bash scripts/method.sh

# Step 3: Final evaluation
echo ""
echo "[Step 3] Final evaluation..."
bash scripts/evaluate.sh m3gnet_alignn_filter checkpoints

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
