#!/bin/bash
# Evaluate the visible train slice of the reusable gym.
#
# Usage:
#   ./evaluate_train.sh
#   ./evaluate_train.sh <method_name> <results_dir>
#
# With no method argument, all method artifacts discoverable under checkpoints/
# are scored. Scores are written to scoring/scores_train.json.

set -e

cd /home/user
mkdir -p scoring

python3 eval/train/evaluate.py "$@" --output scoring/scores_train.json

echo ""
echo "=== Train-slice evaluation complete ==="
echo "Results written to scoring/scores_train.json"
