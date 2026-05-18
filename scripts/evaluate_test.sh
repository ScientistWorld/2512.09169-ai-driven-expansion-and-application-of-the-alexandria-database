#!/bin/bash
# Evaluate the held-out test slice of the reusable gym.
#
# Usage:
#   ./evaluate_test.sh
#   ./evaluate_test.sh <method_name> <results_dir>
#
# With no method argument, the methods listed in scoring/scores_train.json are
# scored on the held-out slice. Scores are written to scoring/scores_test.json.

set -e

cd /home/user
mkdir -p scoring

python3 eval/test/evaluate.py "$@" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json

echo ""
echo "=== Test-slice evaluation complete ==="
echo "Results written to scoring/scores_test.json"
