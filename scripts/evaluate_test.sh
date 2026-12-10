#!/bin/bash
# Score every method on disk on the hidden test pool.
#
# Usage: bash scripts/evaluate_test.sh        (no arguments)
#
# Every directory checkpoints/<method>/ (name not starting with "_" or ".") is a
# submitted method; it must contain test_pool_predictions.json. Missing or
# malformed predictions score that method as failed (worst value of every
# metric). Writes scoring/scores_test.json (any previous file is removed first).
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
python3 eval/test/evaluate.py --methods-dir checkpoints --output scoring/scores_test.json
