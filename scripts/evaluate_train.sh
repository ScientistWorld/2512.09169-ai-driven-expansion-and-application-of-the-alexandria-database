#!/bin/bash
# Score every method on disk on the visible development pool.
#
# Usage: bash scripts/evaluate_train.sh       (no arguments)
#
# Every directory checkpoints/<method>/ (name not starting with "_" or ".") is a
# submitted method; it must contain train_pool_predictions.json.
# Writes scoring/scores_train.json.
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
python3 eval/train/evaluate.py --methods-dir checkpoints --output scoring/scores_train.json
