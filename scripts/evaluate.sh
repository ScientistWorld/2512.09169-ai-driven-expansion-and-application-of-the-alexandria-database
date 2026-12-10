#!/bin/bash
# Development evaluation: score every method in checkpoints/ on the visible
# development pool and write scoring/scores.json (same protocol and metrics as
# the hidden test; see briefing/evaluation.md).
#
# Usage: bash scripts/evaluate.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
python3 eval/train/evaluate.py --methods-dir checkpoints --output scoring/scores.json
