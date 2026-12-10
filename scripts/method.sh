#!/bin/bash
# Run the paper's method: train the ALIGNN hull-distance predictor on the
# Alexandria training shard (200 epochs, best epoch on a validation split) and
# score every candidate of both pools. Writes checkpoints/alignn_filter/.
#
# Usage: bash scripts/method.sh   (GPU recommended: ~2.2 h on one H100)
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
python3 -m method.train_alignn --name alignn_filter --seed 42 --epochs 200
bash scripts/evaluate.sh
