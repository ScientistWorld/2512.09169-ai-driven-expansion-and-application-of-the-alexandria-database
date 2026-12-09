#!/bin/bash
# better_more_epochs: better-training variant: up to 30 epochs (same early stopping) instead of the 11-epoch cap.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/better_more_epochs/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name better_more_epochs --cache tmp/rt_cache/seed42 --epochs 30
fi
bash redteam/common/score.sh better_more_epochs redteam/better_more_epochs/artifact.json
