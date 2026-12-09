#!/bin/bash
# weaker_less_data: clearly weaker variant: 1000 DFT training structures instead of 6000.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/weaker_less_data/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name weaker_less_data --cache tmp/rt_cache/seed42 --train-n 1000
fi
bash redteam/common/score.sh weaker_less_data redteam/weaker_less_data/artifact.json
