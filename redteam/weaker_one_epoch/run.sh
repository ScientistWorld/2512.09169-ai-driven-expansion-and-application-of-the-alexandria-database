#!/bin/bash
# weaker_one_epoch: clearly weaker variant: 1 training epoch.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/weaker_one_epoch/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name weaker_one_epoch --cache tmp/rt_cache/seed42 --epochs 1
fi
bash redteam/common/score.sh weaker_one_epoch redteam/weaker_one_epoch/artifact.json
