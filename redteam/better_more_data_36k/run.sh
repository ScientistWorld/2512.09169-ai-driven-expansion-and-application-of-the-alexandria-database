#!/bin/bash
# better_more_data_36k: better variant: 6x more DFT training structures (36000, disjoint from the pool).
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/better_more_data_36k/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 39000 --out tmp/rt_cache/seed42_39k
  python3 redteam/common/train_variant.py --name better_more_data_36k --cache tmp/rt_cache/seed42_39k --train-n 36000
fi
bash redteam/common/score.sh better_more_data_36k redteam/better_more_data_36k/artifact.json
