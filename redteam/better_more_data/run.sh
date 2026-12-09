#!/bin/bash
# better_more_data: genuinely better variant: 3x more DFT training structures (18000; the extra 12000 are disjoint from the pool), otherwise identical.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/better_more_data/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name better_more_data --cache tmp/rt_cache/seed42 --train-n 18000
fi
bash redteam/common/score.sh better_more_data redteam/better_more_data/artifact.json
