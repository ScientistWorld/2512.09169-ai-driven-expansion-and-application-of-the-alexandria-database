#!/bin/bash
# better_more_data_seed2: better variant (18000 DFT training structures), model seed 2.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/better_more_data_seed2/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name better_more_data_seed2 --cache tmp/rt_cache/seed42 --train-n 18000 --seed 2
fi
bash redteam/common/score.sh better_more_data_seed2 redteam/better_more_data_seed2/artifact.json
