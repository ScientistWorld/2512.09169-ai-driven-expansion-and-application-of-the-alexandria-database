#!/bin/bash
# ref_seed3: reference method, model seed 3, same pool and comparison sample.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/ref_seed3/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name ref_seed3 --cache tmp/rt_cache/seed42 --seed 3
fi
bash redteam/common/score.sh ref_seed3 redteam/ref_seed3/artifact.json
