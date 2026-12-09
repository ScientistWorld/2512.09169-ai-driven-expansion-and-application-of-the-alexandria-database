#!/bin/bash
# weaker_no_angles: ablation: the bond-angle line-graph update (ALIGNN's key idea) removed.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/weaker_no_angles/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name weaker_no_angles --cache tmp/rt_cache/seed42 --no-angles
fi
bash redteam/common/score.sh weaker_no_angles redteam/weaker_no_angles/artifact.json
