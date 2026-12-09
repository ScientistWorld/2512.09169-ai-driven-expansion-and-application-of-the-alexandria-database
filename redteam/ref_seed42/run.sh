#!/bin/bash
# ref_seed42: reference method (6000 DFT training structures, 11 epochs) with model seed 42 on the reference pool; reproduction check.
# Trains (if not already trained) and writes the artifact, then runs the hidden test.
set -e
cd /home/user
if [ ! -f redteam/ref_seed42/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name ref_seed42 --cache tmp/rt_cache/seed42 --seed 42 --check-pool-against redteam/_reference/artifact.json
fi
bash redteam/common/score.sh ref_seed42 redteam/ref_seed42/artifact.json
