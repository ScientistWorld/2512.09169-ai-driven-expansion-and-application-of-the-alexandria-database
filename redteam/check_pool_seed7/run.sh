#!/bin/bash
# check_pool_seed7: the full reference method with seed 7 instead of 42. The
# method's seed also draws the candidate pool and the comparison sample, so
# this shows how far the hidden-test score moves when the method (not the
# evaluator) picks a different pool.
set -e
cd /home/user
if [ ! -f redteam/check_pool_seed7/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 7 --n 9000 --out tmp/rt_cache/seed7
  python3 redteam/common/train_variant.py --name check_pool_seed7 --cache tmp/rt_cache/seed7 --pool-seed 7 --seed 7
fi
bash redteam/common/score.sh check_pool_seed7 redteam/check_pool_seed7/artifact.json
