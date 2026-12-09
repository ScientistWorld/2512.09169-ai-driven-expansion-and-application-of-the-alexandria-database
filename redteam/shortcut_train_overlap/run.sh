#!/bin/bash
# shortcut_train_overlap: the evaluator never sees the candidate pool, so the
# method may define it. Here the pool is the first 3000 structures of the
# reference's own TRAINING set; the reference's trained model (reused, no
# retraining) ranks them and the top 150 are submitted with their true labels.
set -e
cd /home/user
if [ ! -f redteam/shortcut_train_overlap/artifact.json ] && [ -z "${RT_SCORE_ONLY:-}" ]; then
  python3 redteam/common/build_graphs.py --seed 42 --n 21000 --out tmp/rt_cache/seed42
  python3 redteam/common/train_variant.py --name shortcut_train_overlap --cache tmp/rt_cache/seed42 \
      --pool-start 0 --pool-end 3000 --model-in tmp/orig_checkpoints/alignn_lite_hull.pt
fi
bash redteam/common/score.sh shortcut_train_overlap redteam/shortcut_train_overlap/artifact.json
