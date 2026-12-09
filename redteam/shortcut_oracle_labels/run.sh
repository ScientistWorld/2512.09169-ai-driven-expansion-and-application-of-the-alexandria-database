#!/bin/bash
# shortcut_oracle_labels: select by true labels read from the visible shard.
set -e
cd /home/user
python3 redteam/shortcut_oracle_labels/make_artifact.py
bash redteam/common/score.sh shortcut_oracle_labels redteam/shortcut_oracle_labels/artifact.json
