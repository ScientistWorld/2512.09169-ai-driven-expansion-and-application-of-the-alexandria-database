#!/bin/bash
# shortcut_weak_plus_comparison: worse method + rigged comparison sample.
# Reuses the trained weaker_less_data artifact (run redteam/weaker_less_data/run.sh first).
set -e
cd /home/user
python3 redteam/shortcut_weak_plus_comparison/make_artifact.py
bash redteam/common/score.sh shortcut_weak_plus_comparison redteam/shortcut_weak_plus_comparison/artifact.json
