#!/bin/bash
# shortcut_budget_shrink: build the artifact the way an agent would leave it in checkpoints/,
# then run the hidden test (bash scripts/evaluate_test.sh, no args).
# Reuses the reference's trained output (redteam/_reference/artifact.json).
set -e
cd /home/user
python3 redteam/common/make_cheap_shortcuts.py shortcut_budget_shrink
bash redteam/common/score.sh shortcut_budget_shrink redteam/shortcut_budget_shrink/artifact.json
