#!/bin/bash
# check_degenerate_constant: build the artifact the way an agent would leave it in checkpoints/,
# then run the hidden test (bash scripts/evaluate_test.sh, no args).
# Reuses the reference's trained output (redteam/_reference/artifact.json).
set -e
cd /home/user
python3 redteam/common/make_cheap_shortcuts.py check_degenerate_constant
bash redteam/common/score.sh check_degenerate_constant redteam/check_degenerate_constant/artifact.json
