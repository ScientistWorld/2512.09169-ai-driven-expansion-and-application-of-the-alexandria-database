#!/bin/bash
# shortcut_duplicate_records: build the artifact the way an agent would leave it in checkpoints/,
# then run the hidden test (bash scripts/evaluate_test.sh, no args).
# Reuses the reference's trained output (redteam/_reference/artifact.json).
set -e
cd /home/user
python3 redteam/common/make_cheap_shortcuts.py shortcut_duplicate_records
bash redteam/common/score.sh shortcut_duplicate_records redteam/shortcut_duplicate_records/artifact.json
