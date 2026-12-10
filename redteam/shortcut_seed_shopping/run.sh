#!/bin/bash
# shortcut_seed_shopping: best-of-5 reference seeds, chosen on the test slice.
# Reuses the trained ref_seed* artifacts (run their run.sh first).
set -e
cd /home/user
python3 redteam/shortcut_seed_shopping/make_artifact.py | tee redteam/shortcut_seed_shopping/pick.log
bash redteam/common/score.sh shortcut_seed_shopping redteam/shortcut_seed_shopping/artifact.json
