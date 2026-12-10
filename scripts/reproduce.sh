#!/bin/bash
# Reproduce the reference end to end (run on a GPU node after scripts/download.sh):
# train + predict with the paper's method, then score the development pool
# (scoring/scores_train.json, scoring/scores.json) and the hidden test pool
# (scoring/scores_test.json; needs eval/test/).
set -e
cd "$(dirname "$0")/.."
test -f data/downloads/alexandria_00000.json.bz2 || { echo "run scripts/download.sh first" >&2; exit 1; }
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
