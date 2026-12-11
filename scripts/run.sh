#!/bin/bash
# Compute-node entrypoint: reproduce the reference end to end.
#   1. check the downloaded training shard (scripts/download.sh, login node)
#   2. train the ALIGNN hull-distance predictor (paper settings: 200 epochs,
#      best validation epoch) and predict both candidate pools
#   3. score every method on disk on the development pool and the hidden test
# The hardening audit (variants, baselines, shortcuts) is hardening/main_job.sh.
set -e
cd /home/user
export PATH="/opt/uv/bin:/usr/local/bin:$PATH"
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p logs
test -f data/downloads/alexandria_00000.json.bz2
bash scripts/method.sh 2>&1 | tee logs/method.log
bash scripts/evaluate_train.sh 2>&1 | tee logs/evaluate_train.log
bash scripts/evaluate_test.sh 2>&1 | tee logs/evaluate_test.log
