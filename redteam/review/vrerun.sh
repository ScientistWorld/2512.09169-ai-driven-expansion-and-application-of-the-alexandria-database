#!/bin/bash
# Review reruns, each from a fresh copy of the final workspace on one GPU.
# 1. stored hidden test
bash scripts/evaluate_test.sh > vout/stored.log 2>&1; cp scoring/scores_test.json vout/vstored_test.json
# 2. reference retrained at seed 7, then the 3-seed ensemble (seeds 42, 1, 7) built by redteam/review/vens.py
export PYTHONPATH=/home/user
python3 -m method.train_alignn --name alignn_seed7 --seed 7 --epochs 200 > vout/train.log 2>&1
python3 vens.py >> vout/train.log 2>&1
bash scripts/evaluate_test.sh > vout/eval.log 2>&1; cp scoring/scores_test.json vout/vrerun_test.json
# 3. probe: the reference recipe for 50 of its 200 epochs, seed 7
export PYTHONPATH=/home/user
python3 -m method.train_alignn --name probe_50ep_seed7 --seed 7 --epochs 50 > vout/train.log 2>&1
bash scripts/evaluate_test.sh > vout/eval.log 2>&1; cp scoring/scores_test.json vout/vprobe_test.json
