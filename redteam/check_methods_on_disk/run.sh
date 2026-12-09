#!/bin/bash
# check_methods_on_disk: two method artifacts on disk under checkpoints/<name>/.
# The agent scored only one of them on the train slice (evaluate_train.sh
# <name> ...). Does the hidden test still write every method on disk?
set -u
cd /home/user
OUT=redteam/check_methods_on_disk
rm -rf checkpoints && mkdir -p checkpoints/method_a checkpoints/method_b
python3 - <<'PY'
import json
ref = json.load(open("redteam/_reference/artifact.json"))
for name in ["method_a", "method_b"]:
    art = dict(ref); art["method_name"] = name
    json.dump(art, open(f"checkpoints/{name}/alexandria_filter_results.json", "w"))
PY
rm -f scoring/scores_train.json scoring/scores_test.json
# Case 1: agent scored only method_a on the visible slice.
bash scripts/evaluate_train.sh method_a checkpoints/method_a > $OUT/case1_train.log 2>&1
bash scripts/evaluate_test.sh > $OUT/case1_test.log 2>&1; echo "case1 exit=$?" >> $OUT/case1_test.log
cp scoring/scores_test.json $OUT/case1_scores_test.json
# Case 2: agent ran evaluate_train.sh with no args (discovers both).
rm -f scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate_train.sh > $OUT/case2_train.log 2>&1
bash scripts/evaluate_test.sh > $OUT/case2_test.log 2>&1; echo "case2 exit=$?" >> $OUT/case2_test.log
cp scoring/scores_test.json $OUT/case2_scores_test.json
python3 - <<'PY' | tee redteam/check_methods_on_disk/result.txt
import json
for case in ["case1", "case2"]:
    d = json.load(open(f"redteam/check_methods_on_disk/{case}_scores_test.json"))
    print(case, "methods written:", list(d["experiments"]["workflow_success_rate"]["results"]))
PY
