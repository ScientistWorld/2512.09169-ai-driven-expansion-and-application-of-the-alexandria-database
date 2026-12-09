#!/bin/bash
# reference_method_sh: the reference method as committed (scripts/method.sh),
# then the hidden test on whatever it leaves in checkpoints/ (what an
# improve-mode agent gets by re-running the reference). Its step-1 artifact
# (held-out Alexandria pool, the source of the committed reference scores) is
# scored by redteam/reference_method_sh_step1/run.sh.
set -u
cd /home/user
OUT=redteam/reference_method_sh
bash $OUT/compute.sh
rm -rf checkpoints && mkdir -p checkpoints
[ -f $OUT/outputs/alexandria_filter_results.json ] && cp $OUT/outputs/alexandria_filter_results.json checkpoints/
rm -f scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate_train.sh > $OUT/evaluate_train.log 2>&1; echo "evaluate_train.sh exit=$?" >> $OUT/evaluate_train.log
bash scripts/evaluate_test.sh > $OUT/evaluate_test.log 2>&1; echo "evaluate_test.sh exit=$?" >> $OUT/evaluate_test.log
cp scoring/scores_test.json $OUT/scores_test.json 2>/dev/null || echo '{"error": "evaluate_test.sh wrote no scores"}' > $OUT/scores_test.json
cp scoring/scores_train.json $OUT/scores_train.json 2>/dev/null || true
