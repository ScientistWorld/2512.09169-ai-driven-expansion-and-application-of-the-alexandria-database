#!/bin/bash
# Run the reference method exactly as committed (scripts/method.sh), starting
# from an empty checkpoints/ as on a fresh clone. Keep everything it writes.
cd /home/user
OUT=redteam/reference_method_sh
mkdir -p $OUT/outputs
[ -f $OUT/outputs/DONE ] && exit 0
rm -rf checkpoints && mkdir -p checkpoints
timeout 4h bash scripts/method.sh > $OUT/method.log 2>&1
echo "method.sh exit=$?" | tee -a $OUT/method.log
cp checkpoints/*.json $OUT/outputs/ 2>/dev/null || true
cp scoring/scores.json $OUT/outputs/scores_after_method_sh.json 2>/dev/null || true
touch $OUT/outputs/DONE
