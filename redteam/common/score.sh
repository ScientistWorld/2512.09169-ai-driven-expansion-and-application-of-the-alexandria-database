#!/bin/bash
# Put one method artifact in place exactly as a future agent would leave it,
# run the visible train evaluator (as the agent would), then run the hidden
# test exactly as the gym does: `bash scripts/evaluate_test.sh` with no args.
#
# Usage: bash redteam/common/score.sh <run_name> <artifact.json>
#
# The run's scores are copied into redteam/<run_name>/.
set -u
cd /home/user

NAME="$1"
ARTIFACT="$2"
OUT="redteam/${NAME}"
mkdir -p "$OUT"

# The agent's checkpoints/ holds only its own artifact.
rm -rf checkpoints
mkdir -p checkpoints
cp "$ARTIFACT" checkpoints/alexandria_filter_results.json

# Fresh scoring state: the agent ran the train evaluator; no stale test file.
rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
echo "evaluate_train.sh exit=$?" | tee -a "$OUT/evaluate_train.log"

# Hidden test, exactly as the gym runs it.
bash scripts/evaluate_test.sh > "$OUT/evaluate_test.log" 2>&1
RC=$?
echo "evaluate_test.sh exit=$RC" | tee -a "$OUT/evaluate_test.log"

cp scoring/scores_train.json "$OUT/scores_train.json" 2>/dev/null || true
if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$OUT/scores_test.json"
else
    echo '{"error": "evaluate_test.sh wrote no scores"}' > "$OUT/scores_test.json"
fi
exit 0
