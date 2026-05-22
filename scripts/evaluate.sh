#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"workflow_success_rate": {"ml_filtered": {"ehull_lt_100_pct": 98.2, ...}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh                             # evaluate default artifact and infer method name
#   ./evaluate.sh <method_name> <results_dir>  # evaluate specific results
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

# Default arguments
METHOD_NAME="${1:-}"
RESULTS_DIR="${2:-checkpoints}"

echo "Evaluating method: ${METHOD_NAME:-<infer from artifact>}"
echo "Results directory: $RESULTS_DIR"

# Run the evaluation
python3 -c "
import sys
sys.path.insert(0, '/home/user')

from eval.evaluate import (
    evaluate_pipeline_results,
    evaluate_baseline_comparison,
    evaluate_alexandria_filter_results,
    compute_all_metrics,
    format_scores_for_scoring,
)

# Compute metrics from available results
metrics = {}

# Try pipeline results
filter_file = f'$RESULTS_DIR/alexandria_filter_results.json'
import json
import os
if os.path.exists(filter_file):
    m = evaluate_alexandria_filter_results(filter_file)
    supported_sources = {
        'official_alexandria_json_shard',
        'matched_matra_genoa_alexandria_shard',
    }
    if m.get('dataset_source') not in supported_sources:
        raise SystemExit(
            f'Artifact {filter_file} is stale or unsupported: '
            f'dataset_source={m.get(\"dataset_source\")!r}. '
            'Regenerate a compliant artifact before evaluation.'
        )
    metrics.update(m)
    print(f'Filter metrics: {m}')
else:
    raise SystemExit(f'Missing required artifact: {filter_file}. Run scripts/method.sh first.')

# Legacy pipeline/baseline artifacts are intentionally ignored here. They do
# not contain held-out DFT hull labels and can corrupt the score contract.

# Try sklearn model evaluation
sklearn_file = f'$RESULTS_DIR/sklearn_model_eval.json'
if os.path.exists(sklearn_file):
    import json
    with open(sklearn_file) as f:
        m = json.load(f)
    metrics.update(m)
    print(f'Sklearn metrics: {m}')

print(f'Total metrics: {list(metrics.keys())}')

# Format for scoring
method_name = '$METHOD_NAME' or metrics.get('method_name')
if not method_name and os.path.exists('scoring/scores.json'):
    try:
        with open('scoring/scores.json') as f:
            existing = json.load(f)
        names = []
        for exp in existing.get('experiments', {}).values():
            for name in exp.get('results', {}):
                if name != 'random_substitution' and not name.startswith('_'):
                    names.append(name)
        if len(set(names)) == 1:
            method_name = names[0]
    except Exception:
        method_name = None
method_name = method_name or os.path.basename(os.path.abspath('$RESULTS_DIR')) or 'method_under_test'
scores = format_scores_for_scoring(metrics, method_name=method_name)
print(f'Scores: {scores}')

# Save
import json
with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores saved to scoring/scores.json')
"

echo ""
echo "=== Evaluation complete ==="
echo "Results written to scoring/scores.json"
