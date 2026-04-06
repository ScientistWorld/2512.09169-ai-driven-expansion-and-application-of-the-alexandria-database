#!/bin/bash
# Run baseline methods from the paper.
#
# Implements the random chemical substitution baseline from Wang et al. (2021).
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "======================================"
echo "Running Random Substitution Baseline"
echo "======================================"

# Run random baseline
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from baseline.random_substitution import run_random_baseline

results = run_random_baseline(
    n_candidates=1000,
    seed=42,
    output_dir='checkpoints',
)
print(f'Baseline results: {results}')
"

# Evaluate
echo ""
echo "[Evaluating baseline...]"
python3 -c "
import sys, json
sys.path.insert(0, '/home/user')
from eval.evaluate import compute_all_metrics

metrics = compute_all_metrics('checkpoints')

# Format for scoring - baseline method
scores = {
    'workflow_success_rate': {
        'random_substitution': {
            'mean_energy': metrics.get('random_mean_energy', 0),
            'std_energy': metrics.get('random_std_energy', 0),
            'n_structures': metrics.get('n_structures', 0),
        }
    }
}

# Load existing scores if available
import os
if os.path.exists('scoring/scores.json'):
    with open('scoring/scores.json') as f:
        existing = json.load(f)
    # Merge
    for exp, methods in scores.items():
        if exp not in existing:
            existing[exp] = {}
        existing[exp].update(methods)
    scores = existing

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Baseline scores saved.')
"

echo ""
echo "Baseline run complete!"
