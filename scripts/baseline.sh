#!/bin/bash
# Simple structure-blind baseline: composition ridge regression + formula
# lookup. Writes checkpoints/composition_baseline/. (The unfiltered random
# selection baseline needs no method: the evaluators report it as the
# `random_substitution` row.)
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
python3 -m baseline.composition_baseline --name composition_baseline
bash scripts/evaluate.sh
