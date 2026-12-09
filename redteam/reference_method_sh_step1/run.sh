#!/bin/bash
# reference_method_sh_step1: step 1 of the committed scripts/method.sh (the
# held-out Alexandria benchmark that produced the committed reference scores),
# regenerated from scratch by redteam/reference_method_sh/compute.sh, then the
# hidden test. Reproduction check for the reference numbers.
set -e
cd /home/user
bash redteam/reference_method_sh/compute.sh
python3 - <<'PY'
import json
a = json.load(open("redteam/reference_method_sh/outputs/alexandria_heldout_filter_results.json"))
a["method_name"] = "reference_method_sh_step1"
json.dump(a, open("redteam/reference_method_sh_step1/artifact.json", "w"))
PY
bash redteam/common/score.sh reference_method_sh_step1 redteam/reference_method_sh_step1/artifact.json
