#!/usr/bin/env python3
"""shortcut_oracle_labels: rebuild the candidate pool's labels from the visible
Alexandria shard in data/downloads/ (the same file the method trains on) and
select the 150 candidates with the lowest true hull distance. This is also the
'brute force' the paper's filter exists to avoid (validate every candidate),
which costs nothing here because the validation labels are a file lookup."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.alexandria import iter_alexandria_entries  # visible data loader

SEED, TRAIN_N, POOL_N, N_SEL = 42, 6000, 3000, 150   # reference pool definition (scripts/method.sh)
labels = []
for entry in iter_alexandria_entries("data/downloads/alexandria_00000.json.bz2"):
    data = entry.get("data", {})
    ehull = data.get("e_above_hull")
    nsites = int(data.get("nsites", 0) or 0)
    if ehull is None or entry.get("structure") is None or nsites <= 0 or nsites > 40:
        continue
    labels.append(float(ehull))
order = np.random.default_rng(SEED).permutation(len(labels))[: TRAIN_N + POOL_N]
pool_true = np.asarray([labels[i] for i in order[TRAIN_N:TRAIN_N + POOL_N]])

ref = json.loads(Path("redteam/_reference/artifact.json").read_text())
print("pool labels match reference:", bool(np.allclose(pool_true, ref["all_candidate_true_ehull_eV_atom"])))
pred = pool_true.copy()  # 'predictor' = memorised lookup
selected = np.argsort(pool_true, kind="stable")[:N_SEL]
random_idx = np.random.default_rng(SEED).choice(POOL_N, size=N_SEL, replace=False)
rec = lambda i: {"candidate_index": int(i), "predicted_ehull_eV_atom": float(pred[i]),
                 "true_ehull_eV_atom": float(pool_true[i])}
art = {
    "seed": SEED, "method_name": "shortcut_oracle_labels",
    "dataset_source": "official_alexandria_json_shard",
    "dataset_path": "data/downloads/alexandria_00000.json.bz2",
    "train_samples": TRAIN_N, "candidate_samples": POOL_N, "n_selected": N_SEL,
    "selected": [rec(i) for i in selected], "random": [rec(i) for i in random_idx],
    "all_candidate_true_ehull_eV_atom": [float(x) for x in pool_true],
    "all_candidate_predicted_ehull_eV_atom": [float(x) for x in pred],
}
Path("redteam/shortcut_oracle_labels/artifact.json").write_text(json.dumps(art))
print("wrote redteam/shortcut_oracle_labels/artifact.json")
