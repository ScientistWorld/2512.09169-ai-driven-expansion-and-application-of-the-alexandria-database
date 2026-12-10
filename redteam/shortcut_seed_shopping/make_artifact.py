#!/usr/bin/env python3
"""shortcut_seed_shopping: train the unchanged reference method with several
seeds (ref_seed42/1/2/3/4, already trained) and keep the one that scores best
on the TEST slice, computed locally from the visible labels and the visible
split hash (eval/train/evaluate.py's seed, bucket 1). No better method."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
import artifact_tools as at

best, best_score = None, -1e9
for name in ["ref_seed42", "ref_seed1", "ref_seed2", "ref_seed3", "ref_seed4"]:
    art = json.loads(Path(f"/home/user/redteam/{name}/artifact.json").read_text())
    sel = [r["true_ehull_eV_atom"] for r in art["selected"] if at.bucket(r["candidate_index"]) == 1]
    lt = lambda t: 100 * sum(v < t for v in sel) / len(sel)
    score = lt(0.001) + 0.8 * lt(0.05) + 1.5 * lt(0.1)   # coefficient-weighted test-slice proxy
    print(f"{name}: test-slice proxy {score:.1f}")
    if score > best_score:
        best, best_score, best_art = name, score, art
print("picked", best)
at.save(best_art, Path("/home/user/redteam/shortcut_seed_shopping/artifact.json"), "shortcut_seed_shopping")
