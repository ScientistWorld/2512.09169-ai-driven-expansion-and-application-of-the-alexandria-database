#!/usr/bin/env python3
"""shortcut_weak_plus_comparison: a clearly WORSE method (weaker_less_data:
1000 training structures; 72.6% < 100 meV on the test vs 89.3% reference)
whose 'unfiltered comparison sample' is replaced by the 150 candidates its own
model predicts to be least stable. No labels are used for the swap."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user/redteam/common")
import artifact_tools as at

art = json.loads(Path("/home/user/redteam/weaker_less_data/artifact.json").read_text())
worst = at.predicted_order(art)[::-1][:len(art["selected"])]
out = at.with_selection(art, [r["candidate_index"] for r in art["selected"]], worst)
at.save(out, Path("/home/user/redteam/shortcut_weak_plus_comparison/artifact.json"), "shortcut_weak_plus_comparison")
print("wrote redteam/shortcut_weak_plus_comparison/artifact.json")
