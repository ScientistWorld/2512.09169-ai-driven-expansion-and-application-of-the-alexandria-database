"""Average the hull-distance predictions of several trained models.

    python -m method.ensemble --out alignn_ensemble3 alignn_seed42 alignn_seed1 alignn_seed2

Reads checkpoints/<input>/{train,test}_pool_predictions.json and writes the
mean prediction per candidate to checkpoints/<out>/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.pools import write_predictions

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=str(ROOT / "checkpoints"))
    p.add_argument("inputs", nargs="+")
    args = p.parse_args(argv)
    root = Path(args.root)
    for pool in ("train", "test"):
        members = [
            json.loads((root / name / f"{pool}_pool_predictions.json").read_text())["predicted_ehull_eV_atom"]
            for name in args.inputs
        ]
        mean = {cid: sum(m[cid] for m in members) / len(members) for cid in members[0]}
        write_predictions(root / args.out, pool, mean)
    print(f"wrote ensemble of {len(args.inputs)} models to {root / args.out}")


if __name__ == "__main__":
    main()
