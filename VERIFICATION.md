# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. The implemented environment had completed method, baseline, scoring, train/test split, download, and container artifacts. The reproduced scores support the core claim on the active reduced-scale benchmark: the selected set reaches 89.33% below 100 meV/atom versus 32.67% for the unfiltered comparison sample, with train/test auxiliary scores that remain similar and discriminative.

## Issues Found

- Critical: strict method-agnostic documentation leaked solution-specific details in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`. This would have compromised from-scratch scientist mode.
- Minor: the previous `action.yaml` still requested a verification job. Final verification is complete, so it needed to be changed to `done`.
- Limitation: the active benchmark is reduced scale and uses a held-out labeled Alexandria shard rather than full DFT validation of newly generated candidates.

## Fixes Applied

- Rewrote `briefing/problem.md` and `briefing/evaluation.md` to describe only the task, output contract, and metrics.
- Rewrote `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to remove method names, architecture details, and implementation-specific wording.
- Verified `scripts/download.sh` URLs. Hugging Face and Alexandria URLs resolve to 2xx responses; the Figshare URL blocks `HEAD` after redirect but succeeds with a ranged `GET` (`206`), matching the script's `wget` usage.
- Removed an unnecessary NumPy dependency from the primary evaluator so `scripts/evaluate.sh` works in a bare Python environment when the method artifact already exists.
- Ran `scripts/evaluate.sh`, `python validate.py --compare`, shell syntax checks, method-leakage greps, and `shared/` path checks.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the reproduced method and compare against the existing scores. From-scratch agents can use the problem, data, and evaluation files without being told the reproduced solution design.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale benchmark; generated-candidate validation is not fully scored because those candidates lack held-out DFT hull-distance labels.
