# Verification Report

## Initial Assessment

The workspace was functional but internally inconsistent: the latest prompt claimed `core_claim_plus`, while `MILESTONES.md` and `action.yaml` had been downgraded to `method_runs` pending a stricter generated-candidate job. The existing active scores did support the central screening claim on the reduced held-out benchmark: 89.33% of selected candidates were below 100 meV/atom versus 32.67% for the unfiltered comparison sample.

## Issues Found

- Critical: `eval/`, `eval/train/`, and `eval/test/` required method-specific workflow component names inside artifacts. That would have forced future methods to imitate the reproduced implementation rather than simply satisfy the benchmark output contract.
- Critical: method-agnostic scoring documents leaked solution-specific dataset/pipeline wording, which would compromise from-scratch scientist mode.
- Minor: `scoring/reference.json` gave positive score weight to `total_validated` and training sample count, which could reward resource scaling or budget changes instead of better science.
- Minor: the disorder-rate reference experiment used raw disorder rate as a lower-is-better scored metric, which would reward unrealistic zero-disorder outputs rather than closeness to the experimental reference.
- Limitation: the active scored benchmark is reduced scale and uses a held-out DFT-labeled candidate pool. The full generated-candidate DFT-validation campaign is represented by code and downloads but is not the active scored artifact.

## Fixes Applied

- Removed method-specific component and relaxation checks from the evaluators; evaluation now checks only supported data sources and artifact/label consistency.
- Made `scripts/evaluate.sh` infer the method name from the artifact or existing score file when no explicit method name is provided.
- Cleaned `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `briefing/evaluation.md` to preserve method-agnostic problem/evaluation separation.
- Set fixed-budget/context metrics to zero coefficient and changed the disorder-rate experiment to score absolute gap from the experimental reference rate.
- Removed non-paper mean-energy values from `scoring/reference.json` paper result rows while keeping those metrics available for reproduced gym artifacts.
- Verified downloads: Hugging Face and Alexandria URLs return 2xx; the Figshare URL returns 403 for `HEAD` after redirect but succeeds with a ranged `GET` (`206`), matching the script’s `wget` fetch behavior.
- Reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python3 validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the reproduced method and compare against existing scores. From-scratch agents can use the problem, data, and evaluation contract without being told the reproduced solution design.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale held-out benchmark; full generated-candidate DFT validation is not the active scored result.
