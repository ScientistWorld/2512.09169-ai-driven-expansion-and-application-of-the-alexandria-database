# Design Notes

Checked the train/test split scripts, slice evaluators, and `scoring/reference.json`.
Both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` point at the
correct slice directories, write `scoring/scores_train.json` and
`scoring/scores_test.json`, and pass `bash -n`. No `scores_train.json` or
`scores_test.json` stubs were present.

Changed `eval/train/evaluate.py` and `eval/test/evaluate.py` to score more than
selected-set enrichment. Each slice now also scores candidate-prediction quality
on its own hash bucket using `candidate_mae_meV_atom`, `candidate_rank_corr`, and
`candidate_top_decile_overlap_pct`. This makes the split harder to game by
hand-tuning a visible selected list while failing to learn a useful hull-distance
ranking. The evaluators also validate that selected and random record labels
agree with the full candidate arrays in the artifact.

Changed `scoring/reference.json` to add the new workflow metrics and to add
explicit `description` fields to every metric entry. No paper-agreement metrics
were added.

Runtime concerns for the runner iteration:
- The split still trusts method-produced artifacts for candidate true labels.
  The new consistency checks catch internal contradictions but cannot prove the
  artifact was generated honestly from the downloaded Alexandria shard.
- The visible train split exposes the hash seed and bucket in `eval/train/`.
  This is expected for the visible slice, but the hidden test evaluator must
  remain unavailable to future agents during development for the gap to work.
- `scripts/evaluate.sh` still has a hardcoded default method name
  (`m3gnet_alignn_filter`). That script is outside this design pass's allowed
  edit scope, but it should not be used as the train/test harness default.
- I did not run the Python evaluators or any experiment, per the design-stage
  restriction. Runner iteration should execute both slices and confirm the new
  metrics are present in both output files.
