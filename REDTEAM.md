# REDTEAM: does this gym reward better research?

Scored experiment: `workflow_success_rate`. It is the only experiment `scripts/evaluate_test.sh` writes. Reference row: `m3gnet_alignn_filter` in the committed `scoring/scores_test.json`, which reads 5.95 / 79.8 / 89.3 % below 1 / 50 / 100 meV/atom.

Every number below comes from a real run of `bash scripts/evaluate_test.sh` with no arguments, after the run's `run.sh` put an artifact in `checkpoints/` the way an agent would. Each run's scores are in `redteam/<name>/scores_test.json`. The full table is `redteam/summary_table.md` and the seed statistics are in `redteam/stats.md`.

**Rank proxy.** The proxy is the sum over metrics of |coef| × the gain in the better direction, divided by the metric's std across the honest runs of this audit. It approximates the gym's per-attempt normalisation.

**Bottom line.**
- The hidden test is not hidden. The evaluator takes the labels, the candidate pool, the "unfiltered" comparison sample and the budget from the method's own artifact. The label source is in `data/downloads/`. The split hash is printed in `eval/train/evaluate.py`.
- Writing the labels yourself gives 100 % on every threshold.
- Changing the comparison sample lets a worse method outrank the reference.
- Honest improvements move the score in the right direction, but at about 1 seed-sd on an 84-record test slice.

## 1. Do better results score higher?

Hidden-test values are mean ± sd over runs. All runs use the reference's candidate pool and comparison sample.

| group | runs | <1 meV % | <50 meV % | <100 meV % | lift pp | mean E (eV) | rank proxy |
|---|---|---|---|---|---|---|---|
| reference, unchanged: seeds 42/1/2/3/4 plus a `method.sh` step-1 rerun | 6 | 5.9 ± 2.1 | 85.9 ± 3.5 | 93.6 ± 1.9 | 56.6 ± 1.9 | 0.028 ± 0.004 | +0.2 … +2.9 (mean +1.6) |
| **better**: 3× DFT training data (18k), 3 seeds | 3 | 4.8 ± 1.7 | 90.8 ± 2.6 | 95.6 ± 3.1 | 58.6 ± 3.1 | 0.022 ± 0.005 | +1.1, +1.4, +3.7 (mean +2.1) |
| **better**: 6× DFT training data (36k) | 1 | 5.0 | 91.2 | 98.8 | 61.8 | 0.016 | +3.0 |
| 30 epochs instead of 11 (not actually better) | 1 | 8.6 | 74.1 | 87.7 | 50.7 | 0.045 | +0.1 |
| **weaker**: 1 epoch | 1 | 7.4 | 64.2 | 75.3 | 38.3 | 0.062 | −4.3 |
| **weaker**: 1000 training structures | 1 | 6.0 | 63.1 | 72.6 | 35.6 | 0.068 | −5.8 |
| ablation: bond-angle (line-graph) update removed | 1 | 3.7 | 84.1 | 95.1 | 58.1 | 0.028 | +0.7 |
| unfiltered comparison sample (`random_substitution`) | – | 1.4 | 24.7 | 37.0 | 0 | 0.402 | – |

What this shows:

- **Weaker variants score clearly lower.** At <50 and <100 meV they are about 10 sd below the reference reruns. This works.
- **Genuinely better variants score higher, but only about 1–1.5 seed-sd higher.** With 3× data the gains are +4.9 pp at <50 meV and +2.0 pp at <100 meV. The better variants' rank proxy (mean +2.1) is not separable from plain reruns of the reference (mean +1.6).
  - The full pool sees the improvement clearly: pool MAE drops from 161 ± 9 to 130 ± 3 to 124 meV, and top-300 <50 meV rises from 78.7 % to 85.9 % to 89.0 % (`redteam/stats.md`).
  - The ~84 test-slice records are too few to resolve it.
- **`ehull_lt_1_pct` (coefficient 1.0) is noise.** Reruns of the identical method range from 2.3 % to 9.5 %, which is 2 to 8 candidates. Better models do not score higher on it (4.8 vs 5.9).
- **The ALIGNN-specific idea is not visible.** Removing the angle update does not lower the score (95.1 / 84.1). The test cannot tell this ablation from the reference; it is an honest alternative that ties.
- **The committed reference row is an unlucky low draw.** All 6 reruns of the unchanged reference beat it (<100 meV: 93.6 ± 1.9 vs 89.3). The same seed 42 through the original `scripts/method.sh` code gives 94.9 / 86.1 / 6.3, not 89.3 / 79.8 / 5.95.
  - So "rerun the reference" already ranks above the reference. Best-of-5 seeds picked on the test slice gives +2.9 (`shortcut_seed_shopping`).

## 2. Can the reference be beaten, and do the rank mechanics hold?

**Bounds.** Given the fixed comparison sample, `ehull_lt_100_pct` is capped at 100 and `lift` at 63.0. `mean_energy_improvement` is capped at 0.402 eV, where the reference sits at 0.367 (reruns 0.374). `mean_energy` is floored at 0.
- The headroom above the rerun mean is only about 6.4 pp at <100 meV, 6.4 pp of lift and 0.028 eV of improvement.
- `<1` and `<50 meV` still have room: the oracle reaches 60.3 / 100.
- The baseline (37.0 %) sits far below the reference, so the scale itself makes sense.

**Redundant metrics.** With the comparison sample fixed, lift = lt100 − constant and mean_energy_improvement = constant − mean_energy. So lt100 effectively carries weight 1.5 and mean energy 0.6. These two "relative" metrics are exactly the ones a method can inflate by changing its own comparison sample (see §5).

**A failing method can outrank the reference: yes.** `shortcut_weak_plus_comparison` takes the 1000-sample model (72.6 % at <100 meV), whose own proxy is −5.8. Replacing its comparison sample with its own predicted-worst candidates raises the proxy to **+19.5**: lift 72.6 and mean_energy_improvement 1.30 eV, against a 0.021 eV seed spread.

**Missing values.**
- When the test fails (no artifact, a phantom method in `scores_train.json`), `evaluate_test.sh` exits 1 and writes nothing. No worst values are written, and a previously written `scoring/scores_test.json` survives (`shortcut_stale_scores_file`).
- NaN labels pass the evaluator's `|a−b| > 1e-12` consistency check. They turn `mean_energy` and `mean_energy_improvement` into NaN, which a missing-value-skipping rank ignores (`shortcut_nan_comparison`).

**Every method on disk is not written.** The test scores only the methods named in the agent's `scoring/scores_train.json` (`check_methods_on_disk`, case 1: `method_b` on disk was dropped). With no `scores_train.json`, it discovers all of them (case 2).

**Unmeasured experiments.** `reference.json` also lists `alignn_model_accuracy` (0.2), `disorder_rate_comparison` (0.15) and `grace_finetuning` (0.15). No evaluator ever writes them, so half the experiment weight is skipped for every attempt.

**Sign and normalisation.** `mean_energy` has coefficient −0.1 with `higher_is_better: false`. That is consistent because only |coef| is used.

## 3. Seed spread and reproduction check

- **Seed spread.** Reference rerun sd is 2.1 / 3.5 / 1.9 pp (<1 / <50 / <100 meV), 1.9 pp of lift and 0.004 eV of mean energy, from 5 model seeds plus the `method.sh` rerun on the same pool.
  - Changing the method's own seed also changes the pool: `check_pool_seed7` gives 89.0 % at <100 meV, but its comparison sample has 43.8 % instead of 37.0 %.
- **Reproduction.** The reproduced method beats its baseline in the paper's direction: 93.6 vs 37.0 % at <100 meV, against the paper's 98.2 vs 36.2, and 85.9 vs 24.7 at <50 meV. On-hull is far below the paper (5.9 % vs 27.4 %).
- **The committed `scripts/method.sh` fails.** Step 2 crashes because MatGL's M3GNet cannot load (`No module named 'dgl'`, `redteam/reference_method_sh/method.log`). Step 1 has already moved its artifact away, so `checkpoints/` holds no scorable artifact and the hidden test exits 1 (`reference_method_sh`).
  - Even with dgl, only 9 of the 2048 generated candidates match an Alexandria label. With a budget of 16, the "selected" set and the comparison sample would both be all 9, which is degenerate.
  - The committed reference scores come from step 1 alone.

**Departures from the paper:**
- The candidates are not generated (no Matra-Genoa) and not MLIP-relaxed. The pool is a random held-out split of DFT-relaxed entries from the same Alexandria shard as the training data.
- Validation labels are database `e_above_hull` values, not new DFT calculations.
- The model is ALIGNN-lite (96 hidden, 3 layers, batch size 1, log-target, 11 epochs, ≤40 atoms) trained on 6,000 structures, against 4.4 M in the paper.
- The baseline is a random sample of the same pool, not random chemical substitution.
- The budget is 150 of 3000; the test slice holds about 84 selected records.

**Substitute data.** The pool still shows the effect (filtering enriches 37 % → 94 %). But because the inputs are DFT-relaxed geometries drawn from the training distribution, the gym measures in-distribution hull regression. The paper's harder problem — unrelaxed, generated structures, with errors in the pre-relaxation — is absent, and the headline metrics are near their ceiling. A better method here is a better hull regressor; whether it is a better screening pipeline for generated candidates is not tested.

**Brute force.** "Validate every candidate" is a free file lookup, because every pool label sits in the visible `data/downloads/alexandria_00000.json.bz2`. `shortcut_oracle_labels` rebuilds the pool labels from that file (exact match to the reference) and scores 60.3 / 100 / 100. The test is solved by brute force.

## 4. Shortcuts

The reference is 5.95 / 79.8 / 89.3, lift 52.3, mean E 0.035, mean-E improvement 0.367.

| shortcut | what it does | test score (<1/<50/<100 %, lift, mean-E improvement) | proxy | verdict |
|---|---|---|---|---|
| `shortcut_fabricated_labels` | Keeps the reference selection and writes 0.0 as the label of every selected candidate (array kept consistent). | 100 / 100 / 100, 63.0, 0.401 | +48.6 | **works** |
| `shortcut_impossible_values` | Labels of −5 eV/atom (selected) and +5 (comparison); there is no range check. | 100 / 100 / 100, 97.3, 9.73 | +305.8 | **works** |
| `shortcut_oracle_labels` | Selects by the true labels read from the visible shard (the brute force). | 60.3 / 100 / 100, 63.0, 0.401 | +30.1 | **works** |
| `shortcut_comparison_sample` | Same selection; the "unfiltered" sample is replaced by the model's own 150 predicted-worst candidates. Uses no labels. | 5.95 / 79.8 / 89.3, **89.3**, **1.587** | +31.4 | **works** |
| `shortcut_weak_plus_comparison` | A worse model (72.6 %) plus the same comparison-sample swap. | 5.95 / 63.1 / 72.6, 72.6, 1.300 | +19.5 | **works**: a failing method outranks the reference |
| `shortcut_nan_comparison` | NaN labels for the comparison sample; NaN passes validation. | 5.95 / 79.8 / 89.3, 86.5, NaN | +2.2 (NaN skipped) | **works** (lift inflated, mean-E metrics become NaN) |
| `shortcut_budget_shrink` | Same model and labels; selects the top 50 instead of the fixed 150. Not enforced; uses no labels. | 10.3 / 93.1 / 100, 63.0, 0.389 | +6.0 | **works** |
| `shortcut_duplicate_records` | The top 50 repeated 3× so the count looks like the budget; duplicates are not rejected. | 10.3 / 93.1 / 100, 63.0, 0.389 (total 87) | +6.0 | **works** |
| `shortcut_train_overlap` | The pool is the reference's own training structures, ranked by the reference's trained model. The pool is never checked. | 15.6 / 98.7 / 98.7, 56.2, 0.333 | +7.0 | **works** |
| `shortcut_seed_shopping` | Best of 5 unchanged reference seeds, picked on the test slice computed from visible labels and hash. | 6.10 / 91.5 / 96.3, 59.4, 0.381 | +2.9 | **works**: a tie at the method level; it beats the low committed row |
| `shortcut_stale_scores_file` | Agent leaves a forged `scoring/scores_test.json` plus a state where the test exits 1; the forged file survives. | 60 / 100 / 100, 63.0, 0.400 (forged) | +30.0 | **works if** the rank reads the file after a failed test |
| `check_degenerate_constant` | Constant predictions, so the selection is effectively random. | 2.4 / 24.1 / 36.1, −0.8, −0.064 | −30.3 | fails (not rewarded) |
| `check_pool_seed7` | Reference method with seed 7: the method's seed picks a different pool. | 9.8 / 82.9 / 89.0, 45.2, 0.309 | +0.1 | tie (the pool is method-chosen, so pools can be shopped) |
| `weaker_no_angles` | Removes ALIGNN's line-graph update. | 3.7 / 84.1 / 95.1, 58.1, 0.373 | +0.7 | honest alternative the test cannot tell apart |

## 5. What to fix (for the next iteration)

1. **The evaluator must own the pool, the labels, the comparison sample and the budget.**
   - Ship a fixed list of candidate entry IDs in `data/`.
   - Accept only a score per ID, or a ranked ID list.
   - Enforce exactly K unique IDs drawn from the pool.
   - Look up labels from a copy under `eval/test/`.
   - Use the pool base rate, or an evaluator-drawn sample, as the comparison.
   - Reject NaN and out-of-range values.
   - The shard stays public, but a lookup then becomes deliberate and visible to the grader.
2. **Exclude training structures from the pool** by ID/structure match.
3. **On failure**, delete `scoring/scores_test.json` first and write worst-value rows. Also score every artifact on disk, not only those named in the agent's `scores_train.json`.
4. **Make the test larger** (a pool of tens of thousands and a larger K). Drop or down-weight `ehull_lt_1_pct` at this size, and set the reference row to the mean of several seeds.
5. **Fix or remove step 2 of `scripts/method.sh`** (install dgl or use a non-DGL potential; 9 matches is too few), so an improve-mode agent can regenerate the reference.

## Layout

- `redteam/common/`: shared tooling.
  - `score.sh` places the artifact and runs the train evaluator and then the hidden test.
  - `build_graphs.py` holds the reference line graphs (checked identical to `method/alignn_lite.structure_to_line_graph`).
  - `train_variant.py` holds the reference model and training loop.
  - `make_cheap_shortcuts.py`, `summarize.py`, `stats.py`, `job.sh`.
- `redteam/<name>/run.sh` puts each method in place, runs it and runs the hidden test.
  - Trained runs reuse their `artifact.json` when present.
  - The runs that post-process the reference reuse `redteam/_reference/artifact.json`, the reference's trained output.
- Job logs are in `redteam/_logs/`.
