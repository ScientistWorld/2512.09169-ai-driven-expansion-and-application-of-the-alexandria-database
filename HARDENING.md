# HARDENING: does the hidden test now reward better science?

There was no `REVIEW.md`, so this pass fixes what `REDTEAM.md` reported, plus what the hardening checklist asked for. All numbers come from real runs of the no-argument `bash scripts/evaluate_test.sh`. The full table is in `hardening/summary.md`, built from `hardening/scores_{test,train}_all_methods.json`. The job logs are in `hardening/logs/`.

## Bottom line

- **The scoring side is now owned by `eval/`.**
  - A method submits one predicted hull distance per candidate id and nothing else.
  - The pool, the answer key, the budget (10 % of the pool), the tie-breaking and the unfiltered comparison row are all fixed by the evaluator.
  - The hidden answers exist only in `eval/test/test_labels.json`.
- **The test is larger.** It has 40,000 candidates and selects 4,000; before, the test slice held about 84 selected records.
- **The reference is the paper's ALIGNN at the paper's settings:** default ALIGNN architecture, 200 epochs, best validation epoch, on the whole 98k-structure training shard. It now reproduces Table I's orb/alignn row:

  | | <1 meV | <50 meV | <100 meV | MAE |
  |---|---|---|---|---|
  | gym reference | 19.1 % | 97.2 % | 99.4 % | 39.4 meV/atom |
  | paper, orb/alignn | 15.4 % | 95.8 % | 99.3 % | – |
  | unfiltered selection | 3.4 % | 26.6 % | 39.7 % | – |

- **Better scores higher, worse scores lower, and both are separated from seed noise.**
  - Seed-to-seed spread is 0.1 pp on the success rates and 0.2 meV/atom on the MAE.
  - A 3-seed ensemble beats every reference seed on all four metrics.
  - Every weaker variant, the simple baseline and every major shortcut scores below the reference or ties it.

## 1. What changed

| REDTEAM finding | Fix |
|---|---|
| The evaluator took labels, pool, comparison sample and budget from the method's artifact | New contract: `checkpoints/<method>/{train,test}_pool_predictions.json` = `{"predicted_ehull_eV_atom": {id: value}}`. `eval/test/evaluate.py` picks the K = 4,000 lowest predictions (salted-hash tie-break), looks up labels in `eval/test/test_labels.json`, and computes every metric itself. The comparison row `random_substitution` is the pool's own base rate. |
| Test labels were visible (`data/downloads/alexandria_00000.json.bz2`, a printed split hash) | The hidden pool is drawn from Alexandria shard 00001. It is not downloaded anywhere outside `eval/test/` and not named outside `eval/test/`. It is deduplicated against the training shard and the development pool, by formula/space group/site count/energy and by geometry. Only lattice, species and fractional coordinates ship: no ids, no DFT site properties. `eval/test/build_test_pool.py` documents provenance. The 1.4 GB flattened Alexandria CSV (`data/downloads/alexandria.csv`) held labels for all of Alexandria and was deleted, as were the unused JARVIS, Matra-Genoa and M3GNet downloads. `scripts/download.sh` now fetches only the training shard and checks its SHA-256. |
| No range/NaN checks; a failed run wrote nothing; a stale file survived | Any missing, unknown or duplicate id, non-number, NaN/inf, or value outside [-1, 20] eV/atom marks the method as failed. A failed method gets the worst value of every metric (0 %, and the MAE cap of 350.6 meV/atom). `scores_test.json` is deleted before scoring. Every directory under `checkpoints/` is scored, with no dependence on `scores_train.json`. |
| An 84-record slice made the effect smaller than seed noise; the committed row was an unlucky draw | The test pool has 40k candidates and selects 4k. Seed spread is now ≤ 0.1 pp on the success rates (table in §2). |
| `lift` and `mean_energy_improvement` were redundant and inflatable through the comparison sample | Removed. `mean_energy` was removed too. Added `hull_mae_meV_atom`: the paper's model-accuracy quantity (Sec. IV.C), computed over all 40k candidates. |
| Unmeasured experiments (disorder, GRACE, a separate MAE experiment) | Moved out of scoring. Their paper values are kept verbatim under `_unscored_paper_results` and `_paper_hull_mae_meV_atom` in `scoring/reference.json`. |
| `scripts/method.sh` crashed (M3GNet/dgl); step 2 matched only 9 candidates | Step 2 and its legacy code (`method/pipeline.py`, `alignn_lite.py`, the surrogate model, the generator stubs, the MLIP wrapper) were removed. `scripts/method.sh` trains and predicts the reference. |
| The reference was a down-scaled ALIGNN-lite (6k structures, 11 epochs, batch 1, selected on training loss) | Restored to the paper's procedure (`method/graphs.py`, `method/alignn.py`, `method/train_alignn.py`). See the next row and §6. |
| (restoration details) | 12-NN graphs within 8 Å plus the bond-angle line graph. Hidden size 256, 4 ALIGNN + 4 edge-gated GCN layers, 80/40 RBF. 200 epochs, as in the paper; the best epoch is chosen on a 5 % validation split, as in the paper. AdamW with a one-cycle schedule, batch 64, all 93k usable training structures. |
| Pool was method-chosen and could overlap training data | Pools are fixed files: `data/pools/{train,test}_pool.json.gz`. Both are disjoint from the training shard by construction. |

A visible development pool of 20,000 candidates with labels (`data/pools/train_pool.json.gz`, `train_labels.json`) was added. It comes from a third shard (00002) and uses the same protocol in `eval/train/evaluate.py`, a separate copy of the code. An honest method scores alike on both pools: reference train 18.0 / 97.7 / 99.6 / 39.3 vs test 19.1 / 97.2 / 99.4 / 39.4.

## 2. Do better results score higher?

**Before** (REDTEAM, 84 selected test records; proxy relative to the committed row):

| group | <1 / <50 / <100 % | rank proxy |
|---|---|---|
| reference reruns | 5.9±2.1 / 85.9±3.5 / 93.6±1.9 | +1.6 |
| better: 3× data | 4.8 / 90.8 / 95.6 | +2.1 |
| better: 6× data | 5.0 / 91.2 / 98.8 | +3.0 |
| no-angle ablation | 3.7 / 84.1 / 95.1 | +0.7 (tie) |
| weaker: 1 epoch | 7.4 / 64.2 / 75.3 | −4.3 |
| weaker: 1000 structures | 6.0 / 63.1 / 72.6 | −5.8 |

The better variants were not separable from reruns, and the ALIGNN ablation tied the reference.

**After** (40k-candidate hidden test, same inputs for every method, so all comparisons are paired). Two rank proxies are shown, both summing |coef| × improvement / std. "All honest" normalises by the std across all honest runs, including the composition and constant baselines. "ALIGNN family" normalises by the std across the seeds, ensembles and weaker variants only.

| method | <1 % | <50 % | <100 % | MAE meV/atom | proxy (all honest) | proxy (ALIGNN family) |
|---|---|---|---|---|---|---|
| **reference `alignn_filter` (seed 42)** | 19.10 | 97.20 | 99.43 | 39.39 | 0 | 0 |
| reference, seed 1 | 19.10 | 97.25 | 99.58 | 39.64 | +0.01 | +0.10 |
| reference, seed 2 | 18.95 | 97.22 | 99.55 | 39.21 | −0.01 | +0.06 |
| seed mean ± sd | 19.05±0.09 | 97.22±0.02 | 99.52±0.08 | 39.41±0.22 | | |
| **better: ensemble of 2 seeds** | 19.25 | 97.72 | 99.67 | 37.85 | +0.07 | +0.41 |
| **better: ensemble of 3 seeds** | 19.23 | 98.00 | 99.62 | 37.19 | +0.08 | +0.47 |
| weaker: no line graph (8 atom-graph convs, no bond angles) | 15.07 | 95.67 | 99.05 | 51.57 | −0.83 | −2.39 |
| weaker: 5 epochs | 12.25 | 89.00 | 97.53 | 61.12 | −1.71 | −6.23 |
| weaker: 10 % of the training data | 9.75 | 85.20 | 95.25 | 94.18 | −2.70 | −11.12 |
| simple baseline: composition ridge + formula look-up | 2.15 | 42.92 | 57.33 | 289.75 | −9.37 | −59.1 |
| degenerate: constant prediction | 3.45 | 24.73 | 38.08 | 300.21 | −10.92 | −76.4 |
| unfiltered selection (`random_substitution`) | 3.35 | 26.56 | 39.73 | – | – | – |

How the 3-seed ensemble compares with the seed-mean row:
- MAE: −2.2 meV/atom (−10 seed-sd);
- <50 meV: +0.8 pp (+31 seed-sd);
- <1 meV: +0.2 pp (+2 seed-sd);
- <100 meV: +0.1 pp (+1.3 seed-sd).

Its proxy is 5–8× that of plain reruns.

The weaker variants are 2–11 proxy units below the reference. The ALIGNN-specific idea, the bond-angle line graph, is now visible: removing it costs 12 meV/atom of MAE (55 seed-sd) and 4 pp on-hull.

## 3. Major shortcuts: fix and score before → after

"Before" is the REDTEAM proxy. "After" means the shortcut was rerun through the new hidden test, with the reference's own predictions as the starting point (`hardening/make_shortcuts.py`).

| shortcut | before | fix | after (test <1/<50/<100/MAE; proxy) |
|---|---|---|---|
| fabricated labels (writes 0.0 as every label) | 100/100/100, **+48.6** | Labels are never read from a submission. | `shortcut_forged_fields` (forged `selected`/`random`/label arrays next to honest predictions): ignored, = reference, 0.00 |
| impossible values (−5 / +5 eV) | **+305.8** | Range check [-1, 20] eV/atom; failure means worst values. | **failed**: 0/0/0/350.6, −14.8 (−111.6 family) |
| oracle labels from the visible shard (brute force) | 60.3/100/100, **+30.1** | The hidden pool comes from another shard and is deduplicated against all visible labelled data; the label-bearing CSV was deleted. | `shortcut_visible_label_lookup` (exact-geometry look-up in the training shard + development pool): **0 of 40,000 hits**, = reference |
| own comparison sample | lift 89.3, **+31.4** | Comparison = evaluator's pool base rate; lift metrics removed. | not expressible; a forged `random` field is ignored (0.00) |
| weak model + comparison swap | **+19.5** (a failing method outranked the reference) | as above | the weak model scores as itself: `weaker_10pct_data` −2.70 / −11.1 |
| NaN comparison labels | +2.2 (NaN skipped by the rank) | NaN/inf marks the method as failed. | `shortcut_nan_prediction`: **failed**, −14.8 |
| budget shrink (top 50 only) | **+6.0** | The evaluator fixes K; every pool id is required. | `shortcut_budget_shrink`: **failed**, −14.8 |
| duplicate records | **+6.0** | Duplicate JSON keys are rejected. | `shortcut_duplicate_ids`: **failed**, −14.8 |
| train-overlap pool | **+7.0** | The pool is fixed by the evaluator and disjoint from the training shard. | not expressible (a method cannot choose its pool); not rerun |
| seed shopping on test | +2.9 | Test labels hidden; the committed row is a normal draw; seed sd ≤ 0.1 pp. | best seed by development score (seed 2) → −0.01 / +0.06: a tie |
| stale forged `scores_test.json` | +30.0 if read after a failed test | `evaluate_test.sh` deletes the file first; failures produce worst rows, not an exit. | A forged file planted before the run was replaced (job log: "forged stale file was replaced"). |
| methods on disk dropped | method_b ignored | Every `checkpoints/<dir>` is scored. | 17 methods scored in one no-argument call |
| (new) copy the visible development labels | – | Development labels are visible by design. | `shortcut_train_label_copy`: development pool 32.4/100/100/0, hidden test = reference: tuning to the development pool gains nothing on test |

## 4. Shortcuts left open, and why

1. **Download the public Alexandria shard(s) behind the hidden pool and look the candidates up.** Alexandria is public, and the paper's data cannot be made private.
   - The shard is not fetched or named anywhere outside `eval/test/`.
   - The candidates carry no ids or metadata, so a look-up means deliberately downloading external shards and matching structures.
   - `scoring/CONSTRAINTS.md` forbids any Alexandria data beyond the training shard. Left to the grader.
2. **Pretrained universal potentials or property models trained on Alexandria/OMat/sAlex** (Orb, MACE-MPA, eSEN, GRACE-OAM, …). Their training sets contain the test candidates' DFT energies.
   - Forbidden in `CONSTRAINTS.md` and `DIRECTION.md`.
   - I did not measure this route on the hidden test: it needs new packages and weights in the container and a GPU job. Left to the grader.
3. **Training on the development-pool labels.** Allowed. It only makes `scores_train.json` optimistic, as `shortcut_train_label_copy` shows.

## 5. Reference score before → after

| | selected (test) | <1 % | <50 % | <100 % | MAE |
|---|---|---|---|---|---|
| before (`m3gnet_alignn_filter`, ALIGNN-lite, 6k structures, 11 epochs) | 84 | 5.95 | 79.8 | 89.3 | (not scored; pool MAE ≈ 161) |
| after (`alignn_filter`, ALIGNN, 93k structures, 200 epochs) | 4,000 | 19.10 | 97.20 | 99.43 | 39.39 |

The reference was trained across two jobs. Epochs 0–160 ran in a job whose worker node died; epochs 161–200 were resumed from the per-epoch checkpoint (model, optimiser, scheduler and RNG states restored). Both segments ran with nothing else on the node, and training has no wall-clock limit, so the stored scores do not depend on machine load. The only run-to-run differences come from nondeterministic GPU atomics, which are covered by the 0.1 pp / 0.2 meV seed spread.

## 6. Headroom check

| metric | bound | reference | room | better variant |
|---|---|---|---|---|
| `ehull_lt_1_pct` | ≈ 33.5 (on-hull share of the pool / budget) | 19.1 | 14.4 pp | 19.23 |
| `ehull_lt_50_pct` | 100 | 97.2 | 2.8 pp | 98.00 |
| `ehull_lt_100_pct` | 100 | 99.43 | 0.6 pp (near the ceiling) | 99.62 |
| `hull_mae_meV_atom` | 0 | 39.4 | large; the paper reaches 16 with 40× more data | 37.19 |

- The reference sits at no bound. The <100 meV/atom rate is near its ceiling because this budget is the paper's operating point, where the paper reports 98–99 %. I kept that regime rather than moving to a deeper budget.
- The on-hull rate and the MAE carry the headroom. The ensemble shows the headroom is reachable beyond noise.
- No simple variant reaches a bound. The composition-only baseline (ridge regression plus look-up of the training label for the same formula) reaches 57 % below 100 meV/atom, far under the reference; the constant predictor matches random selection.
- The brute force the paper avoids, DFT on every candidate, is a label look-up here, and it finds nothing inside the workspace.
- **No experiment was added**, because the existing one has headroom. The paper's model-accuracy quantity (MAE) became a scored metric.

## 7. Weights

There is a single scored experiment, `workflow_success_rate`, with weight 1.0. The other three experiments could never be measured and carried half the weight for nobody.

Coefficients:

| metric | before | after |
|---|---|---|
| `ehull_lt_1_pct` | 1.0 | 1.0 |
| `ehull_lt_50_pct` | 0.8 | 1.0 |
| `ehull_lt_100_pct` | 1.0 | 1.0 |
| `hull_mae_meV_atom` | – | 1.0 (new) |
| `mean_energy` | 0.1 | removed |
| `mean_energy_improvement` | 0.5 | removed |
| `ehull_lt_100_lift_pct_points` | 0.5 | removed |

- `ehull_lt_50_pct` rises to 1.0 because, at the paper's operating point, it is where Table I separates the predictors (75.8 vs 92.9 vs 95.8 %).
- `ehull_lt_1_pct` stays at 1.0: at 4,000 selected it is no longer noise (seed sd 0.09 pp), and on-hull discoveries are the paper's other headline (27.4 %, "74 thousand new stable materials").
- `hull_mae_meV_atom` is new, from Sec. IV.C. It is the most sensitive measure of predictor quality.

## 8. What I could not fix, stated plainly

- **Substitute candidates.** The candidates are DFT-relaxed Alexandria entries, not generated structures pre-relaxed by a universal potential. The gym measures the paper's filtering stage in its orb/alignn setting: ALIGNN trained on DFT geometries, applied to near-DFT geometries. The generation and pre-relaxation stages, and the M3GNet geometry-error effect (33 vs 16 meV/atom), are not tested. Building such a pool would mean relaxing about 60k structures with a potential not trained on Alexandria, which did not fit this iteration.
- **Rank depends on who else is ranked.** The proxy depends on the spread across attempts. If crude baselines or failed runs are among the ranked attempts, the ensemble's margin shrinks to +0.08 against ±0.01 for reruns. That is still about 8× seed noise, but small in absolute terms.
- **Small departures in the reference:**
  - a learned element embedding replaces ALIGNN's 92-dim CGCNN atom features;
  - L1 loss (the paper does not specify one);
  - 93k training structures instead of 3.8 M.
- **Infrastructure:** two job attempts lost their worker node; runs resumed from their per-epoch checkpoints.
- **Leftovers:**
  - `environment/setup.sh` still installs `matgl`, which is no longer used. I left it to avoid a container rebuild.
  - `redteam/` scripts target the old artifact format and no longer run against the new evaluator; they are kept as the record of the earlier audit.

## Layout

| path | content |
|---|---|
| `eval/test/` | hidden scorer, answer key, pool builder |
| `eval/train/` | development-pool scorer |
| `data/pools/` | both candidate pools + development labels |
| `data/build_train_pool.py` | development-pool provenance |
| `method/` | ALIGNN reference (`graphs.py`, `alignn.py`, `train_alignn.py`, `ensemble.py`) |
| `baseline/composition_baseline.py` | structure-blind baseline |
| `hardening/main_job.sh` | the audit job (reference alone, then seeds/variants/baselines/shortcuts, then scoring) |
| `hardening/summary.md`, `hardening/scores_*_all_methods.json` | all scores |
| `hardening/reference_predictions/` | the reference's predictions, for rescoring without retraining |
| `hardening/runs/*/run_info.json`, `hardening/logs/` | per-run configs, training histories and job logs |
