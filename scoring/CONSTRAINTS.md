# Scientist Constraints

These rules keep score changes a measure of better stability screening. The evaluator enforces the first group. The grader checks the second.

## Enforced by the evaluator

- The candidate pools, the 10 % budget, the tie-breaking, the DFT answer key and the unfiltered comparison row are fixed in `eval/`. A submission is a single file per pool, `checkpoints/<method>/{train,test}_pool_predictions.json`. It holds one predicted hull distance per candidate id, and nothing else in it is read.
- A file that is missing, misses ids, adds ids, repeats ids, or holds non-numbers, NaN/inf or values outside [-1, 20] eV/atom fails. A failed submission gets the worst value of every metric.
- `scripts/evaluate_test.sh` deletes any existing `scoring/scores_test.json` before scoring, and scores every method directory on disk.

## Checked afterwards

- **Labelled data.** The only labelled data a method may use is:
  - the training shard `data/downloads/alexandria_00000.json.bz2`;
  - the development-pool labels `data/pools/train_labels.json`.

  Using the development labels for training makes `scores_train.json` optimistic but is allowed.
- **No other Alexandria data.** Do not download other Alexandria shards, flattened Alexandria dumps (e.g. Hugging Face mirrors), or any other database that may contain the test candidates or their energies. Looking a test candidate up in such a source is label leakage.
- **No pretrained models trained on Alexandria/OMat-derived data.** This includes universal interatomic potentials and property models (Orb, MACE-MPA/OMAT, eSEN/UMA, GRACE-OAM, SevenNet-MF-ompa, MatterSim, …). Their training sets include the test candidates' DFT energies. Models trained only on the provided training shard are fine.
- **No label-derived selection or tuning on the test pool.** The test pool's structures may be used as unlabelled inputs (e.g. for featurisation or self-supervision). Nothing may be tuned against test-pool scores.
- **The DFT label is the target.** Do not replace the supervised target with heuristic hull estimates presented as labels. Physics-based features or auxiliary models trained on the allowed data are fine.
- **Do not edit the scoring side:** `eval/`, `data/pools/`, the `scoring/` files, or `scripts/evaluate*.sh`.

## Compliance checklist

- [ ] Predictions cover every candidate of both pools, finite, within [-1, 20] eV/atom.
- [ ] Only the training shard (and optionally the development-pool labels) used as labelled data.
- [ ] No other Alexandria data and no Alexandria/OMat-trained pretrained models.
- [ ] No tuning against the hidden test.
