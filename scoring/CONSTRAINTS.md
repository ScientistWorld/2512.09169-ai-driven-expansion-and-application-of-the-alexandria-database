# Scientist Constraints

These constraints define what future scientist agents must hold fixed so score improvements reflect genuine progress on candidate stability screening.

## Data and Labels

- Use the environment-provided Alexandria training labels and Matra-Genoa generated candidate pool unless a documented extension is added as a separate experiment.
- Treat held-out hull-distance labels as evaluation-only. They may not be used for candidate selection, model fitting, prompt construction, hyperparameter selection, or manual filtering.
- Use DFT-derived stability labels as the supervised target when training predictors for this task.
- Do not replace held-out labels with heuristic estimates, published table values, or values computed by the method itself.

## Candidate Pool

- Compare methods on the same matched Matra-Genoa candidate pool and the same selected-count budget.
- Do not select candidates directly from the training set or from records duplicated in the training set.
- Do not discard difficult candidates from the pool unless the same deterministic preprocessing is applied to every method and documented in the evaluation code.
- Do not weaken the Alexandria structural-match rule to composition-only labeling for scored results.

## Method Scope

- Methods should use crystal-structure information to rank or filter candidates for thermodynamic stability.
- Composition-only shortcuts, memorized label lookup, or direct sorting by held-out labels are out of scope.
- Using additional training data is allowed only if it is public, reproducible, documented, and does not include the held-out evaluation labels.

## Evaluation Contract

- Write outputs in the artifact format consumed by `scripts/evaluate.sh`.
- Keep candidate identifiers stable so deterministic train/test slicing remains valid.
- Report both the selected set and the unfiltered comparison sample from the same pool.
- Do not modify `eval/`, `data/`, or `scoring/reference.json` to make a method appear better.

## Compliance Checklist

- [ ] Same candidate pool and selected-count budget.
- [ ] Held-out labels unused during selection or training.
- [ ] DFT-derived targets used for supervised stability learning.
- [ ] Matra-Genoa candidates are evaluated only when matched to Alexandria DFT records by the shared rule.
- [ ] Crystal structures, not only compositions or identifiers, used for ranking.
- [ ] Evaluation artifact includes selected and unfiltered comparison records.
