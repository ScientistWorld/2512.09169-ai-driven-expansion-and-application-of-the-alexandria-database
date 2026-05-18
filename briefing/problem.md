# Problem Definition

## Research Question

Computational materials discovery often produces far more candidate crystal structures than can be validated with density functional theory (DFT). DFT hull-distance calculations are accurate enough to decide whether a candidate is thermodynamically stable or near-stable, but they are too expensive to apply indiscriminately to every generated structure.

The benchmark problem is to rank or filter a large pool of candidate crystal structures so that a fixed validation budget is spent on candidates most likely to lie near the thermodynamic convex hull.

## Inputs

A method receives candidate crystal structures and may use training data containing crystal structures with DFT-derived stability labels. The candidate pool, validation labels, and split definitions are fixed by the environment so that different methods are compared on the same task.

## Output Contract

A method must write a result artifact containing:

- the selected candidate records,
- an unfiltered comparison sample from the same candidate pool,
- predicted hull-distance scores for candidates when available,
- true held-out hull-distance labels for evaluation.

The default artifact path is `checkpoints/alexandria_filter_results.json`.

## Success Criteria

A successful solution should:

1. Enrich the selected set for candidates with low DFT hull distance.
2. Outperform unfiltered selection from the same candidate pool.
3. Keep the validation budget fixed so gains come from better ranking or filtering.
4. Avoid using held-out labels, duplicate training structures, or evaluation-specific shortcuts.
5. Remain practical for large candidate pools, even when the reproduced environment uses a reduced slice.

## Primary Scientific Quantity

The main quantity is the percentage of selected candidates whose DFT distance to the convex hull is below a fixed threshold:

- `ehull_lt_1_pct`: effectively on the convex hull.
- `ehull_lt_50_pct`: close to stable.
- `ehull_lt_100_pct`: near-stable and the primary target.

The benchmark also measures improvement over the unfiltered comparison sample so that methods are rewarded for genuine enrichment rather than for exploiting an unusually easy candidate pool.
