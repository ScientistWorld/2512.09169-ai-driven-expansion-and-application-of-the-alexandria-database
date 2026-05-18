# Research Direction

## Research Problem

Improve the ability to identify thermodynamically stable or near-stable generated crystal candidates before expensive validation. A successful method should rank the shared Matra-Genoa candidate pool so that a fixed validation budget contains more low-hull-distance structures than an unfiltered sample from the same pool.

## In Scope

Future scientist agents may improve:

- crystal-structure representations for stability prediction,
- supervised learning objectives for hull-distance ranking,
- uncertainty-aware or ensemble ranking strategies,
- candidate preprocessing or relaxation that preserves the shared evaluation contract,
- active-learning or calibration strategies that use only allowed training labels,
- candidate generation strategies when added as separately documented experiments.

## Out of Scope

- Using held-out evaluation labels, duplicated evaluation records, or manual lookup tables.
- Optimizing a metric that measures closeness to published numbers rather than the underlying scientific quantity.
- Changing the selected-count budget, candidate pool, structural-match rule, or label source for the active experiment.
- Reporting wall-clock speed or throughput as a scored metric.
- Depending on paid APIs or unreproducible private data.

## Desired Improvements

The preferred direction is to improve enrichment of near-stable candidates while preserving fair comparison to the unfiltered baseline. Gains should be visible in both the primary threshold metric and the lift over the comparison sample, with ranking-quality metrics used as supporting evidence when available.
