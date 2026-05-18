# Experiment Overview

## workflow_success_rate

This experiment tests whether a candidate-selection system enriches a held-out crystal-structure pool for thermodynamically stable or near-stable structures. Each method selects a fixed number of candidates, and the selected set is compared with an unfiltered sample from the same pool using held-out convex-hull-distance labels.

The active reproduction uses 6,000 labeled training structures, 3,000 held-out candidates, and a 150-candidate selection budget. The reproduced selected set has 89.33% of candidates below 100 meV/atom, compared with 32.67% for the unfiltered sample.

The experiment is meant to establish selection value under a fixed validation budget. It should not reward changing the candidate pool, using held-out labels during selection, or altering the number of validated candidates.
