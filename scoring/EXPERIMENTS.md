# Experiment Overview

## workflow_success_rate

This experiment tests whether a candidate-selection system enriches a generated crystal-structure pool for thermodynamically stable or near-stable structures. Each method selects a fixed number of candidates, and the selected set is compared with an unfiltered sample from the same pool using held-out convex-hull-distance labels.

The experiment is meant to establish selection value under a fixed validation budget. It should not reward changing the candidate pool, using validation labels during selection, weakening the structural label-matching rule, or altering the number of validated candidates.

The active score reports threshold success rates, lift over the unfiltered comparison sample, and mean held-out hull distance for the selected set. Higher near-stability rates and larger lift indicate a better screening system, provided the same candidate pool and validation labels are used.
