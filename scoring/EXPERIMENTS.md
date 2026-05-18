# Experiment Overview

## workflow_success_rate
Tests whether a candidate-selection system enriches a held-out pool for structures that are thermodynamically stable or near-stable. The selected set is compared with an unfiltered sample from the same pool using held-out hull-distance labels.

Final reproduction setting: 6,000 training structures, 3,000 held-out candidates, and 150 selected candidates. Earlier smoke coverage used 2,500 training structures, 1,000 held-out candidates, and 200 selected candidates.

## alignn_model_accuracy
Tests whether the stability-ranking model predicts held-out hull distances accurately enough to support candidate filtering. This measures the model prediction quality separately from the final selected-set success rate.
