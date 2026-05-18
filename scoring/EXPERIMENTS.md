# Experiment Overview

## workflow_success_rate
Tests whether a candidate-selection system enriches a held-out pool for structures that are thermodynamically stable or near-stable. The selected set is compared with an unfiltered sample from the same pool using held-out hull-distance labels.

Final reproduction setting: 6,000 training structures, 3,000 held-out candidates, and 150 selected candidates. The final stabilized run selected 93.33% near-stable candidates below 100 meV/atom versus 32.67% for random selection. Earlier smoke coverage used 2,500 training structures, 1,000 held-out candidates, and 200 selected candidates.

The current method run also writes `checkpoints/generated_workflow_results.json`, a non-scored smoke artifact for the generated-candidate side of the paper workflow. It verifies that Matra-Genoa generated CIF candidates can be loaded, relaxed at reduced scale, scored by the trained hull predictor, and filtered. It is not listed as a scoring target because those generated CIFs do not include DFT hull-distance labels.

## alignn_model_accuracy
Measures the held-out accuracy of the stability predictor used for filtering. The score is computed on the same held-out candidate pool as `workflow_success_rate`, using only stored predicted and true hull distances from the method artifact.

This experiment checks the model-quality side of the paper's claim: enrichment should come from a useful hull-distance predictor, not from the evaluator regenerating labels or selecting structures directly.
