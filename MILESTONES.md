# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-18 15:22] - method_runs
- Audited the previous reduced benchmark and found it used metadata-only Alexandria CSV rows with reconstructed coordinates.
- Added a loader for the official Alexandria JSON shard with real pymatgen structures and prepared a job to validate the ALIGNN-style filtering benchmark on those DFT entries.

### [2026-05-18 15:36] - method_runs
- Continuation audit found the active submitted path still omitted generated candidates and pre-relaxation.
- Downloaded the public Matra-Genoa CIF archive and added a generated-candidate filtering demo that loads generated CIFs, applies a scaled relaxation step, scores them with the trained ALIGNN-style hull predictor, and saves a workflow artifact.
- Updated evaluation to reject stale pre-JSON artifacts; submitting a new run is required before restoring `core_claim`.

## Stop Justification
- Not stopping; submitting a real-structure validation job toward `core_claim`.
