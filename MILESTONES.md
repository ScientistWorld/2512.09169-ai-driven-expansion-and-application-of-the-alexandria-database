# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-18 15:22] - method_runs
- Audited the previous reduced benchmark and found it used metadata-only Alexandria CSV rows with reconstructed coordinates.
- Added a loader for the official Alexandria JSON shard with real pymatgen structures and prepared a job to validate the ALIGNN-style filtering benchmark on those DFT entries.

## Stop Justification
- Not stopping; submitting a real-structure validation job toward `core_claim`.
