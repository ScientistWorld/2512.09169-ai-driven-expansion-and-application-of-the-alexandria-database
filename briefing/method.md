# Paper's Method

How the paper approaches the problem.

## Key Contribution

The paper describes a multi-stage discovery workflow used to grow the Alexandria database. It has four stages:
1. generate candidates (Matra-Genoa);
2. pre-relax them with a universal ML interatomic potential (M3GNet, later Orb-v2);
3. estimate each candidate's distance to the DFT convex hull with a specialised graph neural network (ALIGNN), keeping only candidates predicted close to the hull;
4. validate the kept candidates with DFT.

The paper's benchmark (Table I) shows the third stage is what matters:
- MLIP energies used directly select 46 % of candidates within 100 meV/atom of the hull, against 36 % for random substitution;
- FAENet reaches 94 %;
- ALIGNN reaches 98–99 %, with 15–27 % of the selected candidates on the hull.

## The hull-distance predictor (ALIGNN)

- **Input graph.** Each crystal is an atomistic graph: atoms are nodes, and bonds connect each atom to its 12 nearest neighbours within 8 Å. It also has a line graph whose nodes are the bonds and whose edges are bond pairs sharing an atom, carrying the bond angle.
- **Features.** Bond lengths are expanded in 80 radial basis functions; angle cosines in 40.
- **Network.**
  - 4 ALIGNN layers, each an edge-gated graph convolution on the atomistic graph followed by one on the line graph;
  - then 4 edge-gated graph convolutions on the atomistic graph;
  - average pooling over atoms, then a linear output.
- **Training (paper).**
  - 4.4 M Alexandria structures with DFT hull distances from 0 to 8 eV/atom;
  - 3.8 M used for training, 300 k for validation, 300 k for testing;
  - 200 epochs; the best epoch on the validation set is kept.
- **Accuracy.** MAE 16 meV/atom from DFT geometries, 33 meV/atom from M3GNet geometries.
- **Selection.** Candidates are filtered by their predicted hull distance (cutoffs of 25–200 meV/atom in practice) before DFT.

## Reference implementation in this gym (`method/`)

- `method/graphs.py`: builds the ALIGNN graphs (12-NN within 8 Å, undirected bonds, line graph with backtracking).
- `method/alignn.py`: the ALIGNN network with the default ALIGNN configuration (hidden 256, embedding 64, 80/40 RBFs, 4 ALIGNN + 4 GCN layers). One substitution: a learned per-element embedding replaces the 92-dim CGCNN atom-feature table. Batching is in plain PyTorch.
- `method/train_alignn.py`:
  - trains on the 98k-structure training shard, holding out 5 % for validation;
  - 200 epochs, AdamW (lr 1e-3, weight decay 1e-5), one-cycle schedule, batch 64, L1 loss;
  - keeps the best validation epoch;
  - predicts both pools, clipping negative predictions to 0.
- Run: `bash scripts/method.sh` (about 2.2 h on one H100).

## Departures from the paper (scale and setting)

- **Training data:** 93k structures, not 3.8M.
- **Candidates:** the candidates are DFT-relaxed Alexandria entries, not Matra-Genoa structures pre-relaxed by Orb-v2. This is the limit of a perfect pre-relaxation, so the setting matches the paper's orb/alignn row (ALIGNN trained on DFT geometries). There is no generation or MLIP stage.
- **Validation:** DFT validation is a look-up of the database labels.
- **Budget:** the selection is a fixed budget (10 % of the pool) rather than a cutoff, so that methods are compared at equal DFT cost.
