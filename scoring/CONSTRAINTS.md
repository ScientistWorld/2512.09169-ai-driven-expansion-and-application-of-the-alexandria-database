# Scientist Constraints

<!-- Do not edit this unless you decide to stop -->

A scientist agent will attempt to improve on the reproduced results. These constraints define what the scientist must hold fixed so any improvement reflects genuine methodological innovation.

## Model Architecture

The scientist must use a **graph neural network** for crystal structure representation. Specifically:
- Input must be a crystal graph (atoms as nodes, bonds as edges)
- The model must leverage bond angles or higher-order interactions (not just pairwise distances)
- Acceptable models: ALIGNN, M3GNet, matgl GNN, or structurally equivalent alternatives
- **Not allowed**: Composition-only models (Ignet, CGCNN without line graphs), 
  feedforward MLPs on composition features alone

**Why this constraint**: The paper's core insight is that graph neural networks 
that capture local atomic environments (bond angles, coordination) dramatically 
outperform simple composition-based models for hull distance prediction.

## Data

The scientist must use **only DFT-calculated formation energies** as the target variable for training the stability prediction model. Acceptable sources:
- JARVIS Materials Project dataset
- Alexandria dataset
- Materials Project dataset
- Any dataset with DFT-computed formation energies

**Not allowed**:
- Experimental formation energies
- Heuristic-based energy estimates as training targets
- Pre-trained models that were not trained on DFT data

## Generation Method

The scientist must generate **crystal structures** as the candidate pool, not use pre-existing structures from the training set. Acceptable generation methods:
- Random composition generation
- Prototype-based enumeration
- Chemical substitution
- Generative models (Matra-Genoa, CDVAE, etc.)

**Not allowed**:
- Directly selecting from the training set
- Filtering existing databases without generating new candidates

## Evaluation Protocol

The scientist must compare ML-filtered selection against **random selection** on the same candidate pool. Both methods must:
- Use the same generated candidate set
- Select the same number of candidates
- Be evaluated against ground-truth DFT energies (or model predictions on a held-out test set)

## Compliance Checklist

- [ ] Using a graph neural network (not composition-only)
- [ ] Training on DFT-computed formation energies (not experimental or heuristic)
- [ ] Evaluating on held-out DFT data or independent dataset
- [ ] Comparing ML-filtered vs random selection on the same candidate pool
- [ ] Using crystal structures as candidates (not pre-existing stable compounds)
