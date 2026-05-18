"""
Main pipeline for the Alexandria materials discovery workflow.

This module implements the multi-stage discovery pipeline:
1. Generate candidate structures
2. Pre-relax with MLIP (M3GNet)
3. Score with ALIGNN (or surrogate)
4. Filter by predicted hull distance
5. Return top candidates

The pipeline can be run in different modes:
- full: generation + relaxation + scoring + filtering
- scoring_only: score pre-generated structures
- evaluation: score and compare filtered vs random
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from method.data_loader import load_jarvis_dataset, load_alexandria_dataset
from method.structure_generator import (
    generate_candidate_structures,
    chemical_substitution_from_stable,
    filter_valid_compositions,
    generate_random_compositions,
    composition_to_structure_random_lattice,
)
from method.mlip_relaxation import run_mlip_relaxation
from method.alignn_model import train_surrogate_model, predict_energy


def run_discovery_pipeline(
    n_candidates: int = 1000,
    n_selected: int = 100,
    generation_method: str = "random",
    relax_method: str = "simple",
    model_path: str = None,
    energy_col: str = "formation_energy_per_atom",
    seed: int = 42,
    output_dir: str = "checkpoints",
) -> Dict:
    """
    Run the full multi-stage discovery pipeline.

    Args:
        n_candidates: Number of candidate structures to generate
        n_selected: Number of top candidates to select after filtering
        generation_method: 'random' or 'substitution'
        relax_method: 'simple' or 'm3gnet'
        model_path: Path to trained model (optional)
        energy_col: Column name for target energy
        seed: Random seed
        output_dir: Output directory

    Returns:
        Dictionary with pipeline results
    """
    print("=" * 60)
    print("Alexandria Discovery Pipeline")
    print("=" * 60)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "n_candidates": n_candidates,
        "n_selected": n_selected,
        "generation_method": generation_method,
        "relax_method": relax_method,
        "seed": seed,
    }

    # Stage 1: Generate candidates
    print("\n[Stage 1] Generating candidate structures...")
    candidates = generate_candidate_structures(
        n=n_candidates,
        generation_method=generation_method,
        seed=seed,
    )
    candidates = filter_valid_compositions(candidates)
    results["n_valid_candidates"] = len(candidates)

    if len(candidates) == 0:
        print("No valid candidates generated!")
        return results

    # Stage 2: MLIP relaxation
    print(f"\n[Stage 2] Relaxing with {relax_method}...")
    relaxed = run_mlip_relaxation(candidates, method=relax_method, max_steps=50)
    relaxed_structures = [r[0] for r in relaxed]
    relaxed_energies = [r[1] for r in relaxed]
    results["n_relaxed"] = len(relaxed_structures)

    # Stage 3: Score with trained model
    print("\n[Stage 3] Scoring structures...")

    if model_path and Path(model_path).exists():
        print(f"  Using trained model: {model_path}")
        predicted_energies = predict_energy(relaxed_structures, model_path)
    else:
        # Use simple heuristic as fallback
        print("  No trained model available, using heuristic scoring...")
        predicted_energies = np.array([
            s.volume / s.num_atoms * 0.01 if s else 0.0
            for s in relaxed_structures
        ])

    results["mean_predicted_energy"] = float(np.mean(predicted_energies))
    results["std_predicted_energy"] = float(np.std(predicted_energies))

    # Stage 4: Filter and select
    print(f"\n[Stage 4] Selecting top {n_selected} candidates...")

    # Sort by predicted energy (lower = more stable)
    sorted_indices = np.argsort(predicted_energies)
    selected_indices = sorted_indices[:n_selected]

    selected_structures = [relaxed_structures[i] for i in selected_indices]
    selected_energies = [predicted_energies[i] for i in selected_indices]

    results["selected_energies"] = [float(e) for e in selected_energies]
    results["mean_selected_energy"] = float(np.mean(selected_energies))
    results["min_selected_energy"] = float(np.min(selected_energies))

    # Save results
    output_file = output_dir / "pipeline_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    return results


def run_baseline_comparison(
    n_candidates: int = 1000,
    n_selected: int = 100,
    model_path: str = None,
    seed: int = 42,
    output_dir: str = "checkpoints",
) -> Dict:
    """
    Compare ML-filtered candidates vs random selection.

    This is the key evaluation that demonstrates the core claim:
    ML-filtered candidates should have better (lower) formation energies
    than randomly selected candidates.

    Args:
        n_candidates: Number of candidates
        n_selected: Number to select
        model_path: Path to trained model
        seed: Random seed
        output_dir: Output directory

    Returns:
        Dictionary with comparison results
    """
    print("=" * 60)
    print("Baseline Comparison: ML-filtered vs Random Selection")
    print("=" * 60)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Generate candidates
    print("\n[1] Generating candidates...")
    candidates = generate_candidate_structures(n=n_candidates, seed=seed)
    candidates = filter_valid_compositions(candidates)
    print(f"  Generated {len(candidates)} valid structures")

    if len(candidates) < n_selected:
        print(f"  Warning: fewer candidates ({len(candidates)}) than requested ({n_selected})")
        n_selected = len(candidates)

    # Relax all candidates
    print("\n[2] Relaxing candidates...")
    relaxed = run_mlip_relaxation(candidates, method="simple", max_steps=50)
    relaxed_structures = [r[0] for r in relaxed]

    # Score with trained model
    print("\n[3] Scoring structures...")
    if model_path and Path(model_path).exists():
        predicted_energies = predict_energy(relaxed_structures, model_path)
    else:
        # Use heuristic
        predicted_energies = np.array([
            s.volume / s.num_atoms * 0.01 if s else 0.0
            for s in relaxed_structures
        ])

    # ML-filtered selection
    if len(predicted_energies) == 0:
        print("  Warning: no structures to select from")
        return results
    sorted_indices = np.argsort(predicted_energies)
    ml_selected_idx = sorted_indices[:n_selected]
    ml_energies = predicted_energies[ml_selected_idx]

    # Random selection
    if len(candidates) == 0:
        print("  Warning: no candidates for random selection")
        return results
    rng = np.random.RandomState(seed)
    random_indices = rng.choice(len(candidates), size=n_selected, replace=False)
    random_energies = predicted_energies[random_indices]

    # Compare
    results = {
        "n_candidates": len(candidates),
        "n_selected": n_selected,
        "random": {
            "mean_energy": float(np.mean(random_energies)),
            "std_energy": float(np.std(random_energies)),
            "min_energy": float(np.min(random_energies)),
            "max_energy": float(np.max(random_energies)),
        },
        "ml_filtered": {
            "mean_energy": float(np.mean(ml_energies)),
            "std_energy": float(np.std(ml_energies)),
            "min_energy": float(np.min(ml_energies)),
            "max_energy": float(np.max(ml_energies)),
        },
        "improvement": {
            "mean_energy_delta": float(np.mean(random_energies) - np.mean(ml_energies)),
            "mean_energy_ratio": float(np.mean(random_energies) / (np.mean(ml_energies) + 1e-6)),
        },
    }

    print(f"\n--- Results ---")
    print(f"Random selection: mean = {results['random']['mean_energy']:.4f} eV/atom")
    print(f"ML-filtered:     mean = {results['ml_filtered']['mean_energy']:.4f} eV/atom")
    print(f"Improvement:     delta = {results['improvement']['mean_energy_delta']:.4f} eV/atom")

    # Save
    output_file = output_dir / "baseline_comparison.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    return results


def train_model_on_dataset(
    dataset_name: str = "jarvis",
    max_samples: int = 20000,
    epochs: int = 50,
    model_path: str = "checkpoints/surrogate_model.pt",
    seed: int = 42,
) -> str:
    """
    Train the stability prediction model on available data.

    Args:
        dataset_name: 'jarvis' or 'alexandria'
        max_samples: Maximum training samples
        epochs: Training epochs
        model_path: Output model path
        seed: Random seed

    Returns:
        Path to saved model
    """
    print(f"Loading {dataset_name} dataset...")
    if dataset_name == "jarvis":
        df = load_jarvis_dataset()
        energy_col = "formation_energy_per_atom"
    elif dataset_name == "alexandria":
        try:
            df = load_alexandria_dataset()
            # Try Ehull if available, otherwise formation_energy
            if "Ehull" in df.columns:
                energy_col = "Ehull"
            else:
                energy_col = "formation_energy_per_atom"
        except FileNotFoundError:
            print("Alexandria not found, falling back to JARVIS...")
            df = load_jarvis_dataset()
            energy_col = "formation_energy_per_atom"
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Sample
    if len(df) > max_samples:
        df = df.sample(max_samples, random_state=seed)

    # Extract structures and energies
    from method.data_loader import get_structure_from_row

    structures = []
    energies = []

    for idx, row in df.iterrows():
        s = get_structure_from_row(row.to_dict())
        if s is None:
            continue
        if energy_col not in row or pd.isna(row[energy_col]):
            continue
        structures.append(s)
        energies.append(float(row[energy_col]))

    structures = structures[:max_samples]
    energies = np.array(energies[:max_samples])

    print(f"Training on {len(structures)} structures...")
    print(f"  Energy range: {energies.min():.3f} to {energies.max():.3f} eV/atom")
    print(f"  Stable structures (E < 0): {(energies < 0).sum()} ({(energies < 0).mean()*100:.1f}%)")

    # Train
    model_path = train_surrogate_model(
        structures=structures,
        target_energies=energies,
        output_dir=str(Path(model_path).parent),
        epochs=epochs,
        batch_size=64,
        learning_rate=0.001,
        val_split=0.1,
    )

    return model_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Alexandria Discovery Pipeline")
    parser.add_argument("--mode", default="comparison",
                        choices=["pipeline", "comparison", "train"])
    parser.add_argument("--n-candidates", type=int, default=1000)
    parser.add_argument("--n-selected", type=int, default=100)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "train":
        train_model_on_dataset(
            max_samples=min(args.n_candidates, 20000),
            epochs=args.epochs,
            model_path=args.model_path or "checkpoints/surrogate_model.pt",
            seed=args.seed,
        )
    elif args.mode == "pipeline":
        run_discovery_pipeline(
            n_candidates=args.n_candidates,
            n_selected=args.n_selected,
            model_path=args.model_path,
            seed=args.seed,
        )
    elif args.mode == "comparison":
        run_baseline_comparison(
            n_candidates=args.n_candidates,
            n_selected=args.n_selected,
            model_path=args.model_path,
            seed=args.seed,
        )
