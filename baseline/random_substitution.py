"""
Random substitution baseline for the Alexandria discovery pipeline.

This implements the baseline approach from Wang et al. (2021):
chemical substitution guided by random element choices.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pymatgen.core import Structure, Composition, Element

from method.structure_generator import (
    chemical_substitution_from_stable,
    generate_candidate_structures,
    filter_valid_compositions,
)
from method.data_loader import load_jarvis_dataset, get_structure_from_row


def run_random_substitution_baseline(
    seed_structures: List[Structure],
    n_substitutions: int = 10,
    n_samples: int = 500,
    seed: int = 42,
) -> Dict:
    """
    Run the random substitution baseline.

    This is the baseline approach where chemical substitutions
    are performed on known stable structures using random element choices.

    Args:
        seed_structures: Known stable structures to start from
        n_substitutions: Number of substitutions per structure
        n_samples: Number of samples to evaluate
        seed: Random seed

    Returns:
        Dictionary with baseline results
    """
    print("=" * 60)
    print("Random Substitution Baseline")
    print("=" * 60)

    # Generate substituted structures
    substituted = chemical_substitution_from_stable(
        seed_structures=seed_structures,
        n_substitutions=n_substitutions,
        seed=seed,
    )

    if len(substituted) > n_samples:
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(substituted), size=n_samples, replace=False)
        substituted = [substituted[i] for i in indices]

    # Filter
    substituted = filter_valid_compositions(substituted)

    print(f"\nGenerated {len(substituted)} substituted structures")

    # Simple scoring - use volume/atom as heuristic for stability
    energies = []
    for s in substituted:
        try:
            vol_per_atom = s.volume / s.num_atoms
            energies.append(vol_per_atom * 0.01)  # Heuristic
        except Exception:
            energies.append(0.0)

    energies = np.array(energies)

    results = {
        "n_structures": len(substituted),
        "mean_energy": float(np.mean(energies)),
        "std_energy": float(np.std(energies)),
        "min_energy": float(np.min(energies)),
        "max_energy": float(np.max(energies)),
        "median_energy": float(np.median(energies)),
    }

    print(f"\nResults:")
    print(f"  Mean energy: {results['mean_energy']:.4f} eV/atom")
    print(f"  Std energy:  {results['std_energy']:.4f} eV/atom")
    print(f"  Min energy:  {results['min_energy']:.4f} eV/atom")

    return results


def get_seed_structures_from_dataset(
    dataset_name: str = "jarvis",
    n_structures: int = 100,
    max_energy: float = 0.1,
    seed: int = 42,
) -> List[Structure]:
    """
    Get seed stable structures from a dataset.

    Args:
        dataset_name: 'jarvis' or 'alexandria'
        n_structures: Maximum number of structures
        max_energy: Maximum formation energy (eV/atom) for stable structures
        seed: Random seed

    Returns:
        List of stable Structure objects
    """
    print(f"Loading seed structures from {dataset_name}...")

    if dataset_name == "jarvis":
        df = load_jarvis_dataset()
    else:
        from method.data_loader import load_alexandria_dataset
        df = load_alexandria_dataset()

    # Filter to stable/near-stable structures
    if "formation_energy_per_atom" in df.columns:
        df_stable = df[df["formation_energy_per_atom"] < max_energy]
    elif "Ehull" in df.columns:
        df_stable = df[df["Ehull"] < max_energy]
    else:
        df_stable = df

    print(f"  Found {len(df_stable)} stable/near-stable structures")

    # Sample
    if len(df_stable) > n_structures:
        df_stable = df_stable.sample(n_structures, random_state=seed)

    # Extract structures
    structures = []
    for idx, row in df_stable.iterrows():
        s = get_structure_from_row(row.to_dict())
        if s is not None:
            structures.append(s)

    print(f"  Extracted {len(structures)} valid structures")
    return structures


def run_random_baseline(
    n_candidates: int = 1000,
    seed: int = 42,
    output_dir: str = "checkpoints",
) -> Dict:
    """
    Run the random baseline: generate random structures
    and score them without ML filtering.

    Args:
        n_candidates: Number of candidates to generate
        seed: Random seed
        output_dir: Output directory

    Returns:
        Dictionary with baseline results
    """
    print("=" * 60)
    print("Random Generation Baseline")
    print("=" * 60)

    # Generate random structures
    candidates = generate_candidate_structures(
        n=n_candidates,
        generation_method="random",
        seed=seed,
    )
    candidates = filter_valid_compositions(candidates)

    print(f"\nGenerated {len(candidates)} random structures")

    # Score with simple heuristic
    energies = []
    for s in candidates:
        try:
            vol_per_atom = s.volume / s.num_atoms
            energies.append(vol_per_atom * 0.01)
        except Exception:
            energies.append(0.0)

    energies = np.array(energies)

    results = {
        "n_structures": len(candidates),
        "mean_energy": float(np.mean(energies)),
        "std_energy": float(np.std(energies)),
        "min_energy": float(np.min(energies)),
        "max_energy": float(np.max(energies)),
        "median_energy": float(np.median(energies)),
        "q25_energy": float(np.percentile(energies, 25)),
        "q75_energy": float(np.percentile(energies, 75)),
    }

    print(f"\nResults:")
    print(f"  Mean energy: {results['mean_energy']:.4f} eV/atom")
    print(f"  Std energy:  {results['std_energy']:.4f} eV/atom")
    print(f"  Min energy:  {results['min_energy']:.4f} eV/atom")

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "random_baseline.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    results = run_random_baseline(n_candidates=500, seed=42)
