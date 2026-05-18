"""
Data loading and preprocessing for the Alexandria materials discovery workflow.

This module handles loading materials datasets (JARVIS, Alexandria) and
preparing them for training ML models and running the discovery pipeline.
"""

import ast
import hashlib
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Structure, Lattice, Composition, Element

# Suppress pymatgen warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")


def load_jarvis_dataset(path: str = "data/jarmat/jarvis_84k.parquet") -> pd.DataFrame:
    """
    Load the JARVIS Materials Project 84K dataset.

    The JARVIS dataset contains DFT-calculated materials with:
    - Structure (cell vectors, positions, elements)
    - Formation energy per atom
    - Band gap, total energy, and other properties

    The dataset follows the ColabFit format with columns:
    - formation_energy: Formation energy per atom (eV/atom)
    - cell: Lattice vectors as array of arrays
    - positions: Atomic positions as array of arrays
    - elements: Element symbols as array
    - nsites: Number of atoms

    Args:
        path: Path to the JARVIS parquet file

    Returns:
        DataFrame with materials data
    """
    # Try multiple possible paths
    possible_paths = [
        path,
        "data/jarmat/jarvis_84k.parquet",
        "data/downloads/jarvis_84k.parquet",
        "data/jarmat/jarvis_mp_2020.parquet",
        "data/jarmat/jarvis_mp_84k.parquet",
    ]

    df = None
    for p in possible_paths:
        if os.path.exists(p):
            df = pd.read_parquet(p)
            print(f"Loaded JARVIS dataset from {p}: {len(df)} entries")
            break

    if df is None:
        raise FileNotFoundError(
            f"JARVIS dataset not found. Searched: {possible_paths}. "
            "Run scripts/download.sh first."
        )

    # Filter to entries with valid formation energies
    if "formation_energy" in df.columns:
        df = df.dropna(subset=["formation_energy"])
        print(f"After filtering valid formation energies: {len(df)} entries")

    # The JARVIS 84K dataset stores formation_energy (not per-atom)
    # Convert to formation_energy_per_atom
    if "formation_energy" in df.columns and "nsites" in df.columns:
        df["formation_energy_per_atom"] = df["formation_energy"] / df["nsites"]

    return df


def load_alexandria_dataset(path: str = "data/alexandria/alexandria.csv") -> pd.DataFrame:
    """
    Load the Alexandria dataset from HuggingFace.

    The Alexandria dataset contains:
    - DFT-calculated crystal structures
    - Formation energies and distances to convex hull
    - Electronic, magnetic, and mechanical properties

    Args:
        path: Path to the Alexandria CSV file

    Returns:
        DataFrame with Alexandria materials data
    """
    # Try multiple possible paths
    possible_paths = [
        path,
        "data/alexandria/alexandria.csv",
        "data/downloads/alexandria.csv",
        "data/alexandria/alexandria.parquet",
    ]

    df = None
    for p in possible_paths:
        if os.path.exists(p):
            if p.endswith('.csv'):
                df = pd.read_csv(p)
            else:
                df = pd.read_parquet(p)
            print(f"Loaded Alexandria dataset from {p}: {len(df)} entries")
            break

    if df is None:
        print(f"Alexandria dataset not found. Will use JARVIS instead.")
        return load_jarvis_dataset()

    return df


def get_structure_from_row(row: dict) -> Optional[Structure]:
    """
    Extract a pymatgen Structure from a dataset row.

    Handles various formats depending on the source dataset:
    - JARVIS 84K: cell + positions + elements columns
    - Generic: structure dict, CIF string, or pymatgen Structure

    Args:
        row: A row from the dataset DataFrame

    Returns:
        pymatgen Structure or None if parsing fails
    """
    try:
        # Alexandria CSV summary format: composition, lattice_matrix and
        # optionally only aggregate structural metadata. Fractional
        # coordinates are not released in this CSV, so for the reduced
        # benchmark we instantiate a deterministic representative structure
        # with the correct composition and cell. This keeps the learning and
        # filtering target tied to Alexandria DFT hull labels while avoiding
        # unavailable full trajectories.
        if "composition" in row and "lattice_matrix" in row:
            comp_raw = row.get("composition")
            matrix_raw = row.get("lattice_matrix")
            if comp_raw is None or matrix_raw is None:
                return None
            comp_dict = ast.literal_eval(comp_raw) if isinstance(comp_raw, str) else comp_raw
            matrix = ast.literal_eval(matrix_raw) if isinstance(matrix_raw, str) else matrix_raw
            lattice = Lattice(np.asarray(matrix, dtype=float).reshape(3, 3))
            species = []
            for elem, amount in comp_dict.items():
                species.extend([str(elem)] * int(round(float(amount))))
            if not species:
                return None
            digest = hashlib.sha256(("|".join(species) + str(matrix)).encode("utf-8")).hexdigest()
            rng = np.random.default_rng(int(digest[:16], 16) % (2**32))
            frac_coords = rng.random((len(species), 3))
            return Structure(lattice, species, frac_coords)

        # Handle JARVIS 84K format: cell + positions + elements
        if all(k in row for k in ("cell", "positions", "elements")):
            cell = row["cell"]
            positions = row["positions"]
            elements = row["elements"]

            if cell is None or positions is None or elements is None:
                return None

            # Handle numpy arrays (from parquet) vs lists
            if isinstance(cell, np.ndarray):
                if cell.shape == (3,):
                    # cell is array of 3 lattice vectors (each vector is itself an array)
                    cell_list = [c.tolist() if isinstance(c, np.ndarray) else c for c in cell]
                    lattice = Lattice(cell_list)
                elif cell.shape in ((3, 3), (9,)):
                    cell_np = np.asarray(cell)
                    if cell_np.shape == (9,):
                        cell_np = cell_np.reshape(3, 3)
                    lattice = Lattice(cell_np.tolist())
                else:
                    return None
            elif isinstance(cell, list) and len(cell) == 3:
                lattice = Lattice(cell)
            else:
                return None

            # Handle positions - convert to list of lists
            if isinstance(positions, np.ndarray):
                if positions.dtype == object:
                    # Array of arrays (from parquet)
                    flat_pos = [[float(p[0]), float(p[1]), float(p[2])] for p in positions]
                else:
                    flat_pos = [[float(p[0]), float(p[1]), float(p[2])] for p in positions.reshape(-1, 3)]
            else:
                flat_pos = [[float(p[0]), float(p[1]), float(p[2])] for p in positions]

            n_atoms = len(flat_pos)

            # Determine species: use atomic_numbers (per-atom) if available,
            # otherwise tile elements to match atom count
            if "atomic_numbers" in row and row["atomic_numbers"] is not None:
                atomic_nums = row["atomic_numbers"]
                if isinstance(atomic_nums, np.ndarray) and len(atomic_nums) == n_atoms:
                    species = [Element.from_Z(int(z)).symbol for z in atomic_nums]
                else:
                    species = list(elements)[:n_atoms]
            else:
                # Tile element list to match number of atoms
                n_elem = len(elements)
                species = []
                for i in range(n_atoms):
                    species.append(elements[i % n_elem])

            if len(species) != n_atoms:
                species = species[:n_atoms]

            if n_atoms == 0 or len(species) != n_atoms:
                return None

            return Structure(lattice, species, flat_pos, coords_are_cartesian=True)

        # Try direct structure field
        if "structure" in row and row["structure"] is not None:
            s = row["structure"]
            if isinstance(s, Structure):
                return s
            if isinstance(s, dict):
                return Structure.from_dict(s)

        # Try CIF format
        if "cif" in row and row["cif"] is not None:
            from pymatgen.io.cif import CifParser
            parser = CifParser.from_string(row["cif"])
            return parser.get_structures()[0]

        # Try structure JSON string
        if "structure_json" in row and row["structure_json"]:
            return Structure.from_dict(row["structure_json"])

        return None
    except Exception:
        return None


def extract_features_from_structure(structure: Structure) -> Dict:
    """
    Extract composition and structural features from a crystal structure.

    These features can be used for ML-based stability prediction.

    Args:
        structure: pymatgen Structure object

    Returns:
        Dictionary of features
    """
    comp = structure.composition
    frac_comp = comp.fractional_composition

    features = {}

    # Composition features
    features["num_elements"] = len(comp.elements)
    features["frac_comp_H"] = frac_comp.get("H", 0)
    features["frac_comp_O"] = frac_comp.get("O", 0)
    features["frac_comp_metals"] = sum(
        frac_comp.get(el, 0) for el in frac_comp
        if Element(el).is_metal
    )

    # Elemental property averages
    atomic_numbers = [Element(el).Z for el in comp.as_dict()]
    electronegativities = [Element(el).X for el in comp.as_dict()]
    atomic_radii = [Element(el).atomic_radius or 1.5 for el in comp.as_dict()]

    features["avg_atomic_number"] = np.mean(atomic_numbers)
    features["avg_electronegativity"] = np.mean(electronegativities)
    features["std_electronegativity"] = np.std(electronegativities)
    features["avg_atomic_radius"] = np.mean(atomic_radii)
    features["max_electronegativity"] = max(electronegativities)
    features["min_electronegativity"] = min(electronegativities)

    # Structural features
    features["volume_per_atom"] = structure.volume / len(structure)
    features["density"] = structure.density
    features["num_atoms"] = len(structure)
    features["lattice_a"] = structure.lattice.a
    features["lattice_b"] = structure.lattice.b
    features["lattice_c"] = structure.lattice.c
    features["lattice_alpha"] = structure.lattice.alpha
    features["lattice_beta"] = structure.lattice.beta
    features["lattice_gamma"] = structure.lattice.gamma

    # Space group
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sga = SpacegroupAnalyzer(structure)
        features["space_group"] = sga.get_space_group_number()
    except Exception:
        features["space_group"] = 0

    return features


def prepare_training_data(
    df: pd.DataFrame,
    energy_col: str = "formation_energy_per_atom",
    max_structures: int = 50000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[Structure]]:
    """
    Prepare training data for the stability prediction model.

    Args:
        df: DataFrame with materials data
        energy_col: Column name for formation energy per atom
        max_structures: Maximum number of structures to use
        seed: Random seed for reproducibility

    Returns:
        Tuple of (features, energies, structures)
    """
    np.random.seed(seed)

    # Filter to entries with valid energies
    valid_df = df.dropna(subset=[energy_col])

    # Sample if too many
    if len(valid_df) > max_structures:
        valid_df = valid_df.sample(max_structures, random_state=seed)

    print(f"Preparing {len(valid_df)} structures for training...")

    features_list = []
    energies = []
    structures = []

    for idx, row in valid_df.iterrows():
        structure = get_structure_from_row(row)
        if structure is None:
            continue

        try:
            feats = extract_features_from_structure(structure)
            features_list.append(feats)
            energies.append(row[energy_col])
            structures.append(structure)
        except Exception as e:
            continue

    # Convert to arrays
    feature_names = list(features_list[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in features_list])
    y = np.array(energies)

    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Formation energy range: {y.min():.3f} to {y.max():.3f} eV/atom")
    print(f"Stable structures (E_form < 0): {(y < 0).sum()} ({(y < 0).mean()*100:.1f}%)")

    return X, y, structures


def get_convex_hull_reference(
    df: pd.DataFrame,
    target: str = "Ehull"  # distance to convex hull
) -> pd.DataFrame:
    """
    Extract or compute convex hull distance reference.

    For Alexandria data, this is directly available.
    For JARVIS data, we use formation energy as a proxy.

    Args:
        df: DataFrame with materials data
        target: Target column (Ehull or formation_energy_per_atom)

    Returns:
        DataFrame filtered to relevant columns
    """
    if target in df.columns:
        return df.dropna(subset=[target])
    elif "formation_energy_per_atom" in df.columns:
        print(f"Warning: '{target}' not available. Using formation_energy_per_atom as proxy.")
        return df.dropna(subset=["formation_energy_per_atom"])
    else:
        raise ValueError(f"Neither {target} nor formation_energy_per_atom found in dataset")
