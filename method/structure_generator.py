"""
Structure generation for materials discovery.

Generates candidate crystal structures for the discovery pipeline.
Supports multiple generation strategies:
1. Prototype-based enumeration
2. Random composition generation
3. Chemical substitution from known stable structures
4. Pyxtal-based random generation
"""

import random
import warnings
from pathlib import Path
from typing import List, Optional, Dict, Callable

import numpy as np
from pymatgen.core import Structure, Composition, Lattice, Element
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.transformations.standard_transformations import (
    SubstitutionTransformation,
)
from pymatgen.transformations.site_transformations import (
    RemoveSitesTransformation,
)
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")

# Common elements for materials discovery (periodic table elements)
COMMON_ELEMENTS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]

# Metal elements for common materials
METAL_ELEMENTS = [
    "Li", "Na", "K", "Rb", "Cs",
    "Be", "Mg", "Ca", "Sr", "Ba",
    "Sc", "Y", "Ti", "Zr", "Hf",
    "V", "Nb", "Ta",
    "Cr", "Mo", "W",
    "Mn", "Tc", "Re",
    "Fe", "Ru", "Os",
    "Co", "Rh", "Ir",
    "Ni", "Pd", "Pt",
    "Cu", "Ag", "Au",
    "Zn", "Cd", "Hg",
    "Al", "Ga", "In", "Sn",
    "Si", "Ge", "Pb",
    "P", "As", "Sb", "Bi",
    "La", "Ce", "Nd",
]

# Non-metal elements
NONMETAL_ELEMENTS = ["H", "B", "C", "N", "O", "F", "S", "Se"]


def generate_random_compositions(
    n: int = 1000,
    max_atoms: int = 20,
    max_elements: int = 4,
    metal_ratio: float = 0.5,
    seed: int = 42,
    min_stable_prob: float = 0.0,
) -> List[Composition]:
    """
    Generate random chemical compositions.

    Generates compositions with 1 to max_elements elements,
    with a configurable ratio of metals to nonmetals.

    Args:
        n: Number of compositions to generate
        max_atoms: Maximum number of atoms per formula unit
        max_elements: Maximum number of distinct elements
        metal_ratio: Target fraction of metal elements
        seed: Random seed
        min_stable_prob: Ignored (for API compatibility)

    Returns:
        List of Composition objects
    """
    random.seed(seed)
    np.random.seed(seed)

    compositions = []
    compositions_set = set()

    for _ in range(n * 3):  # Generate more to account for duplicates
        if len(compositions) >= n:
            break

        n_elems = random.randint(1, max_elements)

        # Choose elements
        metals = random.sample(
            [e for e in METAL_ELEMENTS if Element(e).Z <= 88],
            min(n_elems, len(METAL_ELEMENTS))
        )
        nonmetals = random.sample(NONMETAL_ELEMENTS, min(random.randint(1, 3), len(NONMETAL_ELEMENTS)))

        # Mix metals and nonmetals
        if random.random() < metal_ratio:
            elems = metals + random.sample(nonmetals, min(len(nonmetals), random.randint(1, 3)))
        else:
            elems = random.sample(metals, min(len(metals), n_elems))

        elems = list(set(elems))[:n_elems]
        if len(elems) < 1:
            continue

        # Generate stoichiometry
        if len(elems) == 1:
            stoich = {elems[0]: random.randint(1, max_atoms)}
        else:
            stoich = {e: random.randint(1, 6) for e in elems}

        try:
            comp = Composition(stoich)
            comp_str = comp.as_dict()
            if str(comp_str) not in compositions_set:
                compositions_set.add(str(comp_str))
                compositions.append(comp)
        except Exception:
            continue

    print(f"Generated {len(compositions)} unique compositions")
    return compositions


def composition_to_structure_random_lattice(
    composition: Composition,
    volume_per_atom: float = 20.0,  # Increased from 15 for more realistic volumes
    seed: int = None,
) -> Optional[Structure]:
    """
    Convert a composition to a random crystal structure.

    Creates a simple random lattice with the given composition.
    This is a fast, crude approach for generating candidate structures.

    Args:
        composition: Target composition
        volume_per_atom: Estimated volume per atom (Angstrom^3)
        seed: Random seed

    Returns:
        Structure or None if generation fails
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    try:
        n_atoms = composition.num_atoms
        if n_atoms == 0:
            return None

        # Estimate lattice constant for a reasonable volume per atom
        a = (volume_per_atom * n_atoms) ** (1/3)

        lattice = Lattice.orthorhombic(a, a * 0.9, a * 1.1)

        # Place atoms at random positions (fractional coordinates)
        frac_coords = []
        species = []

        # Generate fractional coordinates that are reasonably spread out
        for i in range(n_atoms):
            frac_coords.append([
                np.random.uniform(0, 1),
                np.random.uniform(0, 1),
                np.random.uniform(0, 1),
            ])

        # Assign species based on composition
        elems = list(composition.as_dict().keys())
        amounts = list(composition.as_dict().values())

        for i, (elem, amt) in enumerate(zip(elems, amounts)):
            # Assign amt atoms of this element
            atom_list = [Element(elem).symbol] * int(amt)
            species.extend(atom_list)

        # Trim if too many
        species = species[:n_atoms]
        frac_coords = frac_coords[:n_atoms]

        # Create structure with fractional coordinates (pymatgen default)
        struct = Structure(lattice, species, frac_coords)

        return struct

    except Exception as e:
        # Print exception for debugging
        import sys
        print(f"Structure generation failed: {e}", file=sys.stderr)
        return None


def generate_candidate_structures(
    n: int = 1000,
    generation_method: str = "random",
    compositions: List[Composition] = None,
    seed: int = 42,
) -> List[Structure]:
    """
    Generate candidate crystal structures for the discovery pipeline.

    Args:
        n: Number of structures to generate
        generation_method: 'random' or 'from_compositions'
        compositions: Pre-generated compositions (for 'from_compositions' method)
        seed: Random seed

    Returns:
        List of Structure objects
    """
    structures = []
    random.seed(seed)
    np.random.seed(seed)

    if generation_method == "random":
        comps = generate_random_compositions(n=n, seed=seed)
        for i, comp in enumerate(comps):
            s = composition_to_structure_random_lattice(comp, seed=seed + i)
            if s is not None:
                structures.append(s)

    elif generation_method == "from_compositions" and compositions:
        for i, comp in enumerate(compositions[:n]):
            s = composition_to_structure_random_lattice(comp, seed=seed + i)
            if s is not None:
                structures.append(s)

    print(f"Generated {len(structures)} candidate structures")
    return structures


def chemical_substitution_from_stable(
    seed_structures: List[Structure],
    n_substitutions: int = 10,
    seed: int = 42,
) -> List[Structure]:
    """
    Perform chemical substitution on known stable structures.

    This is the baseline approach from Wang et al. (2021) that the paper
    compares against. It substitutes elements with chemically similar ones.

    Args:
        seed_structures: List of known stable structures to start from
        n_substitutions: Number of substitutions per structure
        seed: Random seed

    Returns:
        List of substituted structures
    """
    random.seed(seed)

    # Chemical similarity groups (elements that can substitute for each other)
    SIMILARITY_GROUPS = [
        # Alkali metals
        ["Li", "Na", "K", "Rb", "Cs"],
        # Alkaline earth metals
        ["Be", "Mg", "Ca", "Sr", "Ba"],
        # Transition metals 3d
        ["Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"],
        # Transition metals 4d
        ["Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"],
        # Transition metals 5d
        ["La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"],
        # P-block metals
        ["Al", "Ga", "In", "Sn", "Sb", "Bi"],
        # Chalcogens
        ["O", "S", "Se", "Te"],
        # Halogens
        ["F", "Cl", "Br", "I"],
        # Tetrels
        ["C", "Si", "Ge", "Sn", "Pb"],
    ]

    def get_similar_elements(element: str) -> List[str]:
        """Get chemically similar elements."""
        for group in SIMILARITY_GROUPS:
            if element in group:
                return group
        return [element]

    substituted = []
    for structure in seed_structures:
        for _ in range(n_substitutions):
            try:
                # Pick a random site
                site_idx = random.randint(0, len(structure) - 1)
                original_elem = structure[site_idx].specie.symbol

                # Pick a similar element
                similar = get_similar_elements(original_elem)
                new_elem = random.choice(similar)

                if new_elem == original_elem:
                    continue

                # Apply substitution
                s = structure.copy()
                s.replace(site_idx, Element(new_elem))
                substituted.append(s)

            except Exception:
                continue

    print(f"Generated {len(substituted)} structures via chemical substitution")
    return substituted


def filter_valid_compositions(structures: List[Structure]) -> List[Structure]:
    """
    Filter structures to remove obviously invalid ones.

    Args:
        structures: List of structures to filter

    Returns:
        Filtered list
    """
    valid = []
    invalid_reasons = {}
    for s in structures:
        try:
            # Check basic validity (Structure uses len() not num_atoms)
            n = len(s) if hasattr(s, '__len__') else getattr(s, 'num_atoms', 0)
            if n == 0:
                invalid_reasons["zero_atoms"] = invalid_reasons.get("zero_atoms", 0) + 1
                continue
            vol = s.volume
            if vol <= 0:
                invalid_reasons["zero_volume"] = invalid_reasons.get("zero_volume", 0) + 1
                continue
            if vol > 10000:
                invalid_reasons["large_volume"] = invalid_reasons.get("large_volume", 0) + 1
                continue
            if any(e.Z > 92 for e in s.composition.elements):
                invalid_reasons["transuranic"] = invalid_reasons.get("transuranic", 0) + 1
                continue
            valid.append(s)
        except Exception as e:
            import sys
            invalid_reasons[f"exception_{type(e).__name__}"] = invalid_reasons.get(f"exception_{type(e).__name__}", 0) + 1
            if invalid_reasons.get(f"exception_{type(e).__name__}", 0) <= 3:
                print(f"  First few exceptions: {e}", file=sys.stderr)
            continue

    if invalid_reasons:
        print(f"  Filtered out: {invalid_reasons}")
    print(f"Filtered {len(structures)} -> {len(valid)} valid structures")
    return valid
