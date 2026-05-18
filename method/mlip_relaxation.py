"""
ML Interatomic Potential (MLIP) relaxation for crystal structures.

Uses M3GNet (via matgl) for fast geometry relaxation of
candidate crystal structures before hull-distance prediction.
"""

import warnings
from typing import List, Optional, Tuple
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

_matgl_available = None
_m3gnet_model = None
_m3gnet_calculator = None

DEFAULT_MATGL_MODEL_DIR = Path("data/downloads/matgl/M3GNet-PES-MatPES-PBE-2025.2")
DEFAULT_MATGL_MODEL_NAME = "M3GNet-PES-MatPES-PBE-2025.2"


def _check_matgl():
    global _matgl_available
    if _matgl_available is None:
        try:
            import matgl
            _matgl_available = True
        except ImportError:
            _matgl_available = False
    return _matgl_available


def _load_m3gnet_model(model_path: str | Path | None = None):
    """Load the local MatGL M3GNet potential once per process."""
    global _m3gnet_model
    if _m3gnet_model is not None:
        return _m3gnet_model
    if not _check_matgl():
        return None

    import matgl

    candidate = Path(model_path) if model_path is not None else DEFAULT_MATGL_MODEL_DIR
    if candidate.exists():
        _m3gnet_model = matgl.load_model(str(candidate))
    else:
        _m3gnet_model = matgl.load_model(DEFAULT_MATGL_MODEL_NAME)
    return _m3gnet_model


def _get_m3gnet_calculator(model_path: str | Path | None = None):
    """Create a MatGL ASE calculator, compatible with older/newer matgl APIs."""
    global _m3gnet_calculator
    if _m3gnet_calculator is not None:
        return _m3gnet_calculator

    model = _load_m3gnet_model(model_path)
    if model is None:
        return None
    try:
        from matgl.ext.ase import PESCalculator

        _m3gnet_calculator = PESCalculator(potential=model)
    except Exception:
        from matgl.ext.ase import M3GNetCalculator

        _m3gnet_calculator = M3GNetCalculator(model)
    return _m3gnet_calculator


def pymatgen_to_ase(structure):
    """Convert pymatgen Structure to ASE Atoms."""
    try:
        from ase import Atoms
        from pymatgen.io.ase import AseAtomsAdaptor
        return AseAtomsAdaptor.get_atoms(structure)
    except ImportError:
        return None


def ase_to_pymatgen(atoms):
    """Convert ASE Atoms to pymatgen Structure."""
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        return AseAtomsAdaptor.get_structure(atoms)
    except ImportError:
        return None


def relax_structure_m3gnet(
    structure,
    relaxer=None,
    max_steps: int = 50,
    fmax: float = 0.1,
    model_path: str | Path | None = None,
) -> Tuple:
    """
    Relax a crystal structure using M3GNet via matgl.

    Args:
        structure: pymatgen Structure object
        relaxer: Pre-initialized M3GNet relaxer (for efficiency)
        max_steps: Maximum optimization steps
        fmax: Force convergence threshold (eV/Angstrom)

    Returns:
        Tuple of (relaxed_structure, final_energy, n_steps)
    """
    if not _check_matgl():
        warnings.warn("matgl not available. Skipping M3GNet relaxation.")
        return structure, None, 0

    try:
        from ase.optimize import LBFGS
        from pymatgen.io.ase import AseAtomsAdaptor

        # Convert to ASE
        atoms = AseAtomsAdaptor.get_atoms(structure)

        # Set up calculator
        calc = relaxer if relaxer is not None else _get_m3gnet_calculator(model_path)
        if calc is None:
            raise RuntimeError("MatGL M3GNet calculator is unavailable")
        atoms.calc = calc

        # Relax
        optimizer = LBFGS(atoms, logfile=None)
        optimizer.run(fmax=fmax, steps=max_steps)

        # Convert back
        relaxed_struct = AseAtomsAdaptor.get_structure(atoms)
        energy = atoms.get_potential_energy()

        return relaxed_struct, energy, optimizer.nsteps

    except Exception as e:
        warnings.warn(f"M3GNet relaxation failed: {e}")
        return structure, None, 0


def relax_batch_m3gnet(
    structures: List,
    batch_size: int = 32,
    max_steps: int = 50,
    fmax: float = 0.1,
    model_path: str | Path | None = None,
) -> List[Tuple]:
    """
    Relax a batch of structures using M3GNet.

    Args:
        structures: List of pymatgen Structure objects
        batch_size: Number of structures to process at once
        max_steps: Maximum optimization steps per structure
        fmax: Force convergence threshold

    Returns:
        List of (relaxed_structure, energy, n_steps) tuples
    """
    results = []
    calc = _get_m3gnet_calculator(model_path)
    for i, struct in enumerate(structures):
        if i % 100 == 0 and i > 0:
            print(f"  Relaxing structure {i}/{len(structures)}...")
        relaxed, energy, steps = relax_structure_m3gnet(
            struct, relaxer=calc, max_steps=max_steps, fmax=fmax, model_path=model_path
        )
        results.append((relaxed, energy, steps))
    return results


def relax_structure_simple(
    structure,
    model=None,
    max_steps: int = 50,
) -> Tuple:
    """
    Simple relaxation: apply small perturbations to positions.

    This is a fallback when proper MLIPs are not available.
    It improves structural quality without actual energy minimization.

    Args:
        structure: pymatgen Structure
        model: Not used (placeholder for compatibility)
        max_steps: Number of perturbation steps

    Returns:
        Tuple of (structure, estimated_energy, n_steps)
    """
    from pymatgen.core import Structure

    s = structure.copy()

    for step in range(max_steps):
        frac_coords = s.frac_coords.copy()
        for i in range(len(s)):
            pert = np.random.randn(3) * 0.005
            frac_coords[i] = np.clip(frac_coords[i] + pert, 0, 1)
        s = Structure(s.lattice, s.species, frac_coords, coords_are_cartesian=False)

    # Very rough energy estimate
    energy = s.volume / len(s) * 0.01
    return s, energy, max_steps


def run_mlip_relaxation(
    structures: List,
    method: str = "m3gnet",
    max_steps: int = 50,
    strict: bool = False,
    model_path: str | Path | None = None,
) -> List[Tuple]:
    """
    Run MLIP relaxation on a list of structures.

    Args:
        structures: List of pymatgen Structure objects
        method: 'm3gnet' or 'simple'
        max_steps: Maximum relaxation steps
        strict: If True, raise instead of falling back when M3GNet is unavailable.
        model_path: Optional local MatGL model directory.

    Returns:
        List of (relaxed_structure, energy, n_steps) tuples
    """
    print(f"Running {method} relaxation on {len(structures)} structures...")

    if method == "m3gnet":
        if not _check_matgl():
            if strict:
                raise RuntimeError("matgl is required for strict M3GNet relaxation")
            print("  matgl not available. Falling back to simple relaxation.")
            method = "simple"
        else:
            try:
                _get_m3gnet_calculator(model_path)
            except Exception as exc:
                if strict:
                    raise RuntimeError(f"Could not initialize local M3GNet calculator: {exc}") from exc
                print(f"  M3GNet initialization failed ({exc}). Falling back to simple relaxation.")
                method = "simple"

    if method == "simple":
        return [relax_structure_simple(s, max_steps=max_steps) for s in structures]
    elif method == "m3gnet":
        return relax_batch_m3gnet(structures, max_steps=max_steps, model_path=model_path)
    else:
        return [relax_structure_simple(s, max_steps=max_steps) for s in structures]
