"""Load Matra-Genoa generated CIF candidates from the public archive."""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import List

from pymatgen.core import Structure
from pymatgen.io.cif import CifParser


DEFAULT_ARCHIVE = Path("data/downloads/MatraGenoa3M.tar.gz")


def _parse_cif(text: str) -> Structure:
    """Parse CIF text across pymatgen versions."""
    if hasattr(CifParser, "from_str"):
        parser = CifParser.from_str(text)
    else:
        parser = CifParser.from_string(text)
    structures = parser.parse_structures(primitive=False)
    if not structures:
        raise ValueError("CIF contained no parseable structures")
    return structures[0]


def load_matra_genoa_structures(
    archive_path: str | Path = DEFAULT_ARCHIVE,
    max_structures: int = 64,
    max_atoms: int = 80,
) -> List[Structure]:
    """
    Stream a small deterministic prefix of Matra-Genoa generated candidates.

    The archive contains millions of generated CIFs, so this loader avoids
    extracting the tarball and only parses as many structures as requested.
    """
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(
            f"Missing {archive_path}. Run scripts/download.sh on an internet-enabled node."
        )

    structures: List[Structure] = []
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".cif"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            try:
                text = handle.read().decode("utf-8", errors="replace")
                structure = _parse_cif(text)
            except Exception:
                continue
            if len(structure) > max_atoms:
                continue
            structures.append(structure)
            if len(structures) >= max_structures:
                break
    if not structures:
        raise RuntimeError(f"No parseable CIF structures found in {archive_path}")
    return structures
