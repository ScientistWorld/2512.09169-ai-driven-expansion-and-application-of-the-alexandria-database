"""ALIGNN input graphs: atomistic graph + bond-angle line graph.

Follows the graph construction of ALIGNN (Choudhary & DeCost, npj Comput.
Mater. 7, 185 (2021); jarvis-tools `Graph.atom_dgl_multigraph`):

* atomistic graph: for every atom the 12 nearest neighbours (all neighbours
  tied with the 12th are kept) within an 8 Å cutoff; the cutoff is enlarged
  when an atom has fewer than 12 neighbours. Edges are made undirected (both
  directions present once), carrying the bond vector r_ij;
* line graph: one node per directed bond; bond (i->j) is connected to every
  bond (j->k) leaving its end atom (DGL `line_graph`, backtracking allowed).
  The line-graph edge feature is the cosine of the bond angle at j between
  -r_ij and r_jk; it is computed on the fly from the bond vectors.

Graphs of a whole dataset are stored as one compressed-sparse-row bundle
(`GraphBundle`) and cached on disk.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CUTOFF = 8.0
MAX_NEIGHBORS = 12


def _knn_edges(structure, cutoff: float = CUTOFF, max_neighbors: int = MAX_NEIGHBORS):
    lattice = structure.lattice
    n = len(structure)
    for _ in range(8):
        centers, points, images, dists = structure.get_neighbor_list(cutoff)
        counts = np.bincount(centers, minlength=n) if len(centers) else np.zeros(n, int)
        if counts.min() >= max_neighbors:
            break
        cutoff = max(lattice.abc) if cutoff < max(lattice.abc) else 2.0 * cutoff
    else:
        raise RuntimeError("could not find enough neighbours")
    order = np.lexsort((dists, centers))
    centers, points, images, dists = centers[order], points[order], images[order], dists[order]
    first = np.searchsorted(centers, np.arange(n))
    kth = dists[first + max_neighbors - 1]
    keep = dists <= kth[centers] + 1e-6
    c = centers[keep].astype(np.int64)
    p = points[keep].astype(np.int64)
    img = np.rint(images[keep]).astype(np.int64)
    # undirected: (i, j, image) and (j, i, -image), each kept once
    key = np.concatenate(
        [np.column_stack([c, p, img]), np.column_stack([p, c, -img])], axis=0
    )
    key = np.unique(key, axis=0)
    src, dst, im = key[:, 0], key[:, 1], key[:, 2:]
    frac = structure.frac_coords
    vec = (frac[dst] + im - frac[src]) @ lattice.matrix
    return src, dst, vec


def _line_graph(src: np.ndarray, dst: np.ndarray, n_atoms: int):
    order = np.argsort(src, kind="stable")
    out_deg = np.bincount(src, minlength=n_atoms)
    out_start = np.concatenate([[0], np.cumsum(out_deg)[:-1]])
    counts = out_deg[dst]
    e1 = np.repeat(np.arange(len(src)), counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    e2 = order[out_start[dst[e1]] + offsets]
    return e1, e2


def build_graph(candidate: dict) -> tuple:
    """Graph arrays for one compact structure {lattice, species, frac_coords}."""
    from pymatgen.core import Element, Lattice, Structure

    structure = Structure(
        Lattice(candidate["lattice"]), candidate["species"], candidate["frac_coords"]
    )
    src, dst, vec = _knn_edges(structure)
    e1, e2 = _line_graph(src, dst, len(structure))
    z = np.array([Element(s).Z for s in candidate["species"]], dtype=np.int16)
    return (
        z,
        src.astype(np.int32),
        dst.astype(np.int32),
        vec.astype(np.float32),
        e1.astype(np.int32),
        e2.astype(np.int32),
    )


@dataclass
class GraphBundle:
    """CSR bundle of many graphs (indices are local to each structure)."""

    n_atoms: np.ndarray
    n_edges: np.ndarray
    n_angles: np.ndarray
    z: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_vec: np.ndarray
    angle_e1: np.ndarray
    angle_e2: np.ndarray

    def __len__(self) -> int:
        return len(self.n_atoms)

    def save(self, path: Path) -> None:
        tmp = Path(str(path) + ".tmp.npz")
        np.savez(tmp, **self.__dict__)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "GraphBundle":
        with np.load(path) as data:
            return cls(**{k: data[k] for k in cls.__dataclass_fields__})


def _bundle(graphs: list[tuple]) -> GraphBundle:
    return GraphBundle(
        n_atoms=np.array([len(g[0]) for g in graphs], dtype=np.int64),
        n_edges=np.array([len(g[1]) for g in graphs], dtype=np.int64),
        n_angles=np.array([len(g[4]) for g in graphs], dtype=np.int64),
        z=np.concatenate([g[0] for g in graphs]),
        edge_src=np.concatenate([g[1] for g in graphs]),
        edge_dst=np.concatenate([g[2] for g in graphs]),
        edge_vec=np.concatenate([g[3] for g in graphs]),
        angle_e1=np.concatenate([g[4] for g in graphs]),
        angle_e2=np.concatenate([g[5] for g in graphs]),
    )


def build_bundle(candidates: list[dict], cache_path: str | Path | None = None,
                 workers: int | None = None) -> GraphBundle:
    """Build (or load from `cache_path`) the graphs of `candidates`, in order."""
    if cache_path is not None and Path(cache_path).exists():
        bundle = GraphBundle.load(Path(cache_path))
        if len(bundle) == len(candidates):
            return bundle
    workers = workers or max(1, len(os.sched_getaffinity(0)))
    start = time.time()
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            graphs = list(pool.imap(build_graph, candidates, chunksize=128))
    else:
        graphs = [build_graph(c) for c in candidates]
    bundle = _bundle(graphs)
    print(
        f"  built {len(bundle)} graphs in {time.time() - start:.0f}s "
        f"({int(bundle.n_edges.sum())} bonds, {int(bundle.n_angles.sum())} angles)",
        flush=True,
    )
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        bundle.save(Path(cache_path))
    return bundle
