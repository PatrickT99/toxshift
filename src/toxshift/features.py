"""Molecular featurisation: Morgan fingerprints, Murcko scaffolds, Tanimoto similarity"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from .config import FP_BITS, FP_RADIUS


def morgan_fingerprints(
    smiles: Sequence[str],
    *,
    radius: int = FP_RADIUS,
    n_bits: int = FP_BITS,
    counts: bool = False,
) -> np.ndarray:
    """Compute Morgan (ECFP-style) fingerprints for a sequence of SMILES.

    Returns a ``uint8`` array of shape ``(N, n_bits)``. With ``counts=True`` entries are
    clipped feature counts rather than binary presence bits.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Unparsable SMILES at index {i}: {s!r}")
        if counts:
            fp = gen.GetCountFingerprintAsNumPy(mol)
            out[i] = np.minimum(fp, 255)
        else:
            out[i] = gen.GetFingerprintAsNumPy(mol)
    return out

def murcko_scaffold(smiles: str, *, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES (ring systems + linkers, side chains removed).

    Acyclic molecules have an empty scaffold; they are returned as ``""`` and will be
    grouped together by the scaffold splitter.
    """
    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=include_chirality)

def murcko_scaffolds(smiles: Sequence[str]) -> list[str]:
    return [murcko_scaffold(s) for s in smiles]

def tanimoto_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity between binary fingerprint matrices ``a`` (N, D) and
    ``b`` (M, D). Returns an ``(N, M)`` float32 array."""
    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)
    inter = a @ b.T
    na = a.sum(axis=1, keepdims=True)
    nb = b.sum(axis=1, keepdims=True).T
    union = na + nb - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim.astype(np.float32)

def nearest_train_similarity(
    query: np.ndarray, train: np.ndarray, *, k: int = 1, chunk: int = 1024
) -> np.ndarray:
    """Mean Tanimoto similarity of each query fingerprint to its ``k`` nearest training
    fingerprints. When ``k=1`` gives the classic nearest-neighbour applicability-domain score."""
    out = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), chunk):
        sim = tanimoto_matrix(query[start : start + chunk], train)
        if k == 1:
            out[start : start + chunk] = sim.max(axis=1)
        else:
            top = np.partition(sim, -k, axis=1)[:, -k:]
            out[start : start + chunk] = top.mean(axis=1)
    return out
