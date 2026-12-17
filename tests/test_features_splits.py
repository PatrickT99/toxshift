import numpy as np
import pytest

from toxshift.features import (
    morgan_fingerprints,
    murcko_scaffolds,
    nearest_train_similarity,
    tanimoto_matrix,
)
from toxshift.splits import random_split, scaffold_overlap, scaffold_split

SMILES = [
    "c1ccccc1",  # benzene
    "Cc1ccccc1",  # toluene (same scaffold as benzene)
    "CCO",  # ethanol (acyclic -> empty scaffold)
    "CC(C)O",  # isopropanol (acyclic)
    "c1ccncc1",  # pyridine
    "Cc1ccncc1",  # methylpyridine
    "C1CCCCC1",  # cyclohexane
    "CC1CCCCC1",  # methylcyclohexane
    "c1ccc2ccccc2c1",  # naphthalene
    "Cc1ccc2ccccc2c1",  # methylnaphthalene
]


def test_random_split_partitions_indices():
    s = random_split(100, seed=3)
    all_idx = np.concatenate([s.train, s.valid, s.test])
    assert sorted(all_idx.tolist()) == list(range(100))
    assert s.sizes() == {"train": 80, "valid": 10, "test": 10}


def test_random_split_is_seeded():
    assert np.array_equal(random_split(50, seed=1).test, random_split(50, seed=1).test)
    assert not np.array_equal(random_split(50, seed=1).test, random_split(50, seed=2).test)


@pytest.mark.parametrize("balanced", [True, False])
def test_scaffold_split_has_no_scaffold_leakage(balanced):
    scaffolds = murcko_scaffolds(SMILES)
    s = scaffold_split(scaffolds, fractions=(0.6, 0.2, 0.2), seed=0, balanced=balanced)
    all_idx = np.concatenate([s.train, s.valid, s.test])
    assert sorted(all_idx.tolist()) == list(range(len(SMILES)))
    assert scaffold_overlap(s, scaffolds) == 0.0
    # molecules sharing a scaffold must land in the same subset
    for subset in (s.train, s.valid, s.test):
        for i in subset:
            same = [j for j, sc in enumerate(scaffolds) if sc == scaffolds[i]]
            assert set(same) <= set(subset.tolist())


def test_fingerprints_shape_and_binary():
    X = morgan_fingerprints(SMILES, n_bits=512)
    assert X.shape == (len(SMILES), 512)
    assert X.dtype == np.uint8
    assert set(np.unique(X)) <= {0, 1}


def test_tanimoto_matches_definition():
    X = morgan_fingerprints(SMILES[:4], n_bits=512).astype(bool)
    sim = tanimoto_matrix(X, X)
    assert np.allclose(np.diag(sim), 1.0)
    inter = np.sum(X[0] & X[1])
    union = np.sum(X[0] | X[1])
    assert np.isclose(sim[0, 1], inter / union)


def test_nearest_train_similarity_is_one_for_training_molecules():
    X = morgan_fingerprints(SMILES, n_bits=512)
    assert np.allclose(nearest_train_similarity(X[:3], X), 1.0)
