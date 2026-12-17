"""Random and Bemis-Murcko scaffold splits."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SPLIT_FRACTIONS


@dataclass(frozen=True)
class Split:
    name: str
    seed: int
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "seed": self.seed,
            "train": self.train.tolist(),
            "valid": self.valid.tolist(),
            "test": self.test.tolist(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Split:
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            name=d["name"],
            seed=int(d["seed"]),
            train=np.asarray(d["train"], dtype=np.int64),
            valid=np.asarray(d["valid"], dtype=np.int64),
            test=np.asarray(d["test"], dtype=np.int64),
        )

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "valid": len(self.valid), "test": len(self.test)}


def _check_fractions(fractions: Sequence[float]) -> None:
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must be three numbers summing to 1, got {fractions}")


def random_split(n: int, *, fractions: Sequence[float] = SPLIT_FRACTIONS, seed: int = 0) -> Split:
    """Uniform random split of ``n`` items into train/valid/test."""
    _check_fractions(fractions)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = round(fractions[0] * n)
    n_valid = round(fractions[1] * n)
    return Split(
        name="random",
        seed=seed,
        train=np.sort(perm[:n_train]),
        valid=np.sort(perm[n_train : n_train + n_valid]),
        test=np.sort(perm[n_train + n_valid :]),
    )


def scaffold_split(
    scaffolds: Sequence[str],
    *,
    fractions: Sequence[float] = SPLIT_FRACTIONS,
    seed: int = 0,
    balanced: bool = True,
) -> Split:
    """Group molecules by Bemis-Murcko scaffold so that no scaffold spans two subsets.

    ``balanced=True`` follows the Chemprop recipe: scaffold groups larger than half the
    validation/test size are placed first (so they land in train), the remaining groups are
    shuffled with ``seed``, and groups are assigned greedily to train, then valid, then test.
    ``balanced=False`` follows the deterministic DeepChem recipe (largest groups first), which
    pushes the rarest scaffolds into the test set and yields a harsher shift.
    """
    _check_fractions(fractions)
    n = len(scaffolds)
    n_train, n_valid = fractions[0] * n, fractions[1] * n
    n_test = n - n_train - n_valid

    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    index_sets = list(groups.values())

    if balanced:
        rng = np.random.default_rng(seed)
        big = [s for s in index_sets if len(s) > n_valid / 2 or len(s) > n_test / 2]
        small = [s for s in index_sets if not (len(s) > n_valid / 2 or len(s) > n_test / 2)]
        rng.shuffle(big)
        rng.shuffle(small)
        index_sets = big + small
    else:
        index_sets = sorted(index_sets, key=lambda s: (len(s), s[0]), reverse=True)

    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    for s in index_sets:
        if len(train) + len(s) <= n_train:
            train.extend(s)
        elif len(valid) + len(s) <= n_valid:
            valid.extend(s)
        else:
            test.extend(s)

    return Split(
        name="scaffold" if balanced else "scaffold_deterministic",
        seed=seed,
        train=np.sort(np.asarray(train, dtype=np.int64)),
        valid=np.sort(np.asarray(valid, dtype=np.int64)),
        test=np.sort(np.asarray(test, dtype=np.int64)),
    )


def scaffold_overlap(split: Split, scaffolds: Sequence[str]) -> float:
    """Fraction of test molecules whose scaffold also occurs in the training set.

    Zero for a valid scaffold split; a useful sanity check and shift-severity descriptor.
    """
    scaf = np.asarray(scaffolds, dtype=object)
    train_scaffolds = set(scaf[split.train])
    return float(np.mean([s in train_scaffolds for s in scaf[split.test]]))
