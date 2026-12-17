"""Download Tox21, canonicalise, featurise and write random + scaffold splits.

Outputs
-------
data/processed/tox21.npz   X (uint8 fingerprints), Y (float32, NaN = missing), smiles, scaffolds
data/processed/tox21.csv   cleaned table (mol_id, smiles, 12 labels)
data/splits/{random,scaffold}_seed{k}.json
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from toxshift.config import (
    FP_BITS,
    FP_RADIUS,
    PROCESSED_DIR,
    SPLITS_DIR,
    TASKS,
)
from toxshift.data import label_matrix, load_tox21
from toxshift.features import morgan_fingerprints, murcko_scaffolds
from toxshift.splits import random_split, scaffold_overlap, scaffold_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--radius", type=int, default=FP_RADIUS)
    parser.add_argument("--n-bits", type=int, default=FP_BITS)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("prepare_data")

    df = load_tox21()
    smiles = df["smiles"].tolist()

    log.info("Computing Morgan fingerprints (radius=%d, bits=%d)", args.radius, args.n_bits)
    X = morgan_fingerprints(smiles, radius=args.radius, n_bits=args.n_bits)
    Y = label_matrix(df)
    scaffolds = murcko_scaffolds(smiles)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "tox21.csv", index=False)
    np.savez_compressed(
        PROCESSED_DIR / "tox21.npz",
        X=X,
        Y=Y,
        smiles=np.asarray(smiles, dtype=object),
        scaffolds=np.asarray(scaffolds, dtype=object),
        tasks=np.asarray(TASKS, dtype=object),
    )

    n_scaffolds = len(set(scaffolds))
    log.info("%d molecules, %d unique scaffolds", len(df), n_scaffolds)
    observed = ~np.isnan(Y)
    for k, t in enumerate(TASKS):
        pos = np.nanmean(Y[:, k])
        log.info("  %-14s observed=%5d  positives=%5.1f%%", t, observed[:, k].sum(), 100 * pos)

    for seed in args.seeds:
        rs = random_split(len(df), seed=seed)
        ss = scaffold_split(scaffolds, seed=seed)
        rs.save(SPLITS_DIR / f"random_seed{seed}.json")
        ss.save(SPLITS_DIR / f"scaffold_seed{seed}.json")
        log.info(
            "seed %d | random %s overlap=%.2f | scaffold %s overlap=%.2f",
            seed,
            rs.sizes(),
            scaffold_overlap(rs, scaffolds),
            ss.sizes(),
            scaffold_overlap(ss, scaffolds),
        )


if __name__ == "__main__":
    main()
