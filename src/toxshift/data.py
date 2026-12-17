"""Download and clean the TOX21 dataset"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import RAW_DIR, TASKS, TOX21_URL

log = logging.getLogger(__name__)

def download_tox21(raw_dir: Path = RAW_DIR, url: str = TOX21_URL) -> Path:
    """Download the Tox21 CSV (gzip) if it is not already cached. Returns the local path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "tox21.csv.gz"
    if not path.exists():
        log.info("Downloading Tox21 from %s", url)
        urllib.request.urlretrieve(url, path)
    return path

def canonical_smiles(smiles: str) -> str | None:
    """Return RDKit-canonical SMILES, or None if the string cannot be parsed."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)

def load_tox21(raw_dir: Path = RAW_DIR, *, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load Tox21 with canonical SMILES and masked (NAN) labels.
    
    Returns a DataFrame with columns ``mol_id``, ``smiles``, and one float column per task,
    where 1.0 = active, 0.0 = innactive and NaN = not measured.
    """
    RDLogger.DisableLog("rdApp")
    df = pd.read_csv(download_tox21(raw_dir))
    n_raw = len(df)

    df["smiles"] = df["smiles"].map(canonical_smiles)
    n_invalid = int(df["smiles"].isna().sum())
    df = df.dropna(subset=["smiles"])

    if drop_duplicates:
        # Merge rows that contain the same canonical molecule and keep any observed label.
        # Treating disagreeing labels as active if ever active is a conservative approach
        # for toxicity.
        before = len(df)
        agg = {t: "max" for t in TASKS} | {"mol_id": "first"}
        df = df.groupby("smiles", as_index=False, sort=False).agg(agg)
        n_dup = before - len(df)
    else:
        n_dup = 0

    df = df[["mol_id", "smiles", *TASKS]].reset_index(drop=True)
    df[TASKS] = df[TASKS].astype("float32")
    log.info(
        "Tox21: %d rows -> %d molecules (%d unparsable, %d duplicates merged)",
        n_raw,
        len(df),
        n_invalid,
        n_dup,
    )
    return df

def label_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the (N, n_tasks) float32 label matrix with NaN for missing labels."""
    return df[TASKS].to_numpy(dtype=np.float32)
