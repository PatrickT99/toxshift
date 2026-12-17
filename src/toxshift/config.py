"""Project-wide constants and paths"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

TOX21_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"

NR_TASKS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
]
SR_TASKS = [
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
]
TASKS = NR_TASKS + SR_TASKS

TASK_GROUP = {t: "NR" for t in NR_TASKS} | {t: "SR" for t in SR_TASKS}

# Default featurisation
FP_RADIUS = 2  # ECFP4
FP_BITS = 2048

# Default split fractions (train, valid, test)
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)

