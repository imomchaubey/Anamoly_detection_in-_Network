"""Central configuration: filesystem paths, dataset names and hyperparameters.

Datasets are resolved from (in order):
  1. ``$ANOMALY_DATA_DIR`` (if set)
  2. ``<repo>/data``
  3. ``<repo>/../dataset``  (sibling folder used during local development)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

_env_dir = os.getenv("ANOMALY_DATA_DIR")
DATA_SEARCH_DIRS: list[Path] = [
    *([Path(_env_dir)] if _env_dir else []),
    DATA_DIR,
    ROOT_DIR.parent / "dataset",
]

UNSW_TRAIN_FILE = "UNSW_NB15_training-set.csv"
UNSW_TEST_FILE = "UNSW_NB15_testing-set.csv"
CIC_FILES = (
    "DoS-Wednesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.csv",
)

MODEL_PATH = ARTIFACTS_DIR / "hybrid_model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# Kaggle dataset handles used by ``src/download_data.py``
KAGGLE_UNSW = "mrwellsdavid/unsw-nb15"
KAGGLE_CIC = "dhoogla/cicids2017"


def find_data_file(*names: str) -> Optional[Path]:
    """Return the first existing file matching any of ``names`` in the search dirs."""
    for directory in DATA_SEARCH_DIRS:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
TARGET_COL = "label"
# Dropped to prevent leakage: ``id`` is a row index, ``attack_cat`` encodes the label.
DROP_COLS = ["id", "attack_cat"]
CATEGORICAL_COLS = ["proto", "service", "state"]

# --------------------------------------------------------------------------- #
# Hyperparameters
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
VALIDATION_SIZE = 0.2          # carved out of the training set for threshold tuning
OHE_MIN_FREQUENCY = 0.005      # rare protocols/services are pooled as "infrequent"

N_CLUSTERS = 5
KMEANS_PARAMS = dict(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)

IFOREST_PARAMS = dict(
    n_estimators=200,
    max_samples="auto",
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

USE_SMOTE = True
SMOTE_PARAMS = dict(random_state=RANDOM_STATE)

PLOT_DPI = 300
PLOT_SAMPLE_SIZE = 20_000      # subsample for PCA / KDE plots
