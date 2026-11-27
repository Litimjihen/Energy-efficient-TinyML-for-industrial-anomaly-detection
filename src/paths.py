"""Project paths, resolved relative to the repository root.

Set the ``MIMII_ROOT`` environment variable to use another root directory
(e.g. if the dataset and features live on a different drive).
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("MIMII_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
FEATURES_DIR = ROOT / "features"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
