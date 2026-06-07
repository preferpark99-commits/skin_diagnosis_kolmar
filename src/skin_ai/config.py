from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "manifest.csv"
DEFAULT_STATS = DEFAULT_OUTPUT_DIR / "statistics.json"
DEFAULT_CHECKPOINT = DEFAULT_MODEL_DIR / "skin_multitask.pt"

TARGET_COLUMNS = [
    "moisture_mean",
    "pore_count",
    "pigmentation_count",
    "wrinkle_mean",
    "acne_grade",
    "forehead_wrinkle_grade",
    "glabellus_wrinkle_grade",
    "l_perocular_wrinkle_grade",
    "r_perocular_wrinkle_grade",
]

ANGLE_NAME = {
    "F": "front",
    "L": "left",
    "R": "right",
}

