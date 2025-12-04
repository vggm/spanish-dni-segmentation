# src/core/config.py
from pathlib import Path

FILE_DIR = Path(__file__).resolve().parent

# .parent -> src/
# .parent.parent -> proyecto/ (La raíz)
ROOT_DIR = FILE_DIR.parent.parent

DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATA_FOR_TRAINING = DATA_DIR / "data_for_training"
YOLO_DATASET = DATA_DIR / "yolo_dataset"
