"""Configurações compartilhadas do DeepLearningIntro."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "pets_classifier.pkl"
REPORTS_DIR = PROJECT_DIR / "reports"

CLASS_NAMES = ("cat", "dog")
IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 8
NUM_WORKERS = 0  # Configuração conservadora e estável no Windows.
DEFAULT_REVIEW_THRESHOLD = 0.60
RANDOM_SEED = 42
