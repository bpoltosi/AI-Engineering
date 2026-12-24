"""Configurações compartilhadas do projeto."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "dataset" / "titanic.csv"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Pclass", "Sex"]
TARGET = "Survived"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASS_LABELS = ["Não sobreviveu", "Sobreviveu"]
