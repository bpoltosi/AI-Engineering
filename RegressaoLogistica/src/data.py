"""Carregamento, validação e divisão dos dados do Titanic."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATASET_PATH, FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def validate_dataset(data: pd.DataFrame) -> None:
    """Valida as colunas e a variável-alvo exigidas pelo projeto."""
    if data.empty:
        raise ValueError("O dataset está vazio.")

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Colunas obrigatórias ausentes no dataset: {missing}")

    target = pd.to_numeric(data[TARGET], errors="coerce")
    if target.isna().any():
        raise ValueError("A coluna Survived contém valores ausentes ou inválidos.")

    target_values = set(target.unique())
    if not target_values.issubset({0, 1}):
        raise ValueError("A coluna Survived deve conter somente 0 e 1.")

    if len(target_values) != 2:
        raise ValueError("O dataset precisa conter exemplos das duas classes: 0 e 1.")


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Carrega o CSV e valida sua estrutura sem modificar o arquivo original."""
    dataset_path = Path(path)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset não encontrado: {dataset_path}. "
            "Verifique se dataset/titanic.csv está presente no projeto."
        )

    data = pd.read_csv(dataset_path)
    validate_dataset(data)
    return data


def split_dataset(
    data: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Divide features e alvo mantendo a proporção das classes."""
    validate_dataset(data)

    if not 0 < test_size < 1:
        raise ValueError("test_size precisa estar entre 0 e 1.")

    features = data[FEATURES].copy()
    target = pd.to_numeric(data[TARGET], errors="raise").astype(int)

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
