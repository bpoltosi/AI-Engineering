"""Construção, persistência e carregamento do pipeline de Regressão Logística."""

import os
import tempfile
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES, RANDOM_STATE


def build_model(random_state: int = RANDOM_STATE) -> Pipeline:
    """Cria um pipeline que prepara os dados e ajusta Regressão Logística."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=random_state),
            ),
        ]
    )


def _validate_trained_model(model) -> Pipeline:
    """Confere se o artefato contém um pipeline ajustado de Regressão Logística."""
    if not isinstance(model, Pipeline):
        raise ValueError("O arquivo não contém um Pipeline válido do scikit-learn.")

    classifier = model.named_steps.get("classifier")
    if not isinstance(classifier, LogisticRegression) or not hasattr(classifier, "coef_"):
        raise ValueError(
            "O arquivo contém um pipeline incompatível ou ainda não treinado."
        )

    return model


def save_model(model: Pipeline, path: str | Path = MODEL_PATH) -> Path:
    """Salva o pipeline treinado usando substituição atômica do arquivo."""
    _validate_trained_model(model)

    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=model_path.parent,
            prefix=".logistic-regression-",
            suffix=".joblib",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        joblib.dump(model, temporary_path)
        os.replace(temporary_path, model_path)
    except Exception:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise

    return model_path


def load_model(path: str | Path = MODEL_PATH) -> Pipeline:
    """Carrega o modelo salvo; nunca inicia treinamento automaticamente."""
    model_path = Path(path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modelo treinado não encontrado em: {model_path}\n"
            "Execute 'python -m src.train' uma vez para treinar e salvar o modelo."
        )

    try:
        model = joblib.load(model_path)
    except Exception as error:
        raise RuntimeError(
            f"Não foi possível carregar o modelo salvo em {model_path}. "
            "Treine novamente com 'python -m src.train --overwrite'."
        ) from error

    return _validate_trained_model(model)
