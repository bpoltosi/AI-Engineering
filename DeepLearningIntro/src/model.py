"""Carregamento do modelo exportado; este módulo nunca inicia treinamento."""
from pathlib import Path

from src.config import CLASS_NAMES, MODEL_PATH


def get_class_names(learner):
    """Obtém e valida as duas classes presentes no modelo exportado."""
    names = [str(label).casefold() for label in learner.dls.vocab]
    if len(names) != 2 or set(names) != set(CLASS_NAMES):
        raise ValueError(
            "O modelo carregado não possui exatamente as classes 'cat' e 'dog'. "
            f"Classes encontradas: {names}"
        )
    return names


def load_model(model_path=MODEL_PATH):
    """Carrega uma única vez o learner salvo, sempre em CPU."""
    model_file = Path(model_path).expanduser()
    if not model_file.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado: {model_file}\n"
            "Treine explicitamente com: python -m src.train"
        )

    # Import tardio para que módulos de utilidade/testes não precisem carregar fastai.
    from fastai.vision.all import load_learner

    learner = load_learner(model_file, cpu=True)
    get_class_names(learner)
    return learner
