"""Treinamento explícito e persistência do modelo de Regressão Logística."""

import argparse
from pathlib import Path

from .config import FEATURES, MODEL_PATH, TARGET
from .data import load_dataset, split_dataset
from .evaluation import evaluate_models, print_evaluation
from .model import build_model, save_model


def train_and_save(
    *,
    model_path: str | Path = MODEL_PATH,
    overwrite: bool = False,
):
    """Avalia o modelo e salva uma versão final ajustada com todos os dados."""
    destination = Path(model_path)

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Já existe um modelo salvo em: {destination}\n"
            "Para substituí-lo intencionalmente, utilize a opção --overwrite."
        )

    data = load_dataset()
    train_features, test_features, train_target, test_target = split_dataset(data)

    evaluation_model = build_model()
    evaluation_model.fit(train_features, train_target)

    print("=== Avaliação antes de salvar o modelo ===")
    print(f"Registros disponíveis: {len(data)}")
    print(f"Treinamento da avaliação: {len(train_features)}")
    print(f"Teste reservado: {len(test_features)}")
    print_evaluation(
        evaluate_models(
            evaluation_model,
            train_features,
            test_features,
            train_target,
            test_target,
        )
    )

    # Depois da avaliação, o artefato definitivo aproveita todos os registros.
    final_model = build_model()
    final_model.fit(data[FEATURES], data[TARGET].astype(int))

    saved_path = save_model(final_model, destination)
    print("\nTreinamento concluído.")
    print(f"Modelo salvo em: {saved_path}")
    print("Nas próximas execuções, utilize 'python main.py' para prever sem treinar.")

    return final_model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Treina e salva o modelo de Regressão Logística do Titanic."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Substitui explicitamente um modelo já existente.",
    )
    args = parser.parse_args(argv)

    try:
        train_and_save(overwrite=args.overwrite)
    except FileExistsError as error:
        print(error)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"Não foi possível treinar o modelo: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
