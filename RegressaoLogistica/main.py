"""Treina e avalia uma Regressão Logística para o dataset Titanic."""

from src.data import load_dataset, split_dataset
from src.evaluation import evaluate_models, print_evaluation
from src.model import build_model
from src.prediction import predict_survival


def main() -> None:
    data = load_dataset()
    train_features, test_features, train_target, test_target = split_dataset(data)

    model = build_model()
    model.fit(train_features, train_target)

    print("Regressão Logística — previsão de sobrevivência no Titanic")
    print(f"Passageiros no dataset: {len(data)}")
    print(f"Treino: {len(train_features)} | Teste: {len(test_features)}")
    print_evaluation(
        evaluate_models(
            model,
            train_features,
            test_features,
            train_target,
            test_target,
        )
    )

    example = predict_survival(
        model,
        pclass=1,
        sex="Feminino",
        age=22,
        sibsp=0,
        parch=0,
        fare=80.0,
    )

    print("\n=== Exemplo de previsão ===")
    print(f"Resultado previsto: {example['label']}")
    print(
        "Probabilidade estimada de sobrevivência: "
        f"{example['survival_probability']:.2%}"
    )
    print(
        "A previsão é uma estimativa do modelo, não uma garantia "
        "do que teria acontecido com uma pessoa."
    )


if __name__ == "__main__":
    main()
