"""Interface interativa para previsões com o modelo já treinado."""

import math

from .model import load_model
from .prediction import predict_survival


def _read_integer(
    prompt: str,
    *,
    input_func=input,
    output_func=print,
    allowed_values=None,
) -> int:
    while True:
        raw_value = input_func(prompt).strip()
        try:
            value = int(raw_value)
            if allowed_values is not None and value not in allowed_values:
                options = ", ".join(str(option) for option in allowed_values)
                raise ValueError(f"Escolha uma das opções: {options}.")
            if value < 0:
                raise ValueError("Informe um número inteiro não negativo.")
            return value
        except ValueError as error:
            output_func(f"Entrada inválida: {error}")


def _read_non_negative_float(
    prompt: str,
    *,
    input_func=input,
    output_func=print,
) -> float:
    while True:
        raw_value = input_func(prompt).strip().replace(",", ".")
        try:
            value = float(raw_value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Informe um número finito e não negativo.")
            return value
        except ValueError as error:
            output_func(f"Entrada inválida: {error}")


def _read_sex(*, input_func=input, output_func=print) -> str:
    accepted_values = {
        "f": "Feminino",
        "feminino": "Feminino",
        "female": "Feminino",
        "m": "Masculino",
        "masculino": "Masculino",
        "male": "Masculino",
    }

    while True:
        value = input_func("Sexo (Feminino/Masculino): ").strip().lower()
        if value in accepted_values:
            return accepted_values[value]
        output_func("Entrada inválida: informe Feminino ou Masculino.")


def collect_passenger_data(*, input_func=input, output_func=print) -> dict:
    """Solicita os seis atributos necessários e repete campos inválidos."""
    output_func("\nInforme os dados do passageiro:")

    return {
        "pclass": _read_integer(
            "Classe da passagem (1, 2 ou 3): ",
            input_func=input_func,
            output_func=output_func,
            allowed_values=(1, 2, 3),
        ),
        "sex": _read_sex(input_func=input_func, output_func=output_func),
        "age": _read_non_negative_float(
            "Idade em anos: ",
            input_func=input_func,
            output_func=output_func,
        ),
        "sibsp": _read_integer(
            "Quantidade de irmãos/cônjuge a bordo: ",
            input_func=input_func,
            output_func=output_func,
        ),
        "parch": _read_integer(
            "Quantidade de pais/filhos a bordo: ",
            input_func=input_func,
            output_func=output_func,
        ),
        "fare": _read_non_negative_float(
            "Tarifa paga: ",
            input_func=input_func,
            output_func=output_func,
        ),
    }


def run_interactive(model, *, input_func=input, output_func=print) -> None:
    """Realiza várias previsões reutilizando a mesma instância do modelo."""
    output_func("=== Previsão de sobrevivência — Titanic ===")

    while True:
        try:
            passenger = collect_passenger_data(
                input_func=input_func,
                output_func=output_func,
            )
            result = predict_survival(model, **passenger)

            output_func("\n=== Resultado da previsão ===")
            output_func(f"Classificação: {result['label']}")
            output_func(
                "Probabilidade estimada de sobrevivência: "
                f"{result['survival_probability']:.2%}"
            )
            output_func(
                "A probabilidade é uma estimativa estatística, "
                "não uma garantia do resultado real."
            )

            answer = input_func("\nDeseja prever outro passageiro? (s/n): ")
            if answer.strip().lower() not in {"s", "sim", "y", "yes"}:
                output_func("Encerrando. O modelo treinado foi reutilizado durante esta sessão.")
                return
        except (EOFError, KeyboardInterrupt):
            output_func("\nExecução encerrada.")
            return


def main() -> int:
    """Carrega o artefato uma única vez e inicia o modo interativo."""
    try:
        model = load_model()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(error)
        return 1

    run_interactive(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
