"""Previsão de sobrevivência para um novo passageiro."""

import math

import pandas as pd


def _non_negative_number(field_name: str, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} precisa ser um número.") from error

    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} precisa ser um número finito e não negativo.")

    return number


def predict_survival(
    model,
    *,
    pclass: int,
    sex: str,
    age: float,
    sibsp: int,
    parch: int,
    fare: float,
) -> dict:
    """Prevê a classe e a probabilidade estimada para um passageiro."""
    if pclass not in (1, 2, 3):
        raise ValueError("Pclass precisa ser 1, 2 ou 3.")

    normalized_sex = str(sex).strip().lower()
    sex_mapping = {
        "female": "female",
        "feminino": "female",
        "male": "male",
        "masculino": "male",
    }
    if normalized_sex not in sex_mapping:
        raise ValueError("Sexo inválido. Utilize Feminino ou Masculino.")

    age_value = _non_negative_number("Idade", age)
    fare_value = _non_negative_number("Tarifa", fare)
    sibsp_value = _non_negative_number("SibSp", sibsp)
    parch_value = _non_negative_number("Parch", parch)

    if not sibsp_value.is_integer() or not parch_value.is_integer():
        raise ValueError("SibSp e Parch precisam ser números inteiros.")

    passenger = pd.DataFrame(
        [
            {
                "Pclass": pclass,
                "Sex": sex_mapping[normalized_sex],
                "Age": age_value,
                "SibSp": int(sibsp_value),
                "Parch": int(parch_value),
                "Fare": fare_value,
            }
        ]
    )

    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0, 1])

    return {
        "prediction": prediction,
        "label": "Sobreviveu" if prediction == 1 else "Não sobreviveu",
        "survival_probability": survival_probability,
    }
