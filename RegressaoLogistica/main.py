"""Ponto de entrada para previsões interativas com o modelo salvo.

Para treinar ou atualizar o artefato, execute explicitamente:
    python -m src.train
"""

from src.predict import main


if __name__ == "__main__":
    raise SystemExit(main())
