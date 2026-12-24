"""Atalho legado: classifica imagens, mas nunca inicia treinamento.

Uso recomendado: python -m src.predict [arquivo-ou-pasta]
Este arquivo permanece para compatibilidade com a execução anterior.
"""
from pathlib import Path
import sys

# Permite também a chamada direta: python src/pets_classifier.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import main


if __name__ == "__main__":
    raise SystemExit(main())
