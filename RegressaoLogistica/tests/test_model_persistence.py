"""Testes de persistência e da interface interativa."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data import load_dataset, split_dataset
from src.model import build_model, load_model, save_model
from src.predict import main as predict_main
from src.predict import run_interactive
from src.train import train_and_save


class FakePredictionModel:
    def __init__(self):
        self.predict_calls = 0

    def predict(self, passenger):
        self.predict_calls += 1
        return [1]

    def predict_proba(self, passenger):
        return np.array([[0.25, 0.75]])


class ModelPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load_dataset()
        train_features, cls.test_features, train_target, _ = split_dataset(data)
        cls.model = build_model()
        cls.model.fit(train_features, train_target)

    def test_save_and_load_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "models" / "logistic_regression.joblib"

            saved_path = save_model(self.model, model_path)
            loaded_model = load_model(model_path)
            sample = self.test_features.iloc[:5]

            self.assertEqual(saved_path, model_path)
            self.assertTrue(model_path.is_file())
            self.assertEqual(
                self.model.predict(sample).tolist(),
                loaded_model.predict(sample).tolist(),
            )
            self.assertEqual(
                self.model.named_steps["classifier"].coef_.tolist(),
                loaded_model.named_steps["classifier"].coef_.tolist(),
            )

    def test_load_model_reports_missing_artifact_and_training_command(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.joblib"

            with self.assertRaisesRegex(FileNotFoundError, "python -m src.train"):
                load_model(missing_path)

    def test_existing_artifact_is_not_overwritten_without_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "existing.joblib"
            model_path.write_text("preservar", encoding="utf-8")

            with patch("src.train.load_dataset", side_effect=AssertionError("não deveria treinar")):
                with self.assertRaisesRegex(FileExistsError, "--overwrite"):
                    train_and_save(model_path=model_path)

            self.assertEqual(model_path.read_text(encoding="utf-8"), "preservar")

    def test_interactive_prediction_retries_invalid_values_and_reuses_model(self):
        answers = iter(
            [
                "9", "1",
                "desconhecido", "Feminino",
                "22",
                "0",
                "0",
                "80",
                "s",
                "2", "Masculino", "31", "1", "0", "15,50",
                "n",
            ]
        )
        output = []
        model = FakePredictionModel()

        run_interactive(
            model,
            input_func=lambda prompt: next(answers),
            output_func=output.append,
        )

        self.assertEqual(model.predict_calls, 2)
        self.assertTrue(any("Entrada inválida" in line for line in output))
        self.assertTrue(any("75.00%" in line for line in output))
        self.assertTrue(any("não uma garantia" in line for line in output))

    def test_prediction_entrypoint_loads_model_once(self):
        fake_model = object()

        with patch("src.predict.load_model", return_value=fake_model) as loader:
            with patch("src.predict.run_interactive") as interactive:
                exit_code = predict_main()

        self.assertEqual(exit_code, 0)
        loader.assert_called_once_with()
        interactive.assert_called_once_with(fake_model)

    def test_prediction_entrypoint_does_not_train_when_model_is_missing(self):
        with patch(
            "src.predict.load_model",
            side_effect=FileNotFoundError("modelo ausente"),
        ) as loader:
            with patch("src.predict.run_interactive") as interactive:
                with patch("builtins.print"):
                    exit_code = predict_main()

        self.assertEqual(exit_code, 1)
        loader.assert_called_once_with()
        interactive.assert_not_called()


if __name__ == "__main__":
    unittest.main()
