"""Testes do pipeline de Regressão Logística."""

import tempfile
import unittest
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from src.data import load_dataset, split_dataset, validate_dataset
from src.evaluation import evaluate_models
from src.model import build_model
from src.prediction import predict_survival


class LogisticRegressionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        (
            cls.train_features,
            cls.test_features,
            cls.train_target,
            cls.test_target,
        ) = split_dataset(cls.data)
        cls.model = build_model()
        cls.model.fit(cls.train_features, cls.train_target)

    def test_dataset_contains_required_rows_and_features(self):
        self.assertGreater(len(self.data), 0)
        self.assertIn("Survived", self.data.columns)
        self.assertTrue(self.data["Survived"].isin([0, 1]).all())

    def test_dataset_validation_rejects_missing_columns(self):
        import pandas as pd

        with self.assertRaisesRegex(ValueError, "Colunas obrigatórias ausentes"):
            validate_dataset(pd.DataFrame({"Survived": [0, 1]}))

    def test_split_is_reproducible_and_has_no_overlap(self):
        repeated_split = split_dataset(self.data)
        self.assertEqual(
            list(self.train_features.index),
            list(repeated_split[0].index),
        )
        self.assertTrue(
            set(self.train_features.index).isdisjoint(self.test_features.index)
        )

    def test_pipeline_uses_logistic_regression(self):
        classifier = self.model.named_steps["classifier"]
        self.assertIsInstance(classifier, LogisticRegression)
        self.assertGreaterEqual(classifier.max_iter, 1000)

    def test_pipeline_handles_missing_values(self):
        probabilities = self.model.predict_proba(self.test_features)
        self.assertEqual(probabilities.shape[1], 2)
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())

    def test_evaluation_includes_metrics_and_baseline(self):
        results = evaluate_models(
            self.model,
            self.train_features,
            self.test_features,
            self.train_target,
            self.test_target,
        )
        self.assertIn("regressao_logistica", results)
        self.assertIn("baseline_majoritario", results)

        for metrics in results.values():
            self.assertIn("accuracy", metrics)
            self.assertIn("precision_macro", metrics)
            self.assertIn("recall_macro", metrics)
            self.assertIn("f1_macro", metrics)
            self.assertIn("roc_auc", metrics)
            self.assertEqual(len(metrics["confusion_matrix"]), 2)
            self.assertEqual(len(metrics["confusion_matrix"][0]), 2)

    def test_prediction_returns_class_and_probability(self):
        result = predict_survival(
            self.model,
            pclass=1,
            sex="Feminino",
            age=22,
            sibsp=0,
            parch=0,
            fare=80.0,
        )
        self.assertIn(result["prediction"], [0, 1])
        self.assertIn(result["label"], ["Sobreviveu", "Não sobreviveu"])
        self.assertGreaterEqual(result["survival_probability"], 0.0)
        self.assertLessEqual(result["survival_probability"], 1.0)

    def test_prediction_rejects_invalid_passenger_data(self):
        with self.assertRaisesRegex(ValueError, "Pclass"):
            predict_survival(
                self.model,
                pclass=4,
                sex="Feminino",
                age=22,
                sibsp=0,
                parch=0,
                fare=80.0,
            )

        with self.assertRaisesRegex(ValueError, "Sexo inválido"):
            predict_survival(
                self.model,
                pclass=1,
                sex="desconhecido",
                age=22,
                sibsp=0,
                parch=0,
                fare=80.0,
            )

        with self.assertRaisesRegex(ValueError, "Idade"):
            predict_survival(
                self.model,
                pclass=1,
                sex="Feminino",
                age=-1,
                sibsp=0,
                parch=0,
                fare=80.0,
            )


if __name__ == "__main__":
    unittest.main()
