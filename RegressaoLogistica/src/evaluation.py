"""Métricas de avaliação e comparação com um baseline simples."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import CLASS_LABELS, RANDOM_STATE


def _calculate_metrics(model, features, target) -> dict:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    has_both_classes = len(np.unique(target)) == 2
    roc_auc = float(roc_auc_score(target, probabilities)) if has_both_classes else None

    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision_macro": float(
            precision_score(target, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(target, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(target, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(
            target, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            target,
            predictions,
            labels=[0, 1],
            target_names=CLASS_LABELS,
            zero_division=0,
        ),
    }


def evaluate_models(
    model,
    train_features,
    test_features,
    train_target,
    test_target,
) -> dict:
    """Avalia a Regressão Logística e um baseline majoritário na mesma divisão."""
    logistic_metrics = _calculate_metrics(model, test_features, test_target)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_features, train_target)
    baseline_metrics = _calculate_metrics(baseline, test_features, test_target)

    return {
        "regressao_logistica": logistic_metrics,
        "baseline_majoritario": baseline_metrics,
    }


def print_evaluation(results: dict) -> None:
    """Exibe métricas e relatórios em formato legível no terminal."""
    for model_name, metrics in results.items():
        print(f"\n=== {model_name.replace('_', ' ').title()} ===")
        print(f"Acurácia:       {metrics['accuracy']:.4f}")
        print(f"Precisão macro: {metrics['precision_macro']:.4f}")
        print(f"Recall macro:   {metrics['recall_macro']:.4f}")
        print(f"F1-score macro: {metrics['f1_macro']:.4f}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC:        {metrics['roc_auc']:.4f}")
        else:
            print("ROC-AUC:        indisponível (o teste contém apenas uma classe)")

        print("\nRelatório por classe:")
        print(metrics["classification_report"])

        print("Matriz de confusão (linhas = valor real; colunas = previsão):")
        print("                 Previsto 0   Previsto 1")
        print(
            f"Real 0           {metrics['confusion_matrix'][0][0]:>10}"
            f"   {metrics['confusion_matrix'][0][1]:>10}"
        )
        print(
            f"Real 1           {metrics['confusion_matrix'][1][0]:>10}"
            f"   {metrics['confusion_matrix'][1][1]:>10}"
        )
