"""Métricas binárias sem dependência adicional de scikit-learn."""


def calculate_metrics(y_true, y_pred, labels):
    """Calcula acurácia, precisão, recall, F1 e matriz de confusão.

    y_true e y_pred devem conter nomes de classes; a ordem de labels define
    a ordem das linhas (classe real) e colunas (classe prevista) da matriz.
    """
    labels = [str(label) for label in labels]
    if len(labels) != 2 or len(set(labels)) != 2:
        raise ValueError("A avaliação espera exatamente duas classes distintas.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho.")
    if not y_true:
        raise ValueError("Não há amostras para avaliar.")

    index = {label: position for position, label in enumerate(labels)}
    matrix = [[0, 0], [0, 0]]
    for actual, predicted in zip(y_true, y_pred):
        if actual not in index or predicted not in index:
            raise ValueError(
                f"Rótulo fora das classes aceitas {labels}: {actual!r}, {predicted!r}"
            )
        matrix[index[actual]][index[predicted]] += 1

    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(2))
    per_class = {}
    for class_index, label in enumerate(labels):
        true_positive = matrix[class_index][class_index]
        false_positive = sum(matrix[row][class_index] for row in range(2)) - true_positive
        false_negative = sum(matrix[class_index]) - true_positive
        support = sum(matrix[class_index])
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }

    macro = {
        metric: sum(per_class[label][metric] for label in labels) / len(labels)
        for metric in ("precision", "recall", "f1_score")
    }
    return {
        "samples": total,
        "accuracy": correct / total,
        "balanced_accuracy": macro["recall"],
        "macro_avg": macro,
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "values": matrix},
    }
