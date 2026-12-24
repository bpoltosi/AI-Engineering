"""Avaliação do conjunto de validação ou de um CSV de imagens rotuladas."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import CLASS_NAMES, PROJECT_DIR, REPORTS_DIR
from src.metrics import calculate_metrics
from src.model import get_class_names, load_model
from src.preprocessing import IMAGE_EXTENSIONS
from src.predict import predict_paths


def evaluate_validation_set(learner):
    """Avalia a partição de validação salva dentro do learner exportado."""
    predictions, targets = learner.get_preds(dl=learner.dls.valid)
    labels = get_class_names(learner)
    true_indices = targets.reshape(-1).tolist()
    predicted_indices = predictions.argmax(dim=1).tolist()
    y_true = [labels[int(index)] for index in true_indices]
    y_pred = [labels[int(index)] for index in predicted_indices]
    report = calculate_metrics(y_true, y_pred, labels)
    report["evaluation_set"] = "Oxford-IIIT Pet validation split"
    return report


def evaluate_labeled_csv(learner, csv_path, batch_size=8):
    """Avalia arquivos próprios usando CSV com colunas image,label conferidas."""
    csv_file = Path(csv_path).expanduser().resolve()
    if not csv_file.is_file():
        raise FileNotFoundError(f"CSV de rótulos não encontrado: {csv_file}")

    image_paths = []
    y_true = []
    with csv_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"image", "label"}.issubset(reader.fieldnames):
            raise ValueError("O CSV precisa conter as colunas 'image' e 'label'.")
        for line_number, row in enumerate(reader, start=2):
            image_value = (row.get("image") or "").strip()
            label = (row.get("label") or "").strip().casefold()
            if label not in CLASS_NAMES:
                raise ValueError(
                    f"Rótulo inválido na linha {line_number}: {label!r}. Use cat ou dog."
                )
            image_path = Path(image_value).expanduser()
            if not image_path.is_absolute():
                beside_csv = (csv_file.parent / image_path).resolve()
                image_path = beside_csv if beside_csv.is_file() else (PROJECT_DIR / image_path).resolve()
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise FileNotFoundError(
                    f"Imagem inválida ou não encontrada na linha {line_number}: {image_path}"
                )
            image_paths.append(image_path)
            y_true.append(label)

    if not image_paths:
        raise ValueError("O CSV não contém imagens rotuladas para avaliar.")

    predictions = predict_paths(learner, image_paths, batch_size=batch_size)
    y_pred = [item["label"] for item in predictions]
    report = calculate_metrics(y_true, y_pred, list(CLASS_NAMES))
    report["evaluation_set"] = "User-labelled images"
    report["labels_csv"] = str(csv_file)
    return report


def save_report(report, output_path):
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(report)
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    with output.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return output.resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Avalia a qualidade do classificador.")
    parser.add_argument("--model", default=None, help="Caminho opcional do modelo .pkl.")
    parser.add_argument("--labels-csv", help="CSV com colunas image,label para imagens próprias.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default=str(REPORTS_DIR / "evaluation.json"))
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size precisa ser maior que zero.")

    try:
        learner = load_model(args.model) if args.model else load_model()
        report = (
            evaluate_labeled_csv(learner, args.labels_csv, args.batch_size)
            if args.labels_csv
            else evaluate_validation_set(learner)
        )
        output = save_report(report, args.output)
    except (FileNotFoundError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(2, f"Erro: {error}\n")

    print(f"Conjunto avaliado: {report['evaluation_set']}")
    print(f"Amostras: {report['samples']}")
    print(f"Acurácia: {report['accuracy']:.2%}")
    print(f"Acurácia balanceada: {report['balanced_accuracy']:.2%}")
    for label, values in report["per_class"].items():
        print(
            f"{label}: precision={values['precision']:.2%}, "
            f"recall={values['recall']:.2%}, F1={values['f1_score']:.2%}"
        )
    print(f"Relatório salvo em: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
