"""Inferência de gatos e cachorros usando somente um modelo já exportado."""
import argparse
import csv
import sys
from pathlib import Path

from src.config import (
    DATASET_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_REVIEW_THRESHOLD,
    MODEL_PATH,
    NUM_WORKERS,
)
from src.model import get_class_names, load_model
from src.preprocessing import collect_image_paths


def predict_paths(learner, image_paths, batch_size=DEFAULT_BATCH_SIZE):
    """Classifica uma lista de imagens em lotes usando as transforms do modelo."""
    image_paths = [Path(path) for path in image_paths]
    if not image_paths:
        return []
    if batch_size < 1:
        raise ValueError("O tamanho do lote precisa ser maior que zero.")

    # test_dl reutiliza as transforms de validação/treinamento (incluindo Resize).
    test_loader = learner.dls.test_dl(
        image_paths, bs=batch_size, num_workers=NUM_WORKERS
    )
    probabilities, _targets = learner.get_preds(dl=test_loader)
    class_names = get_class_names(learner)
    rows = probabilities.tolist()

    if len(rows) != len(image_paths):
        raise RuntimeError("O número de previsões não corresponde ao de imagens.")

    cat_index = class_names.index("cat")
    dog_index = class_names.index("dog")
    results = []
    for image_path, scores in zip(image_paths, rows):
        predicted_index = max(range(len(scores)), key=scores.__getitem__)
        results.append(
            {
                "image": str(image_path),
                "label": class_names[predicted_index],
                "confidence": float(scores[predicted_index]),
                "cat_probability": float(scores[cat_index]),
                "dog_probability": float(scores[dog_index]),
            }
        )
    return results


def write_predictions_csv(results, output_path):
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "label", "confidence", "cat_probability", "dog_probability"]
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    return output.resolve()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Classifica imagens como gato ou cachorro usando um modelo salvo."
    )
    parser.add_argument(
        "input", nargs="?", default=str(DATASET_DIR),
        help="Imagem ou pasta de imagens (padrão: dataset/; busca subpastas).",
    )
    parser.add_argument("--model", default=str(MODEL_PATH), help="Caminho do modelo .pkl.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--review-threshold", type=float, default=DEFAULT_REVIEW_THRESHOLD,
        help="Abaixo desta confiança, sinaliza a previsão para revisão (padrão: 0.60).",
    )
    parser.add_argument("--csv-output", help="Opcional: salva previsões em CSV.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch_size < 1:
        print("--batch-size precisa ser maior que zero.", file=sys.stderr)
        return 2
    if not 0.0 <= args.review_threshold <= 1.0:
        print("--review-threshold precisa estar entre 0 e 1.", file=sys.stderr)
        return 2

    try:
        # Verifica o modelo primeiro para orientar o treinamento inicial corretamente.
        learner = load_model(args.model)
        images = collect_image_paths(args.input)
        results = predict_paths(learner, images, batch_size=args.batch_size)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 2

    cats = sum(result["label"] == "cat" for result in results)
    dogs = sum(result["label"] == "dog" for result in results)
    review = 0
    print("\nCLASSIFICAÇÃO DE GATOS E CACHORROS")
    print("=" * 64)
    for result in results:
        label = "GATO" if result["label"] == "cat" else "CACHORRO"
        needs_review = result["confidence"] < args.review_threshold
        review += int(needs_review)
        suffix = " | REVISAR: baixa confiança" if needs_review else ""
        print(f"\nImagem: {Path(result['image']).name}")
        print(f"Resultado: {label} ({result['confidence']:.1%}){suffix}")
        print(
            f"Probabilidade — gato: {result['cat_probability']:.1%} | "
            f"cachorro: {result['dog_probability']:.1%}"
        )

    print("\n" + "=" * 64)
    print(f"Total analisado: {len(results)}")
    print(f"Gatos: {cats} | Cachorros: {dogs} | Sinalizadas para revisão: {review}")

    if args.csv_output:
        csv_path = write_predictions_csv(results, args.csv_output)
        print(f"Previsões salvas em: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
