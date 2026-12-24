"""Treinamento explícito da ResNet34 para o Oxford-IIIT Pet."""
import argparse
import random
import sys
import time
from pathlib import Path

import psutil
import torch

from src.config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_WORKERS,
    RANDOM_SEED,
    REPORTS_DIR,
)
from src.evaluation import evaluate_validation_set, save_report


def label_func(file_path):
    """Convenção do Oxford-IIIT Pet: inicial maiúscula = gato; minúscula = cão."""
    filename = Path(file_path).name
    if not filename:
        raise ValueError(f"Nome de arquivo inválido: {file_path}")
    return "cat" if filename[0].isupper() else "dog"


def build_data_loaders(batch_size):
    from fastai.vision.all import ImageDataLoaders, Resize, URLs, get_image_files, untar_data

    dataset_path = untar_data(URLs.PETS)
    image_files = get_image_files(dataset_path / "images")
    if not image_files:
        raise RuntimeError("O Oxford-IIIT Pet não contém imagens para treinamento.")

    found_labels = {label_func(path) for path in image_files}
    if found_labels != set(CLASS_NAMES):
        raise RuntimeError(f"Classes inesperadas no dataset de treino: {found_labels}")

    return ImageDataLoaders.from_name_func(
        dataset_path,
        image_files,
        label_func,
        valid_pct=0.2,
        seed=RANDOM_SEED,
        item_tfms=Resize(IMAGE_SIZE),
        bs=batch_size,
        num_workers=NUM_WORKERS,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Treina e exporta o classificador ResNet34 de gatos e cachorros."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threads", type=int, help="Número de threads da CPU (opcional).")
    parser.add_argument("--model-output", default=str(MODEL_PATH))
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Permite substituir explicitamente um modelo existente.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        print("Épocas, batch size e learning rate precisam ser positivos.", file=sys.stderr)
        return 2
    if args.threads is not None and args.threads < 1:
        print("--threads precisa ser maior que zero.", file=sys.stderr)
        return 2

    output_path = Path(args.model_output).expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        print(
            f"O modelo já existe: {output_path}\n"
            "Para substituí-lo intencionalmente, execute novamente com --overwrite.",
            file=sys.stderr,
        )
        return 2

    from fastai.vision.all import accuracy, resnet34, vision_learner

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    process = psutil.Process()
    rss_before_mb = process.memory_info().rss / (1024 ** 2)
    total_started = time.perf_counter()
    setup_started = time.perf_counter()
    print("Preparando o Oxford-IIIT Pet e os DataLoaders...")
    data_loaders = build_data_loaders(args.batch_size)
    setup_seconds = time.perf_counter() - setup_started
    rss_after_data_mb = process.memory_info().rss / (1024 ** 2)

    print("Construindo a ResNet34 pré-treinada...")
    learner = vision_learner(data_loaders, resnet34, metrics=accuracy)
    print(f"Iniciando fine-tuning: {args.epochs} época(s), batch size {args.batch_size}...")
    training_started = time.perf_counter()
    learner.fine_tune(args.epochs, base_lr=args.learning_rate)
    training_seconds = time.perf_counter() - training_started

    print("Calculando métricas no conjunto de validação...")
    validation = evaluate_validation_set(learner)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    learner.export(output_path)
    total_seconds = time.perf_counter() - total_started
    rss_after_training_mb = process.memory_info().rss / (1024 ** 2)

    report = {
        "model_path": str(output_path),
        "architecture": "ResNet34",
        "dataset": "Oxford-IIIT Pet",
        "classes": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "num_workers": NUM_WORKERS,
        "cpu_threads": torch.get_num_threads(),
        "setup_seconds": setup_seconds,
        "fine_tune_seconds": training_seconds,
        "total_seconds": total_seconds,
        "memory_rss_mb": {
            "before_setup": round(rss_before_mb, 2),
            "after_data_loaders": round(rss_after_data_mb, 2),
            "after_training": round(rss_after_training_mb, 2),
        },
        "validation": validation,
    }
    report_path = save_report(report, REPORTS_DIR / "training.json")
    print(f"\nModelo salvo em: {output_path}")
    print(f"Tempo de preparação: {setup_seconds:.1f}s")
    print(f"Tempo de fine-tuning: {training_seconds:.1f}s")
    print(f"Acurácia de validação: {validation['accuracy']:.2%}")
    print(f"Relatório: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
