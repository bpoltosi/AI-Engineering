"""Benchmark local de carregamento do modelo e inferência em CPU."""
import argparse
import platform
import statistics
import time
from pathlib import Path

import psutil
import torch

from src.config import MODEL_PATH, REPORTS_DIR
from src.evaluation import save_report
from src.model import load_model
from src.preprocessing import collect_image_paths
from src.predict import predict_paths


def memory_rss_mb(process):
    return round(process.memory_info().rss / (1024 ** 2), 2)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compara tempos de inferência por tamanho de lote; não treina o modelo."
    )
    parser.add_argument("input", help="Imagem ou diretório de imagens para o benchmark.")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads", type=int, help="Ajusta torch.set_num_threads antes do carregamento.")
    parser.add_argument("--output", default=str(REPORTS_DIR / "benchmark.json"))
    args = parser.parse_args(argv)

    if args.repeats < 1 or any(size < 1 for size in args.batch_sizes):
        parser.error("--repeats e todos os tamanhos de lote precisam ser positivos.")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads precisa ser maior que zero.")

    try:
        images = collect_image_paths(args.input)
        if args.threads is not None:
            torch.set_num_threads(args.threads)
        process = psutil.Process()
        rss_before_mb = memory_rss_mb(process)
        load_started = time.perf_counter()
        learner = load_model(args.model)
        model_load_seconds = time.perf_counter() - load_started
        rss_after_load_mb = memory_rss_mb(process)

        measurements = []
        for batch_size in sorted(set(args.batch_sizes)):
            # Aquecimento separado para reduzir o efeito da primeira execução.
            predict_paths(learner, images, batch_size=batch_size)
            durations = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                predict_paths(learner, images, batch_size=batch_size)
                durations.append(time.perf_counter() - started)
            median_seconds = statistics.median(durations)
            measurements.append(
                {
                    "batch_size": batch_size,
                    "repeats": args.repeats,
                    "median_inference_seconds": median_seconds,
                    "images_per_second": len(images) / median_seconds if median_seconds else None,
                    "runs_seconds": durations,
                }
            )
        rss_after_inference_mb = memory_rss_mb(process)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Erro: {error}\n")

    report = {
        "images": len(images),
        "input": str(Path(args.input).expanduser().resolve()),
        "model_path": str(Path(args.model).expanduser()),
        "model_load_seconds": model_load_seconds,
        "cpu": platform.processor() or platform.machine(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "torch_threads": torch.get_num_threads(),
        "memory_rss_mb": {
            "before_model_load": rss_before_mb,
            "after_model_load": rss_after_load_mb,
            "after_inference": rss_after_inference_mb,
            "note": "Amostras de memória residente (RSS), não pico instantâneo.",
        },
        "inference": measurements,
    }
    output = save_report(report, args.output)
    print(f"Imagens: {len(images)} | Carregamento do modelo: {model_load_seconds:.2f}s")
    for item in measurements:
        print(
            f"batch={item['batch_size']}: mediana={item['median_inference_seconds']:.2f}s, "
            f"{item['images_per_second']:.2f} imagens/s"
        )
    print(f"Relatório salvo em: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
