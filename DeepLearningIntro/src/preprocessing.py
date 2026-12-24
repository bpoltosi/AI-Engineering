"""Localização de imagens para inferência, sem alterar os arquivos originais."""
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(source):
    """Retorna imagens suportadas de um arquivo ou diretório (recursivamente)."""
    source_path = Path(source).expanduser()

    if not source_path.exists():
        raise FileNotFoundError(f"Caminho não encontrado: {source_path}")

    if source_path.is_file():
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Formato de imagem não suportado: {source_path.suffix}")
        return [source_path.resolve()]

    if not source_path.is_dir():
        raise ValueError(f"O caminho não é um arquivo ou diretório: {source_path}")

    images = sorted(
        path.resolve()
        for path in source_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise ValueError(f"Nenhuma imagem compatível encontrada em: {source_path}")

    return images
