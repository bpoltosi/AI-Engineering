
from fastai.vision.all import *
from pathlib import Path

# CONFIGURAÇÕES

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "pets_classifier.pkl"

MODEL_DIR.mkdir(exist_ok=True)

# TREINAMENTO DO MODELO - ResNet34

def label_func(f):
    filename = Path(f).name
    return "cat" if filename[0].isupper() else "dog"


def train_model():
    print("\nPreparando dataset de treinamento...")

    path = untar_data(URLs.PETS)
    files = get_image_files(path / "images")

    dls = ImageDataLoaders.from_name_func(
        path,
        files,
        label_func,
        item_tfms=Resize(224),
        bs=4,
        num_workers=0
    )

    print("Carregando ResNet34...")

    learn = vision_learner(
        dls,
        resnet34,
        metrics=error_rate
    )

    print("\nIniciando treinamento...")

    learn.fine_tune(2, 3e-3)

    print("\nSalvando modelo...")
    learn.export(MODEL_PATH)

    return learn

# CARREGAMENTO DO MODELO

if MODEL_PATH.exists():
    print("Carregando modelo já treinado...")
    learn = load_learner(MODEL_PATH, cpu=True)
else:
    print("Modelo ainda não existe. Iniciando treinamento...")
    learn = train_model()


# ANÁLISE DAS 10 IMAGENS

def analyze_images():

    if not TEST_DIR.exists():
        print(f"\nPasta não encontrada: {TEST_DIR}")
        return

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    images = sorted(
        file for file in TEST_DIR.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )

    if not images:
        print("\nNenhuma imagem encontrada na pasta dataset.")
        return

    print("\n" + "=" * 55)
    print("        CLASSIFICAÇÃO DE GATOS E CACHORROS")
    print("=" * 55)

    cats = 0
    not_cats = 0
    errors = 0

    for image_path in images:

        try:
            img = PILImage.create(image_path)

            pred_class, pred_idx, probs = learn.predict(img)

            is_cat = str(pred_class).lower() == "cat"

            cat_probability = probs[
                learn.dls.vocab.o2i["cat"]
            ].item()

            confidence = probs[pred_idx].item()

            result = "GATO" if is_cat else "NÃO É GATO"

            if is_cat:
                cats += 1
            else:
                not_cats += 1

            print(f"\nImagem: {image_path.name}")
            print(f"Resultado: {result}")
            print(f"Confiança da classificação: {confidence:.2%}")
            print(f"Probabilidade de ser gato: {cat_probability:.2%}")

        except Exception as error:
            errors += 1
            print(f"\nErro ao analisar {image_path.name}: {error}")

    # RESUMO

    print("\n" + "=" * 55)
    print("                 RESULTADO FINAL")
    print("=" * 55)

    print(f"Total de imagens: {len(images)}")
    print(f"Gatos identificados: {cats}")
    print(f"Não são gatos: {not_cats}")
    print(f"Erros de leitura: {errors}")

    print("=" * 55)

# EXECUÇÃO

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()

    if MODEL_PATH.exists():
        print("Carregando modelo já treinado...")
        learn = load_learner(MODEL_PATH, cpu=True)
    else:
        print("Modelo ainda não existe. Iniciando treinamento...")
        learn = train_model()

    analyze_images()