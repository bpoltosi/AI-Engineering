from fastai.vision.all import *
from pathlib import Path

path = untar_data(URLs.PETS)

files = get_image_files(path/"images")

def label_func(f): return "cat" if f.name[0].isupper() else "dog"

dls = ImageDataLoaders.from_name_func(
    path,
    files,
    label_func,
    item_tfms=Resize(224),
    bs=5)

dls.show_batch()

learn = vision_learner(
    dls,
    resnet34,
    metrics=error_rate)

# Procurar taxa de aprendizado adequada
learn.lr_find()

# Treinamento
learn.fine_tune(2,3e-3)

# Mostra resultados
learn.show_results()

local_img_path = Path("dataset/image01.jpg")
if not local_img_path.exists():
    raise FileNotFoundError(
        f"Imagem não encontrada: {local_img_path.resolve()}"
    )
img = PILImage.create(local_img_path)

# Printa a imagem
img.show()

pred_class, pred_idx, probs = learn.predict(img)

print(f"Prediction: {pred_class}")
print(f"Probability it's a cat: {probs[pred_idx].item():.4f}")  #idx 1 -> cats / 0 -> dogs