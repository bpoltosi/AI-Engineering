import torch
import fastai
import torchvision

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("FastAI:", fastai.__version__)

print("CUDA disponível:", torch.cuda.is_available())
print("Dispositivo:", "GPU" if torch.cuda.is_available() else "CPU")