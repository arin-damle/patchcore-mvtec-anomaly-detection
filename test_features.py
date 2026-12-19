import torch
from src.data import list_train_images, load_image
from src.features import FeatureExtractor

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

paths = list_train_images("data/mvtec", "bottle")
print("Train images:", len(paths))

model = FeatureExtractor().to(device)
x = load_image(paths[0]).unsqueeze(0).to(device)
print("Feature shape:", model(x).shape)