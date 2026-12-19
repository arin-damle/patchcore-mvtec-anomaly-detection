from pathlib import Path
from PIL import Image
from torchvision import transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def get_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

def list_train_images(root, category):
    return sorted((Path(root) / category / "train" / "good").glob("*.png"))

def load_image(path):
    return get_transform()(Image.open(path).convert("RGB"))