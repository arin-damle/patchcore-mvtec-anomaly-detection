import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from src.features import FeatureExtractor
from src.data import list_train_images
from src.patchcore import extract_patches, greedy_coreset, score_image

IMG_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
MASK_TF = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.CenterCrop(224),
])


def load_mask(root, category, defect, img_path):
    if defect == "good":
        return np.zeros((224, 224), dtype=bool)
    mask_path = root / category / "ground_truth" / defect / f"{img_path.stem}_mask.png"
    return np.array(MASK_TF(Image.open(mask_path).convert("L"))) > 0


def evaluate(category, model, device, root="data/mvtec", ratio=0.1):
    root = Path(root)
    train = list_train_images(root, category)
    bank = greedy_coreset(extract_patches(model, train, device), ratio=ratio)

    scores, labels, heats, masks, paths = [], [], [], [], []
    for sub in sorted((root / category / "test").iterdir()):
        for p in sorted(sub.glob("*.png")):
            s, heat = score_image(model, bank, p, device)
            scores.append(s)
            labels.append(0 if sub.name == "good" else 1)
            heats.append(gaussian_filter(heat, sigma=4))
            masks.append(load_mask(root, category, sub.name, p))
            paths.append((sub.name, p))

    image_auroc = roc_auc_score(labels, scores)
    pixel_auroc = roc_auc_score(np.concatenate([m.ravel() for m in masks]),
                                np.concatenate([h.ravel() for h in heats]))

    # save 3 example heatmaps for the README
    Path("assets").mkdir(exist_ok=True)
    shown = 0
    for (defect, p), heat, mask in zip(paths, heats, masks):
        if defect == "good" or shown >= 3:
            continue
        img = np.array(IMG_TF(Image.open(p).convert("RGB")))
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        ax[0].imshow(img); ax[0].set_title(f"{defect}")
        ax[1].imshow(img); ax[1].imshow(heat, cmap="jet", alpha=0.5); ax[1].set_title("anomaly map")
        ax[2].imshow(mask, cmap="gray"); ax[2].set_title("ground truth")
        for a in ax:
            a.axis("off")
        fig.savefig(f"assets/{category}_example_{shown}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        shown += 1

    return {"image_auroc": round(float(image_auroc) * 100, 2),
            "pixel_auroc": round(float(pixel_auroc) * 100, 2),
            "n_test": len(labels)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", nargs="+", default=["bottle"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FeatureExtractor().to(device)

    out_file = Path("results.json")
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for cat in args.category:
        results[cat] = evaluate(cat, model, device)
        print(cat, results[cat])
        out_file.write_text(json.dumps(results, indent=2))