# PatchCore Anomaly Detection on MVTec AD

A from-scratch PyTorch re-implementation of [PatchCore](https://arxiv.org/abs/2106.08265) for unsupervised industrial anomaly detection and localization. It trains on defect-free images only and produces an image-level anomaly score and a pixel-level anomaly map.

![bottle example](assets/bottle_example_0.png)

## Demo

![Gradio demo](assets/demo.png)

## Approach

1. **Features:** WideResNet50 (ImageNet weights), layer2 and layer3 patch features, aggregated over a 3x3 neighbourhood and concatenated (1536-dim per patch).
2. **Memory bank:** patch features from all normal training images, reduced to 10% with greedy k-center coreset sampling on random projections.
3. **Scoring:** each test patch is scored by its nearest-neighbour distance to the memory bank. The image score is the maximum patch score, and the anomaly map is the upsampled patch score map, smoothed with a Gaussian filter.

## Results

Evaluated on the official MVTec AD test split of each category.

| Category | Image AUROC (%) | Pixel AUROC (%) | Test images |
|---|---|---|---|
| bottle | 100.00 | 98.36 | 83 |
| hazelnut | 100.00 | 98.42 | 110 |
| screw | 97.64 | 98.85 | 160 |
| carpet | 98.96 | 98.82 | 117 |
| **Mean (4 categories)** | **99.15** | **98.61** | 470 |

Only these four of the 15 MVTec AD categories have been evaluated so far, so the mean is not a full-benchmark score. They cover easy objects, a hard object (screw) and a texture (carpet).

## Quick start

Requires Python 3.10 and PyTorch 2.5.1 with CUDA 12.1 (a GPU is recommended).

```bash
git clone https://github.com/arin-damle/patchcore-mvtec-anomaly-detection.git
cd patchcore-mvtec-anomaly-detection
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy scikit-learn opencv-python matplotlib tqdm pillow
```

Download MVTec AD from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract the categories so the layout is:

```
data/mvtec/<category>/train/good/*.png
data/mvtec/<category>/test/<defect_type>/*.png
data/mvtec/<category>/ground_truth/<defect_type>/*_mask.png
```

Then evaluate one or more categories:

```bash
python evaluate.py --category bottle screw carpet
```

Results are written to `results.json` and example anomaly maps to `assets/`.

## Limitations

- Simplified re-implementation: 224 px center-crop input, no ensemble of backbones, fixed 10% coreset, and a single random seed.
- The center crop can cut off defects near the image border.
- Results are for 4 of the 15 categories. They are not directly comparable to the numbers in the original paper.
- Pixel AUROC is computed on the 224x224 cropped masks.

## Dataset and license

MVTec AD is released by MVTec Software GmbH under CC BY-NC-SA 4.0 (non-commercial use). The dataset is not included in this repository. Code is released under the MIT license.

## Reference

Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.