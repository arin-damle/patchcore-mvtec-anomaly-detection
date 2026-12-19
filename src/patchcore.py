import math
import torch
import torch.nn.functional as F
from tqdm import tqdm
from src.data import load_image


@torch.no_grad()
def extract_patches(model, paths, device, batch_size=16):
    """Return all patch features of all images as (N_patches, C)."""
    out = []
    for i in tqdm(range(0, len(paths), batch_size), desc="Extracting"):
        batch = torch.stack([load_image(p) for p in paths[i:i + batch_size]]).to(device)
        f = model(batch)  # (B, C, H, W)
        out.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))
    return torch.cat(out)


@torch.no_grad()
def greedy_coreset(feats, ratio=0.1, proj_dim=128, seed=0):
    """Greedy k-center coreset on randomly projected features."""
    g = torch.Generator(device=feats.device).manual_seed(seed)
    n, c = feats.shape
    k = int(n * ratio)
    proj = torch.randn(c, proj_dim, device=feats.device, generator=g) / math.sqrt(proj_dim)
    z = feats @ proj
    idx = int(torch.randint(n, (1,), device=feats.device, generator=g))
    selected = [idx]
    min_d = torch.cdist(z, z[idx:idx + 1]).squeeze(1)
    for _ in tqdm(range(k - 1), desc="Coreset"):
        idx = int(torch.argmax(min_d))
        selected.append(idx)
        min_d = torch.minimum(min_d, torch.cdist(z, z[idx:idx + 1]).squeeze(1))
    return feats[selected]


@torch.no_grad()
def score_image(model, bank, path, device):
    """Image score = max patch distance to the memory bank; also returns a heatmap."""
    x = load_image(path).unsqueeze(0).to(device)
    f = model(x)  # (1, C, H, W)
    h, w = f.shape[-2:]
    patches = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
    d = torch.cdist(patches, bank).min(dim=1).values  # (H*W,)
    heat = F.interpolate(d.reshape(1, 1, h, w), size=(224, 224),
                         mode="bilinear", align_corners=False)
    return d.max().item(), heat[0, 0].cpu().numpy()