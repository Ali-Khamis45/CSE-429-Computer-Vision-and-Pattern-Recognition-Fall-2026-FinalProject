"""Heatmaps for the detectors, and the deletion test that checks them.

A heatmap should show which part of an image made the model say "fake". Three
ways to draw one:
    gradcam     Grad-CAM: gradients of the fake logit at the last feature map
    occlusion   hide one patch at a time and see how far the fake logit falls
    rollout     attention rollout: the attention of all blocks multiplied together
                (CLIP models only; a ResNet has no attention)
and two controls that never look at the model:
    random      a random map
    center      highest in the middle of the image

Every map is a table of GRID x GRID cells. One cell is 14 x 14 pixels of the
224 x 224 model input (the patch grid of CLIP ViT-L/14).

The deletion test (after Kuturin et al. 2026) asks whether a map is faithful:
delete the 10%, 20% and 30% of cells that the map ranks highest and measure how
far the fake logit drops. A map that finds what the model uses must cause a
larger drop than the controls.

Images in this file are the model's own input: 3 x 224 x 224, already
normalised. So the value 0 is the mean colour, a gray.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from scipy.stats import spearmanr
from tqdm import tqdm

from src.data import save_npy_atomic

GRID = 16                     # cells per side
CELL = 14                     # pixels per cell side (224 / 16)
OCCLUSION_WINDOW = 2          # the occlusion patch is 2 x 2 cells = 28 x 28 pixels, moved one cell at a time
FRACTIONS = (0.1, 0.2, 0.3)   # share of the cells deleted in the deletion test
FILLS = ("blur", "gray")      # what a deleted cell is replaced with (blur is the main one)
BLUR_KERNEL, BLUR_SIGMA = 31, 8.0
CONTROLS = ("random", "center")
GROUPS = ("detected fakes", "all fakes", "real images")   # the image groups of table T6


class Detector:
    """A trained model in the form the heatmap code needs: normalised images -> fake logit."""

    def __init__(self, name, net, kind, mean, std):
        self.name = name                      # "A", "B" or "C"
        self.net = net.eval()
        self.kind = kind                      # "vit" (CLIP image encoder + linear head) or "cnn" (ResNet-50)
        self.mean, self.std = mean, std       # of the normalisation, to turn an input back into a picture
        self.methods = ["gradcam", "occlusion", "rollout"] if kind == "vit" else ["gradcam", "occlusion"]
        for p in net.parameters():            # nothing is trained here
            p.requires_grad_(False)

    def forward(self, images, half=True):
        """Fake logit of a batch on the GPU. half=True: half precision, as in training and testing."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            if self.kind == "cnn":
                return self.net(images).squeeze(1).float()
            embedding = self.net.visual(images)
        # the small last step in full precision, so tiny changes of the logit are not rounded away
        embedding = embedding.float()
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return self.net.head(embedding).squeeze(1)

    @torch.no_grad()
    def logits(self, images, batch=128):
        """Fake logit of every image, as a numpy array."""
        out = [self.forward(images[i:i + batch].to("cuda")).double().cpu() for i in range(0, len(images), batch)]
        return torch.cat(out).numpy()


# ---- the three methods ---------------------------------------------------------------

def grad_cam(detector, images, batch=32):
    """Grad-CAM maps, shape (images, GRID, GRID). Positive = pushes towards "fake".

    ResNet-50: the feature map is the output of the last convolution block (7 x 7,
    enlarged to GRID x GRID).
    CLIP: the feature map is the 16 x 16 patch tokens that ENTER the last block.
    The tokens that leave the last block cannot be used: CLIP builds its embedding
    from the class token alone, so they have no influence on the logit.
    """
    vit = detector.kind == "vit"
    layer = detector.net.visual.transformer.resblocks[-2] if vit else detector.net.layer4
    kept = {}

    def keep(module, inputs, output):
        """Cut the feature map loose from the layers before it and ask for its gradient."""
        output = output.detach().requires_grad_(True)
        kept["features"] = output
        return output

    hook = layer.register_forward_hook(keep)
    maps = []
    try:
        for start in range(0, len(images), batch):
            # full precision here: half-precision gradients can be rounded to zero
            detector.forward(images[start:start + batch].to("cuda"), half=False).sum().backward()
            features, gradient = kept["features"], kept["features"].grad
            if vit:
                features, gradient = features[:, 1:], gradient[:, 1:]          # without the class token
                weights = gradient.mean(dim=1, keepdim=True)                    # one weight per channel
                cam = F.relu((features * weights).sum(dim=-1)).view(-1, GRID, GRID)
            else:
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((features * weights).sum(dim=1))                   # (images, 7, 7)
                cam = F.interpolate(cam[:, None], size=(GRID, GRID), mode="bilinear", align_corners=False)[:, 0]
            maps.append(cam.detach().float().cpu())
    finally:
        hook.remove()
    return torch.cat(maps).numpy()


@torch.no_grad()
def occlusion(detector, images, batch=128):
    """Occlusion maps, shape (images, GRID, GRID).

    A gray patch of 28 x 28 pixels is put on the image at 15 x 15 = 225 positions.
    For each position the drop of the fake logit is noted. The value of a cell is
    the mean drop over the patches that covered it. Positive = hiding this cell
    makes the image look less fake to the model.
    batch: how many of the 225 copies go through the model at once (speed and GPU
    memory only; a smaller GPU can pass a smaller number).
    """
    positions = GRID - OCCLUSION_WINDOW + 1
    # covered[p] is True where patch number p lies
    covered = torch.zeros(positions * positions, 1, GRID * CELL, GRID * CELL, dtype=torch.bool, device="cuda")
    for p in range(positions * positions):
        i, j = divmod(p, positions)
        covered[p, :, i * CELL:(i + OCCLUSION_WINDOW) * CELL, j * CELL:(j + OCCLUSION_WINDOW) * CELL] = True

    maps = np.zeros((len(images), GRID, GRID), dtype=np.float32)
    for n in range(len(images)):
        image = images[n:n + 1].to("cuda")
        original = detector.logits(image)[0]
        occluded = detector.logits(image * ~covered, batch=batch)   # 225 copies, each with one gray patch (gray = 0)
        drops = (original - occluded).reshape(positions, positions)
        total, count = np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
        for di in range(OCCLUSION_WINDOW):                    # hand each drop to the cells its patch covered
            for dj in range(OCCLUSION_WINDOW):
                total[di:di + positions, dj:dj + positions] += drops
                count[di:di + positions, dj:dj + positions] += 1
        maps[n] = total / count
    return maps


@torch.no_grad()
def attention_rollout(detector, images, batch=64):
    """Attention rollout maps (Abnar and Zuidema, 2020), shape (images, GRID, GRID). CLIP models only.

    In every block each token looks at the other tokens with some weights (the
    attention, averaged over the heads). Half of the identity is added for the
    skip connection, and the matrices of all blocks are multiplied. The row of the
    class token then says how much each image patch feeds into it.

    The map does not use the linear head, so it is the same for "fake" and "real".
    """
    blocks = detector.net.visual.transformer.resblocks
    for block in blocks:
        block.attn.keep_attention = True
    maps = []
    try:
        for start in range(0, len(images), batch):
            detector.forward(images[start:start + batch].to("cuda"))
            joint = None
            for block in blocks:
                attention = block.attn.attention                              # (images, tokens, tokens)
                attention = 0.5 * attention + 0.5 * torch.eye(attention.shape[-1], device="cuda")
                joint = attention if joint is None else attention @ joint
            maps.append(joint[:, 0, 1:].reshape(-1, GRID, GRID).cpu())        # class token row, patches only
    finally:
        for block in blocks:
            block.attn.keep_attention, block.attn.attention = False, None
    return torch.cat(maps).numpy()


METHODS = {"gradcam": grad_cam, "occlusion": occlusion, "rollout": attention_rollout}
METHOD_NAMES = {"gradcam": "Grad-CAM", "occlusion": "occlusion", "rollout": "attention rollout",
                "random": "random map (control)", "center": "center map (control)"}


# ---- the two controls ------------------------------------------------------------------

def random_maps(n_images, seed):
    """One random map per image. Depends only on the seed and the image number."""
    return np.stack([np.random.default_rng([seed, i]).random((GRID, GRID)) for i in range(n_images)]
                    ).astype(np.float32)


def center_maps(n_images):
    """The same map for every image: highest in the middle, falling towards the border."""
    position = np.arange(GRID) - (GRID - 1) / 2
    distance = position[:, None] ** 2 + position[None, :] ** 2
    return np.broadcast_to(-distance, (n_images, GRID, GRID)).astype(np.float32)


# ---- computing in chunks, so a stopped run continues where it was -------------------------

def in_chunks(file, n_images, compute, chunk=40, desc=""):
    """Maps of all images, saved in `file`. compute(start, end) returns the maps of images start..end-1.

    After every chunk the maps so far are saved under a temporary name. A second
    call continues after the last saved chunk, or only reads `file` if it is complete.
    """
    if file.exists():
        return np.load(file)
    part = file.with_name(file.stem + ".part.npy")
    maps = np.load(part) if part.exists() else np.zeros((0, GRID, GRID), dtype=np.float32)
    for start in tqdm(range(len(maps), n_images, chunk), desc=desc, leave=False):
        maps = np.concatenate([maps, compute(start, min(start + chunk, n_images))])
        save_npy_atomic(part, maps)
    os.replace(part, file)
    return maps


# ---- the deletion test ---------------------------------------------------------------------

@torch.no_grad()
def deletion_test(detector, images, maps, seed, desc="deletion test"):
    """Delete the cells each map ranks highest and note the fake logit.

    maps: {map name: array (images, GRID, GRID)}, the methods and the controls.
    Returns a DataFrame with one row per image, map, fill and fraction:
        image, map, fill, fraction, logit_original, logit_deleted
    The cells deleted at 10% are also deleted at 20% and 30% (one ranking per map).
    """
    names = list(maps)
    rows = []
    for n in tqdm(range(len(images)), desc=desc, leave=False, mininterval=5):
        image = images[n:n + 1].to("cuda")
        fills = {"blur": TF.gaussian_blur(image, [BLUR_KERNEL, BLUR_KERNEL], [BLUR_SIGMA, BLUR_SIGMA]),
                 "gray": torch.zeros_like(image)}
        rng = np.random.default_rng([seed, n])                 # decides the order of cells with equal values
        deleted_cells, what = [], []
        for name in names:
            order = np.lexsort((rng.random(GRID * GRID), -maps[name][n].ravel()))   # highest value first
            for fraction in FRACTIONS:
                cells = np.zeros(GRID * GRID, dtype=bool)
                cells[order[:round(fraction * GRID * GRID)]] = True
                deleted_cells.append(cells.reshape(GRID, GRID))
                what.append((name, fraction))
        cells = torch.tensor(np.stack(deleted_cells), device="cuda")
        pixels = cells.repeat_interleave(CELL, dim=1).repeat_interleave(CELL, dim=2)[:, None]   # cell -> pixels
        original = detector.logits(image)[0]
        for fill_name in FILLS:
            deleted = detector.logits(torch.where(pixels, fills[fill_name], image))
            rows += [{"image": n, "map": name, "fill": fill_name, "fraction": fraction,
                      "logit_original": original, "logit_deleted": value}
                     for (name, fraction), value in zip(what, deleted)]
    return pd.DataFrame(rows)


# ---- numbers for table T6 (no model needed, only the saved deletion.csv) -----------------------

def bootstrap_interval(values, seed=42, resamples=2000):
    """95% interval of the mean of `values` (one value per image), by resampling the images."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def faithfulness(deletion, threshold, fill, group):
    """The deletion test of one model, one fill and one group of images, summarised per map.

    deletion   the model's deletion.csv (with the columns label and logit_original)
    threshold  the model's t_95 (src/thresholds.py): a fake image is "detected" if its logit is above it
    group      "detected fakes", "all fakes" or "real images"
    Returns (rows, best control). One row (dict) per map:
        n                    images in the group
        drop_10/20/30        mean drop of the fake logit after deleting that share of the cells
        mean_drop            mean of the three
        over_random          mean advantage over the random map, per image, with a 95% interval
        over_best_control    the same against the better of the two controls
        flips                share of the images that fall below the threshold at 30% (detected fakes only)
    """
    d = deletion[deletion.fill == fill]
    if group == "detected fakes":
        d = d[(d.label == 1) & (d.logit_original > threshold)]
    else:
        d = d[d.label == (1 if group == "all fakes" else 0)]
    names = list(pd.unique(deletion["map"]))
    if d.empty:
        return [{"map": name, "n": 0} for name in names], None

    d = d.assign(drop=d.logit_original - d.logit_deleted)
    drops = d.pivot(index="image", columns=["map", "fraction"], values="drop")
    per_image = {name: drops[name].mean(axis=1) for name in names}          # mean over the three fractions
    best_control = max(CONTROLS, key=lambda c: per_image[c].mean())
    at_30 = d[d.fraction == max(FRACTIONS)].pivot(index="image", columns="map", values="logit_deleted")

    rows = []
    for name in names:
        row = {"map": name, "n": len(drops), "mean_drop": per_image[name].mean()}
        for fraction in FRACTIONS:
            row[f"drop_{round(100 * fraction)}"] = drops[name][fraction].mean()
        for key, control in (("over_random", "random"), ("over_best_control", best_control)):
            advantage = per_image[name] - per_image[control]
            row[key] = (advantage.mean(), *bootstrap_interval(advantage))
        row["flips"] = (at_30[name] <= threshold).mean() if group == "detected fakes" else None
        rows.append(row)
    return rows, best_control


def rank_agreement(maps_a, maps_b):
    """Spearman rank correlation between two maps of the same image, for every image.

    1 = both maps rank the cells in the same order, 0 = no relation. NaN if one
    of the two maps has the same value in every cell.
    """
    out = []
    for a, b in zip(maps_a, maps_b):
        constant = np.ptp(a) == 0 or np.ptp(b) == 0
        out.append(np.nan if constant else spearmanr(a.ravel(), b.ravel())[0])
    return np.array(out)
