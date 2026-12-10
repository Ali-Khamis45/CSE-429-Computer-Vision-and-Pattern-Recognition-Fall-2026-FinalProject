"""Loading images, the index, the SD v1.4 split and the saved CLIP features."""
import io
import os

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src import config


def load_index():
    """results/index.csv as a DataFrame (path, generator, split, label)."""
    if not config.INDEX_CSV.exists():
        raise SystemExit("results/index.csv is missing. Run: python scripts/build_index.py")
    return pd.read_csv(config.INDEX_CSV)


def reencode_jpeg(img):
    """Compress an image to JPEG in memory and decode it again.

    Real images in GenImage are JPEG files and fake ones are PNG files, so a
    detector could cheat by spotting JPEG compression instead of "fakeness".
    Passing EVERY image (real and fake) through the same JPEG step removes that
    difference. Nothing is written to disk.
    """
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=config.JPEG_QUALITY)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def resize_center_crop(img, size):
    """Resize so the shorter side is `size` pixels, then cut out the central size x size square.

    Small images (BigGAN is 128 px) are enlarged, large ones are reduced, so
    every image reaches the model at the same resolution.
    """
    width, height = img.size
    scale = size / min(width, height)
    new_width, new_height = max(size, round(width * scale)), max(size, round(height * scale))
    img = img.resize((new_width, new_height), Image.BICUBIC)
    left, top = (new_width - size) // 2, (new_height - size) // 2
    return img.crop((left, top, left + size, top + size))


class ImageDataset(Dataset):
    """Returns the preprocessed image tensor for each path, in the given order."""

    def __init__(self, paths, preprocess, variant):
        self.paths = list(paths)        # paths relative to the project root
        self.preprocess = preprocess    # the CLIP preprocess (resize, crop, normalise)
        self.variant = variant          # "orig", "jpeg" or "jpeg_res" (see src/config.py)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = config.ROOT / self.paths[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Cannot read image: {path}") from e
        if self.variant == "jpeg_res":
            img = resize_center_crop(img, config.RES_SIZE)
        if self.variant in ("jpeg", "jpeg_res"):
            img = reencode_jpeg(img)
        return self.preprocess(img)


def save_npy_atomic(path, array):
    """Save under a temporary name, then rename.

    If the program is killed while writing, only the temporary file is broken,
    so a file with the real name is always complete.
    """
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def features_dir(variant, generator, split):
    return config.FEATURES_DIR / variant / generator / split


def load_features(variant, generator, split):
    """Return (X, info): X is the (n, 768) embedding matrix, info has path and label per row."""
    folder = features_dir(variant, generator, split)
    npy, csv = folder / "all.npy", folder / "all.csv"
    if not npy.exists():
        raise SystemExit(f"Missing {npy}. Run: python scripts/extract_clip.py")
    X = np.load(npy)
    info = pd.read_csv(csv)
    assert len(X) == len(info), f"{npy} and {csv} have different lengths"
    return X, info


def load_split():
    """results/split_sdv14.csv as a DataFrame (path, label, subset = train | holdout)."""
    if not config.SPLIT_CSV.exists():
        raise SystemExit("results/split_sdv14.csv is missing. Run: python scripts/build_index.py")
    return pd.read_csv(config.SPLIT_CSV)
