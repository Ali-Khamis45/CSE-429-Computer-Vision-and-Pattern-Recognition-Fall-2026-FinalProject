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


def apply_variant(img, variant):
    """The extra step of a preprocessing variant (see src/config.py), before any model preprocess."""
    if variant in ("jpeg_res", "res_only"):
        img = resize_center_crop(img, config.RES_SIZE)
    if variant in ("jpeg", "jpeg_res"):
        img = reencode_jpeg(img)
    return img


class ImageDataset(Dataset):
    """Returns the preprocessed image tensor for each path, in the given order."""

    def __init__(self, paths, preprocess, variant):
        self.paths = list(paths)        # paths relative to the project root
        self.preprocess = preprocess    # the CLIP preprocess (resize, crop, normalise)
        self.variant = variant          # one of config.VARIANTS

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = config.ROOT / self.paths[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Cannot read image: {path}") from e
        return self.preprocess(apply_variant(img, self.variant))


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


def load_train_features(variant):
    """SD v1.4 train features, divided into train and holdout by results/split_sdv14.csv.

    Returns (X_train, y_train, X_holdout, y_holdout) as numpy arrays.
    """
    X, info = load_features(variant, config.TRAIN_GENERATOR, "train")
    split = load_split()
    subset = info.merge(split[["path", "subset"]], on="path", how="left").subset
    if subset.isna().any():
        raise SystemExit("Some training images are missing from results/split_sdv14.csv")
    y = info.label.to_numpy()
    is_train, is_holdout = (subset == "train").to_numpy(), (subset == "holdout").to_numpy()
    return X[is_train], y[is_train], X[is_holdout], y[is_holdout]


def train_data_description():
    """The 'train_data' block that every training script puts in its config."""
    from src import runs   # imported here because runs.py does not need data.py
    split = load_split()
    return {
        "generator": config.TRAIN_GENERATOR,
        "split_file": config.SPLIT_CSV.relative_to(config.ROOT).as_posix(),
        "split_sha1": runs.file_hash(config.SPLIT_CSV),
        "n_train": int((split.subset == "train").sum()),
        "n_holdout": int((split.subset == "holdout").sum()),
    }


def load_split():
    """results/split_sdv14.csv as a DataFrame (path, label, subset = train | holdout)."""
    if not config.SPLIT_CSV.exists():
        raise SystemExit("results/split_sdv14.csv is missing. Run: python scripts/build_index.py")
    return pd.read_csv(config.SPLIT_CSV)
