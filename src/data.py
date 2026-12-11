"""Loading images, the index, the SD v1.4 split and the saved CLIP features."""
import io
import os
import zlib

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from src import config


def load_index():
    """results/index.csv as a DataFrame (path, generator, split, label)."""
    if not config.INDEX_CSV.exists():
        raise SystemExit("results/index.csv is missing. Run: python scripts/build_index.py")
    return pd.read_csv(config.INDEX_CSV)


def reencode_jpeg(img, quality=config.JPEG_QUALITY):
    """Compress an image to JPEG in memory and decode it again.

    Real images in GenImage are JPEG files and fake ones are PNG files, so a
    detector could cheat by spotting JPEG compression instead of "fakeness".
    Passing EVERY image (real and fake) through the same JPEG step removes that
    difference. Nothing is written to disk.
    """
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def augment(img, path):
    """Blur + JPEG training augmentation of Wang et al. (CVPR 2020), see src/config.py.

    With probability 0.5 the image is blurred (Gaussian, sigma between 0 and 3),
    then with probability 0.5 it is JPEG-compressed again (quality 30 to 100).
    The random numbers depend only on the seed and the image path, so the same
    image always gets the same augmentation, also after a stopped and resumed run.
    """
    rng = np.random.default_rng([config.SEED, zlib.crc32(str(path).encode("utf-8"))])
    if rng.random() < config.AUG_BLUR_PROB:
        sigma = rng.uniform(*config.AUG_BLUR_SIGMA)
        pixels = np.array(img)
        for channel in range(3):                    # blur red, green and blue separately
            pixels[:, :, channel] = gaussian_filter(pixels[:, :, channel], sigma=sigma)
        img = Image.fromarray(pixels)
    if rng.random() < config.AUG_JPEG_PROB:
        low, high = config.AUG_JPEG_QUALITY
        img = reencode_jpeg(img, quality=int(rng.integers(low, high + 1)))
    return img


def augmentation_description():
    """The 'train_augmentation' block in the config of every run that trains with augmentation."""
    return {
        "recipe": "blur + JPEG of Wang et al., CVPR 2020 (our choice, not from the CausalCLIP paper)",
        "applied": "after the jpeg protocol step; one augmented copy of every training image",
        "blur_prob": config.AUG_BLUR_PROB,
        "blur_sigma": list(config.AUG_BLUR_SIGMA),
        "jpeg_prob": config.AUG_JPEG_PROB,
        "jpeg_quality": list(config.AUG_JPEG_QUALITY),
        "seed": config.SEED,
        "training_set": "original + augmented features; the holdout is original features only",
    }


def resize_center_crop(img, size):
    """Resize so the shorter side is `size` pixels, then cut out the central size x size square.

    Small images (BigGAN is 128 px) are enlarged, large ones are reduced, so
    every image reaches the model at the same resolution.
    """
    img = resize_shorter_side(img, size)
    new_width, new_height = img.size
    left, top = (new_width - size) // 2, (new_height - size) // 2
    return img.crop((left, top, left + size, top + size))


def resize_shorter_side(img, size):
    """Resize so the shorter side is `size` pixels. The shape of the image is kept."""
    width, height = img.size
    scale = size / min(width, height)
    new_width, new_height = max(size, round(width * scale)), max(size, round(height * scale))
    return img.resize((new_width, new_height), Image.BICUBIC)


def apply_variant(img, variant, path=None):
    """The extra step of a preprocessing variant (see src/config.py), before any model preprocess.

    `path` is only needed for the augmented training copy (it seeds the random augmentation).
    """
    if variant in ("jpeg_res", "res_only"):
        img = resize_center_crop(img, config.RES_SIZE)
    if variant in ("jpeg", "jpeg_res", config.AUG_VARIANT):
        img = reencode_jpeg(img)
    if variant == config.AUG_VARIANT:               # jpeg protocol step first, then the augmentation
        img = augment(img, path)
    return img


class ImageDataset(Dataset):
    """Returns the preprocessed image tensor for each path, in the given order."""

    def __init__(self, paths, preprocess, variant):
        self.paths = list(paths)        # paths relative to the project root
        self.preprocess = preprocess    # the CLIP preprocess (resize, crop, normalise)
        self.variant = variant          # one of config.VARIANTS, or config.AUG_VARIANT

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = config.ROOT / self.paths[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Cannot read image: {path}") from e
        return self.preprocess(apply_variant(img, self.variant, self.paths[i]))


class LabelledImages(ImageDataset):
    """Like ImageDataset, but returns (image, label, i) so a model can be trained on it (Model C)."""

    def __init__(self, paths, labels, preprocess, variant):
        super().__init__(paths, preprocess, variant)
        self.labels = list(labels)

    def __getitem__(self, i):
        return super().__getitem__(i), int(self.labels[i]), i


class CropDataset(Dataset):
    """Images for a model that is trained on the pixels themselves (Model A, the ResNet-50).

    Every image: variant step (the JPEG step for `jpeg`) -> shorter side resized to
    `resize` pixels -> a crop of `crop` x `crop` pixels.
      train=True   a random crop and a random left-right flip (training)
      train=False  the central crop, no flip (holdout and test)

    Returns (pixels, label, i): pixels are whole numbers 0..255, shape 3 x crop x crop.

    What the DataLoader asks for:
      train=False  an image number i
      train=True   a pair (i, seed). The random crop and flip depend only on this
                   pair, so a stopped and resumed run sees exactly the same crops.
                   The training loop uses a new seed for every epoch.
    """

    def __init__(self, paths, labels, variant, train, resize=256, crop=224):
        self.paths, self.labels = list(paths), list(labels)
        self.variant, self.train = variant, train
        self.resize, self.crop = resize, crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, item):
        i, seed = item if self.train else (item, None)
        path = config.ROOT / self.paths[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Cannot read image: {path}") from e
        img = resize_shorter_side(apply_variant(img, self.variant), self.resize)
        width, height = img.size
        if self.train:
            rng = np.random.default_rng([seed, i])
            left = int(rng.integers(0, width - self.crop + 1))
            top = int(rng.integers(0, height - self.crop + 1))
            flip = rng.random() < 0.5
        else:
            left, top, flip = (width - self.crop) // 2, (height - self.crop) // 2, False
        img = img.crop((left, top, left + self.crop, top + self.crop))
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1)   # height x width x 3 -> 3 x height x width
        return pixels, int(self.labels[i]), i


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


def load_train_features(variant, augmented=False):
    """SD v1.4 train features, divided into train and holdout by results/split_sdv14.csv.

    Returns (X_train, y_train, X_holdout, y_holdout) as numpy arrays.
    augmented=True adds the augmented copy of the TRAIN images to X_train (twice
    as many rows). The holdout is never augmented.
    """
    X, info = load_features(variant, config.TRAIN_GENERATOR, "train")
    split = load_split()
    subset = info.merge(split[["path", "subset"]], on="path", how="left").subset
    if subset.isna().any():
        raise SystemExit("Some training images are missing from results/split_sdv14.csv")
    y = info.label.to_numpy()
    is_train, is_holdout = (subset == "train").to_numpy(), (subset == "holdout").to_numpy()
    X_train, y_train = X[is_train], y[is_train]
    if augmented:
        if variant != config.MAIN_VARIANT:
            raise SystemExit(f"The augmented copy only exists for the {config.MAIN_VARIANT} protocol")
        X_aug, info_aug = load_features(config.AUG_VARIANT, config.TRAIN_GENERATOR, "train")
        assert list(info_aug.path) == list(info.path), "augmented features are in a different order"
        X_train = np.concatenate([X_train, X_aug[is_train]])
        y_train = np.concatenate([y_train, y[is_train]])
    return X_train, y_train, X[is_holdout], y[is_holdout]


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
