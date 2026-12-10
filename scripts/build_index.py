"""Step 1: list every image in dataset/ and fix the train / holdout split.

Writes:
  results/index.csv        path, generator, split, label   (label 1 = fake, 0 = real)
  results/split_sdv14.csv  path, label, subset             (subset = train | holdout)

The dataset is only read, never changed.
Run:  .venv\\Scripts\\python scripts\\build_index.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd

from src import config


def find_images(generator_dir):
    """Yield (split, class_name, file) for images in any train|val / ai|nature folder.

    The folders are searched at any depth, because some copies of GenImage
    have an extra folder level inside the generator folder.
    """
    for dirpath, _, filenames in os.walk(generator_dir):
        folder = Path(dirpath)
        if folder.name in config.LABELS and folder.parent.name in ("train", "val"):
            for name in filenames:
                if Path(name).suffix.lower() in config.IMAGE_EXTENSIONS:
                    yield folder.parent.name, folder.name, folder / name


def build_index():
    rows = []
    for folder_name, generator in config.GENERATOR_FOLDERS.items():
        generator_dir = config.DATASET_DIR / folder_name
        if not generator_dir.is_dir():
            raise SystemExit(f"Missing dataset folder: {generator_dir}")
        for split, class_name, file in find_images(generator_dir):
            rows.append({
                "path": file.relative_to(config.ROOT).as_posix(),  # relative, so it works on any PC
                "generator": generator,
                "split": split,
                "label": config.LABELS[class_name],
            })
    df = pd.DataFrame(rows)

    # Fixed order: inside each (generator, split) the real and fake images
    # alternate (real, fake, real, fake, ...). Every chunk of 2,000 images
    # used by the feature extraction then holds both classes.
    df = df.sort_values(["generator", "split", "label", "path"])
    df["rank"] = df.groupby(["generator", "split", "label"]).cumcount()
    df = df.sort_values(["generator", "split", "rank", "label"]).drop(columns="rank")
    return df.reset_index(drop=True)


def check_counts(df):
    """Print images per generator/split/label and compare with the expected numbers."""
    counts = df.groupby(["generator", "split", "label"]).size()
    ok = True
    print(f"{'generator':12s} {'split':6s} {'real (0)':>9s} {'fake (1)':>9s}  check")
    for (generator, split), expected in config.EXPECTED_PER_CLASS.items():
        real = int(counts.get((generator, split, 0), 0))
        fake = int(counts.get((generator, split, 1), 0))
        good = real == expected and fake == expected
        ok = ok and good
        print(f"{generator:12s} {split:6s} {real:9d} {fake:9d}  "
              f"{'ok' if good else f'EXPECTED {expected} per class'}")
    # anything in the index that we did not expect at all
    for generator, split in sorted(set(zip(df.generator, df.split))):
        if (generator, split) not in config.EXPECTED_PER_CLASS:
            ok = False
            print(f"{generator:12s} {split:6s}  UNEXPECTED folder")
    print(f"total images: {len(df)}")
    return ok


def build_split(df):
    """Hold out 2,000 real + 2,000 fake SD v1.4 train images (stratified, seed 42)."""
    train = df[(df.generator == config.TRAIN_GENERATOR) & (df.split == "train")]
    rng = np.random.RandomState(config.SEED)
    parts = []
    for label in (0, 1):
        paths = np.array(sorted(train[train.label == label].path))
        chosen = set(rng.permutation(len(paths))[:config.HOLDOUT_PER_CLASS])
        subset = ["holdout" if i in chosen else "train" for i in range(len(paths))]
        parts.append(pd.DataFrame({"path": paths, "label": label, "subset": subset}))
    return pd.concat(parts).sort_values("path").reset_index(drop=True)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)

    df = build_index()
    if not check_counts(df):
        raise SystemExit("Counts do not match. index.csv was NOT written.")
    df.to_csv(config.INDEX_CSV, index=False)
    print(f"wrote {config.INDEX_CSV.relative_to(config.ROOT)}")

    # The split file is shared by every model, so it is created once and then kept.
    if config.SPLIT_CSV.exists():
        split = pd.read_csv(config.SPLIT_CSV)
        train_paths = set(df[(df.generator == config.TRAIN_GENERATOR) & (df.split == "train")].path)
        if set(split.path) != train_paths:
            raise SystemExit("split_sdv14.csv does not match the SD v1.4 train images. "
                             "Delete it to rebuild (this changes the split for every model).")
        print(f"kept existing {config.SPLIT_CSV.relative_to(config.ROOT)}")
    else:
        split = build_split(df)
        split.to_csv(config.SPLIT_CSV, index=False)
        print(f"wrote {config.SPLIT_CSV.relative_to(config.ROOT)}")
    print("split (rows = subset, columns = label):")
    print(split.groupby(["subset", "label"]).size().unstack())


if __name__ == "__main__":
    main()
