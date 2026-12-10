"""Step 2: turn every image into a CLIP ViT-L/14 embedding and save it.

Two variants are saved separately:
  orig  the standard CLIP preprocess
  jpeg  every image (real AND fake) is first re-encoded to JPEG quality 95 in memory

Output, one folder per (variant, generator, split):
  features/<variant>/<generator>/<split>/part_000.npy, part_001.npy, ...  2,000 images each
  features/<variant>/<generator>/<split>/all.npy   all parts merged, L2-normalised, float32
  features/<variant>/<generator>/<split>/all.csv   path and label of each row of all.npy

Safe to stop and rerun: parts that already exist are skipped, only the
missing parts are computed.

Run:  .venv\\Scripts\\python scripts\\extract_clip.py
      .venv\\Scripts\\python scripts\\extract_clip.py --max-chunks 1   (short speed test)
      .venv\\Scripts\\python scripts\\extract_clip.py --variants jpeg_aug
          (the augmented copy of the SD v1.4 training images, see src/config.py)
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

# The CLIP weights are public. Do not send a saved Hugging Face login with the
# download: an expired login makes the download fail with "401 Unauthorized".
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import open_clip
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data import ImageDataset, features_dir, load_index, save_npy_atomic


@torch.no_grad()
def encode(model, images, gpu_batch):
    """Embed a batch of images. Returns L2-normalised float32 embeddings as numpy."""
    out = []
    for i in range(0, len(images), gpu_batch):
        x = images[i:i + gpu_batch].to("cuda").half()       # fp16 input for the fp16 model
        feats = model.encode_image(x).float()               # back to float32
        feats = feats / feats.norm(dim=-1, keepdim=True)    # L2-normalise
        out.append(feats.cpu())
    return torch.cat(out).numpy()


def encode_safely(model, images, state):
    """Like encode(), but halves the GPU batch size when the GPU runs out of memory."""
    while True:
        try:
            return encode(model, images, state["gpu_batch"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if state["gpu_batch"] == 1:
                raise
            state["gpu_batch"] //= 2
            print(f"\nGPU out of memory, continuing with batch size {state['gpu_batch']}")


def part_file(folder, i):
    return folder / f"part_{i:03d}.npy"


def missing_parts(folder, rows):
    """List the parts of one (generator, split) that are not on disk yet.

    Each entry is (part file, image paths of that part). Also writes all.csv,
    which records which image is in which row.
    """
    folder.mkdir(parents=True, exist_ok=True)
    all_csv = folder / "all.csv"
    # If the index changed since the first run, saved parts no longer match it.
    if all_csv.exists():
        if list(pd.read_csv(all_csv).path) != list(rows.path):
            raise SystemExit(f"{all_csv} does not match results/index.csv. "
                             f"Delete the folder {folder} and run again.")
    else:
        rows.to_csv(str(all_csv) + ".tmp", index=False)
        os.replace(str(all_csv) + ".tmp", all_csv)

    if (folder / "all.npy").exists():
        return []
    todo = []
    for i in range(math.ceil(len(rows) / config.CHUNK_SIZE)):
        if not part_file(folder, i).exists():
            paths = rows.path.iloc[i * config.CHUNK_SIZE:(i + 1) * config.CHUNK_SIZE]
            todo.append((part_file(folder, i), list(paths)))
    return todo


def merge_parts(folder, n_rows):
    """Join all parts into all.npy, if every part is there and the size is right."""
    if (folder / "all.npy").exists():
        return
    parts = [part_file(folder, i) for i in range(math.ceil(n_rows / config.CHUNK_SIZE))]
    if not all(p.exists() for p in parts):
        return                                      # not finished yet (--max-chunks)
    merged = np.concatenate([np.load(p) for p in parts])
    if len(merged) != n_rows:
        raise SystemExit(f"{folder}: parts hold {len(merged)} rows but the index has {n_rows}. "
                         f"Delete the folder and run again.")
    save_npy_atomic(folder / "all.npy", merged)
    print(f"merged {n_rows} embeddings into {(folder / 'all.npy').relative_to(config.ROOT)}")


def extract_variant(model, preprocess, variant, groups, args):
    """Compute every missing part of one variant, then merge the finished folders."""
    # ---- 1. which parts are still missing? ----
    todo = []
    for folder, rows in groups:
        todo += missing_parts(folder, rows)
    total_parts = sum(math.ceil(len(rows) / config.CHUNK_SIZE) for _, rows in groups)
    print(f"{variant}: {total_parts - len(todo)} of {total_parts} parts already done")
    if args.max_chunks:
        todo = todo[:args.max_chunks]

    # ---- 2. one pass over the images of all missing parts ----
    # (One DataLoader for the whole variant: starting its worker processes
    #  takes about 40 s on Windows, so we do it once and not once per folder.)
    if todo:
        paths = [p for _, part_paths in todo for p in part_paths]
        loader = DataLoader(ImageDataset(paths, preprocess, variant), batch_size=args.batch_size,
                            num_workers=args.workers, shuffle=False, pin_memory=True)
        state = {"gpu_batch": args.batch_size}
        pending = np.zeros((0, 768), dtype=np.float32)   # embeddings not yet written to a part
        next_part = 0
        part_start = time.time()
        bar = tqdm(total=len(paths), desc=variant, unit="img")
        for images in loader:
            pending = np.concatenate([pending, encode_safely(model, images, state)])
            bar.update(len(images))
            # write every part that is complete
            while next_part < len(todo) and len(pending) >= len(todo[next_part][1]):
                file, part_paths = todo[next_part]
                save_npy_atomic(file, pending[:len(part_paths)])
                pending = pending[len(part_paths):]
                speed = len(part_paths) / (time.time() - part_start)
                bar.write(f"saved {file.relative_to(config.FEATURES_DIR)} ({speed:.0f} img/s)")
                part_start = time.time()
                next_part += 1
        bar.close()

    # ---- 3. merge ----
    for folder, rows in groups:
        merge_parts(folder, len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=config.VARIANTS,
                        choices=config.VARIANTS + [config.AUG_VARIANT])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=0,
                        help="compute at most this many parts per variant (0 = no limit)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")
    torch.manual_seed(config.SEED)

    # Frozen CLIP ViT-L/14 with the OpenAI weights, in half precision (fp16).
    # The weights (about 1.7 GB) are downloaded the first time only.
    # force_quick_gelu: the OpenAI weights were trained with the "QuickGELU"
    # activation; without this flag open_clip builds the model with a different
    # activation and the embeddings are wrong.
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, precision="fp16", device="cuda",
        force_quick_gelu=True)
    model.eval()

    index = load_index()
    # the training generator goes first, then the 8 test sets
    names = [(config.TRAIN_GENERATOR, "train")] + [(g, "val") for g in config.GENERATORS]

    for variant in args.variants:
        # the augmented copy (--variants jpeg_aug) exists for the training images only
        variant_names = names[:1] if variant == config.AUG_VARIANT else names
        groups = [(features_dir(variant, generator, split),
                   index[(index.generator == generator) & (index.split == split)])
                  for generator, split in variant_names]
        extract_variant(model, preprocess, variant, groups, args)
    print("done")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
