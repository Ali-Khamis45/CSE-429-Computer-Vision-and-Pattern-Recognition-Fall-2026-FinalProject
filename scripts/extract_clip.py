"""Step 2: turn every image into a CLIP ViT-L/14 embedding and save it.

Two variants are saved separately:
  orig  the standard CLIP preprocess
  jpeg  every image (real AND fake) is first re-encoded to JPEG quality 95 in memory

Output, one folder per (variant, generator, split):
  features/<variant>/<generator>/<split>/part_000.npy, part_001.npy, ...  2,000 images each
  features/<variant>/<generator>/<split>/all.npy   all parts merged, L2-normalised, float32
  features/<variant>/<generator>/<split>/all.csv   path and label of each row of all.npy

Safe to stop and rerun: parts that already exist are skipped and the run
continues from the first missing part.

Run:  .venv\\Scripts\\python scripts\\extract_clip.py
      .venv\\Scripts\\python scripts\\extract_clip.py --max-chunks 1   (short speed test)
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


def extract_group(model, preprocess, variant, rows, args, state):
    """Extract one (variant, generator, split). Returns False if stopped by --max-chunks."""
    generator, split = rows.generator.iloc[0], rows.split.iloc[0]
    folder = features_dir(variant, generator, split)
    folder.mkdir(parents=True, exist_ok=True)
    all_npy, all_csv = folder / "all.npy", folder / "all.csv"
    name = f"{variant}/{generator}/{split}"
    n = len(rows)
    n_chunks = math.ceil(n / config.CHUNK_SIZE)

    def part(i):
        return folder / f"part_{i:03d}.npy"

    # all.csv records which image is in which row. If the index changed since
    # the first run, the saved parts no longer match and must not be reused.
    if all_csv.exists():
        if list(pd.read_csv(all_csv).path) != list(rows.path):
            raise SystemExit(f"{all_csv} does not match results/index.csv. "
                             f"Delete the folder {folder} and run again.")
    else:
        rows.to_csv(str(all_csv) + ".tmp", index=False)
        os.replace(str(all_csv) + ".tmp", all_csv)

    if all_npy.exists():
        print(f"{name}: already done, skipping")
        return True

    # ---- extract the missing parts, starting at the first missing one ----
    first_missing = next((i for i in range(n_chunks) if not part(i).exists()), n_chunks)
    if first_missing < n_chunks:
        if first_missing > 0:
            print(f"{name}: resuming at part {first_missing} of {n_chunks}")
        start = first_missing * config.CHUNK_SIZE
        dataset = ImageDataset(rows.path.iloc[start:], preprocess, variant)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                            shuffle=False, pin_memory=True)
        pending = np.zeros((0, 768), dtype=np.float32)   # embeddings not yet written to a part
        chunk_id = first_missing
        chunk_start = time.time()
        bar = tqdm(total=n - start, desc=name, unit="img")
        for images in loader:
            pending = np.concatenate([pending, encode_safely(model, images, state)])
            bar.update(len(images))
            while len(pending) >= config.CHUNK_SIZE:
                save_npy_atomic(part(chunk_id), pending[:config.CHUNK_SIZE])
                pending = pending[config.CHUNK_SIZE:]
                speed = config.CHUNK_SIZE / (time.time() - chunk_start)
                bar.write(f"{name}: saved part {chunk_id:03d} ({speed:.0f} img/s)")
                chunk_id += 1
                chunk_start = time.time()
                state["chunks_written"] += 1
                if args.max_chunks and state["chunks_written"] >= args.max_chunks:
                    bar.close()
                    return False
        if len(pending) > 0:                              # last, smaller part
            save_npy_atomic(part(chunk_id), pending)
        bar.close()

    # ---- merge the parts into all.npy and check the size ----
    merged = np.concatenate([np.load(part(i)) for i in range(n_chunks)])
    if len(merged) != n:
        raise SystemExit(f"{name}: parts hold {len(merged)} rows but the index has {n}. "
                         f"Delete the folder {folder} and run again.")
    save_npy_atomic(all_npy, merged)
    print(f"{name}: merged {n} embeddings into all.npy")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=config.VARIANTS, choices=config.VARIANTS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=0,
                        help="stop each variant after this many new parts (0 = no limit)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")
    torch.manual_seed(config.SEED)

    # Frozen CLIP ViT-L/14 with the OpenAI weights, in half precision (fp16).
    # The weights (about 0.9 GB) are downloaded the first time only.
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, precision="fp16", device="cuda")
    model.eval()

    index = load_index()
    # the training generator goes first, then the 8 test sets
    groups = [(config.TRAIN_GENERATOR, "train")] + [(g, "val") for g in config.GENERATORS]

    for variant in args.variants:
        state = {"gpu_batch": args.batch_size, "chunks_written": 0}
        for generator, split in groups:
            rows = index[(index.generator == generator) & (index.split == split)]
            if not extract_group(model, preprocess, variant, rows, args, state):
                print(f"{variant}: stopped after {args.max_chunks} part(s) because of --max-chunks")
                break
    print("done")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
