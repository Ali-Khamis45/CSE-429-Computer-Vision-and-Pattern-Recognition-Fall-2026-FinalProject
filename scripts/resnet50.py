"""Model A: ResNet-50, fine-tuned on the images (the CNN baseline, no CLIP).

A ResNet-50 that was trained on ImageNet gets a new last layer with one output
(fake / real). Then ALL of its layers are trained on the SD v1.4 training images.

What every image goes through (the jpeg protocol, as for the other models):
    1. the JPEG step: re-encoded to JPEG quality 95 in memory, real and fake alike
    2. resized so the shorter side is 256 pixels
    3. training:          a random 224 x 224 crop and a random left-right flip
       holdout and test:  the central 224 x 224 crop
    4. scaled with the ImageNet mean and standard deviation

Training: AdamW, learning rate 1e-4 with a cosine schedule, at most 10 epochs, early
stopping on the holdout accuracy. Mixed precision (fp16) keeps it inside 6 GB of
GPU memory and makes it faster.

Same data, split and rules as the other models: trained on the SD v1.4 train part,
best epoch picked on the holdout, tested on all 8 generators.

Nothing heavy runs twice:
    - last.pt is saved after every epoch; Ctrl+C + --resume continues from there
    - the test scores are saved in runs/<run>/predictions/<generator>.csv; a
      generator that has its file is never computed again

Run:  .venv\\Scripts\\python scripts\\resnet50.py --timing-test   (short speed test, saves nothing)
      .venv\\Scripts\\python scripts\\resnet50.py
      .venv\\Scripts\\python scripts\\resnet50.py --resume        (continue a stopped run)
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config, metrics, runs, trainer
from src.data import CropDataset, load_index, load_split, train_data_description
from src.report import write_results_md
from src.results import save_run_results

RESIZE, CROP = 256, 224
EVAL_BATCH = 128                     # holdout and test batches (no effect on the results)
# the mean and standard deviation the ImageNet weights were trained with (red, green, blue)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

bce = torch.nn.BCEWithLogitsLoss()


def build_model(imagenet_weights):
    """ResNet-50 with one output. imagenet_weights=False when the weights come from a checkpoint."""
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if imagenet_weights else None
    model = torchvision.models.resnet50(weights=weights)   # first time: downloads about 100 MB
    model.fc = torch.nn.Linear(model.fc.in_features, 1)    # new last layer: fake / real
    return model.to("cuda")


def to_model_input(pixels):
    """Pixels 0..255 from the DataLoader -> scaled float image on the GPU."""
    x = pixels.to("cuda", non_blocking=True).float().div(255)
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    return (x - mean) / std


def make_loader(dataset, batch_size, workers, items=None, keep_workers=False):
    """A DataLoader that reads the images in several worker processes.

    items         what to load, in order (None = every image, as stored)
    keep_workers  keep the worker processes alive after a pass over the data.
                  Starting them takes about a minute on Windows, so the loaders
                  that are used once per epoch keep theirs.
    """
    return DataLoader(dataset, batch_size=batch_size, sampler=items, num_workers=workers,
                      pin_memory=True, persistent_workers=keep_workers)


def train_step(model, optimizer, scaler, pixels, labels):
    """One optimizer step in mixed precision. Returns the loss of the batch."""
    y = labels.to("cuda").float()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(to_model_input(pixels)).squeeze(1)
    loss = bce(logits.float(), y)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()    # the scaler keeps small fp16 gradients from becoming zero
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


@torch.no_grad()
def predict(model, loader, desc):
    """The model's output (logit) for every image of the loader's dataset, in the dataset's order."""
    model.eval()
    logits = np.zeros(len(loader.dataset), dtype=np.float64)
    for pixels, _, i in tqdm(loader, desc=desc, leave=False, mininterval=5):
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(to_model_input(pixels)).squeeze(1)
        logits[i.numpy()] = out.float().cpu().numpy()
    return logits


def sigmoid(logits):
    return 1 / (1 + np.exp(-logits))


def split_loaders(cfg, workers):
    """The loaders of the SD v1.4 split (results/split_sdv14.csv).

    Returns (train_loader, train_items, holdout_loader). `train_items` is an empty
    list: before every epoch it is filled with (image number, crop seed) pairs in
    the order of that epoch, and the train loader then loads exactly these.
    """
    split = load_split()
    train_rows, holdout_rows = split[split.subset == "train"], split[split.subset == "holdout"]
    train_set = CropDataset(train_rows.path, train_rows.label, cfg["variant"], train=True,
                            resize=RESIZE, crop=CROP)
    holdout_set = CropDataset(holdout_rows.path, holdout_rows.label, cfg["variant"], train=False,
                              resize=RESIZE, crop=CROP)
    train_items = []
    train_loader = make_loader(train_set, cfg["batch_size"], workers, train_items, keep_workers=True)
    holdout_loader = make_loader(holdout_set, EVAL_BATCH, workers, keep_workers=True)
    return train_loader, train_items, holdout_loader


def make_optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def train(run_dir, cfg, workers, resume):
    """Train with checkpoints, resume and early stopping (the loop is in src/trainer.py)."""
    runs.seed_everything(cfg["seed"])
    train_loader, train_items, holdout_loader = split_loaders(cfg, workers)
    n_train = len(train_loader.dataset)
    holdout_labels = np.array(holdout_loader.dataset.labels)

    model = build_model(imagenet_weights=True)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    # decides the image order and the crops of every epoch; saved in every checkpoint
    order_rng = torch.Generator().manual_seed(cfg["seed"])

    def train_epoch():
        model.train()
        order = torch.randperm(n_train, generator=order_rng).tolist()
        crop_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=order_rng))
        train_items[:] = [(i, crop_seed) for i in order]     # what the train loader loads this epoch
        loss_sum = 0.0
        for pixels, labels, _ in tqdm(train_loader, desc="train", leave=False, mininterval=5):
            loss_sum += train_step(model, optimizer, scaler, pixels, labels) * len(labels)
        return {"train_loss": loss_sum / n_train}

    def evaluate():
        logits = predict(model, holdout_loader, "holdout")
        scores = sigmoid(logits)
        loss = bce(torch.tensor(logits), torch.tensor(holdout_labels, dtype=torch.float64)).item()
        return {"holdout_loss": loss,
                "holdout_accuracy": metrics.accuracy(holdout_labels, scores),
                "holdout_average_precision": metrics.average_precision(holdout_labels, scores)}

    trainer.fit(run_dir, cfg,
                {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler},
                train_epoch, evaluate, resume, generators={"order": order_rng})


def evaluate_run(run_dir, cfg, workers):
    """Test the saved best.pt on all 8 generators.

    The scores of each generator are saved in runs/<run>/predictions/<generator>.csv.
    Only generators without a file are computed (in one pass over their images),
    so a second call only reads the files.
    """
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    folder = run_dir / "predictions"
    folder.mkdir(exist_ok=True)

    missing = [g for g in config.GENERATORS if not (folder / f"{g}.csv").exists()]
    if missing:
        index = load_index()
        rows = index[(index.split == "val") & index.generator.isin(missing)].reset_index(drop=True)
        model = build_model(imagenet_weights=False)
        model.load_state_dict(ckpt["parts"]["model"])
        dataset = CropDataset(rows.path, rows.label, cfg["variant"], train=False,
                              resize=RESIZE, crop=CROP)
        rows["score"] = np.round(sigmoid(predict(model, make_loader(dataset, EVAL_BATCH, workers),
                                                 "test")), 6)
        for generator in missing:
            file = folder / f"{generator}.csv"
            rows.loc[rows.generator == generator, ["path", "label", "score"]].to_csv(
                str(file) + ".tmp", index=False)            # temporary name first, then rename
            os.replace(str(file) + ".tmp", file)

    scores = {}
    for generator in config.GENERATORS:
        saved = pd.read_csv(folder / f"{generator}.csv")
        scores[generator] = (saved.label.to_numpy(), saved.score.to_numpy())
    table = metrics.generator_table("resnet50", scores)
    save_run_results(run_dir, cfg, table, ckpt["epoch"])
    return table


def timing_test(cfg, workers):
    """Train on a small part of the data, measure the speed, print the expected run time.

    Nothing is saved and no run folder is made.
    """
    runs.seed_everything(cfg["seed"])
    train_loader, train_items, holdout_loader = split_loaders(cfg, workers)
    n_train, n_holdout = len(train_loader.dataset), len(holdout_loader.dataset)
    model = build_model(imagenet_weights=True)
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda")

    # ---- training speed: 160 batches, the first 10 are warm-up and not counted ----
    warmup, n_batches = 10, 160
    train_items[:] = [(i, 0) for i in torch.randperm(n_train)[:n_batches * cfg["batch_size"]].tolist()]
    model.train()
    start = time.time()
    for b, (pixels, labels, _) in enumerate(train_loader):
        if b == 0:
            loader_start = time.time() - start     # time to start the worker processes
        if b == warmup:
            torch.cuda.synchronize()
            counted_start, counted = time.time(), 0
        train_step(model, optimizer, scaler, pixels, labels)
        if b >= warmup:
            counted += len(labels)
    torch.cuda.synchronize()
    train_speed = counted / (time.time() - counted_start)

    # ---- holdout: the whole holdout twice; the second pass has no start-up time ----
    predict(model, holdout_loader, "holdout")
    start = time.time()
    predict(model, holdout_loader, "holdout")
    holdout_seconds = time.time() - start

    # ---- test speed: 100 images of every generator ----
    index = load_index()
    rows = index[index.split == "val"].groupby("generator").sample(n=100, random_state=config.SEED)
    test_set = CropDataset(rows.path, rows.label, cfg["variant"], train=False, resize=RESIZE, crop=CROP)
    start = time.time()
    predict(model, make_loader(test_set, EVAL_BATCH, workers), "test")
    test_speed = len(test_set) / max(time.time() - start - loader_start, 1e-6)
    n_test = int((index.split == "val").sum())

    epoch_seconds = n_train / train_speed + holdout_seconds
    startup_seconds = 2 * loader_start             # the train loader and the holdout loader, once
    test_seconds = loader_start + n_test / test_speed
    total = startup_seconds + cfg["epochs"] * epoch_seconds + test_seconds
    print(f"\nTiming test (batch size {cfg['batch_size']}, {workers} workers, fp16):")
    print(f"  training speed        {train_speed:6.0f} images per second")
    print(f"  starting a loader     {loader_start:6.0f} s (3 times per run)")
    print(f"  holdout pass          {holdout_seconds:6.0f} s ({n_holdout} images)")
    print(f"  one epoch             {epoch_seconds / 60:6.1f} min ({n_train} training images + holdout pass)")
    print(f"  test pass             {test_seconds / 60:6.1f} min ({n_test} images, {test_speed:.0f} per second)")
    print(f"  whole run, {cfg['epochs']} epochs  {total / 60:6.1f} min (less if early stopping ends it sooner)")
    print(f"  GPU memory used       {torch.cuda.max_memory_reserved() / 1024**3:6.1f} GB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=config.MAIN_VARIANT, choices=config.VARIANTS)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3,
                        help="stop after this many epochs without a better holdout accuracy")
    parser.add_argument("--workers", type=int, default=8,
                        help="processes that load images (changes the speed, not the results)")
    parser.add_argument("--timing-test", action="store_true",
                        help="measure the speed on a few batches and print the expected run time")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run from last.pt")
    parser.add_argument("--force", action="store_true", help="start a new run even if one exists")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")

    # Every setting of the experiment. Its hash decides whether an old run is reused.
    cfg = {
        "model": "resnet50",
        "variant": args.variant,
        "backbone": "torchvision ResNet-50, ImageNet weights (IMAGENET1K_V1), all layers trained",
        "head": "last layer replaced by one output (fake / real)",
        "train_preprocess": f"variant step, shorter side to {RESIZE} (bicubic), random {CROP} crop, "
                            f"left-right flip with probability 0.5",
        "test_preprocess": f"variant step, shorter side to {RESIZE} (bicubic), center {CROP} crop",
        "normalisation": "ImageNet mean and standard deviation",
        "optimizer": "adamw",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "cosine",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "precision": "fp16 (autocast with gradient scaling)",
        "seed": config.SEED,
        "selection_metric": "holdout accuracy",
        "train_data": train_data_description(),
    }

    if args.timing_test:
        timing_test(cfg, args.workers)
        return

    run_dir, action = trainer.find_or_create_run(cfg, args.resume, args.force)
    if action != "skip":
        train(run_dir, cfg, args.workers, resume=(action == "resume"))

    table = evaluate_run(run_dir, cfg, args.workers)
    print("\nAccuracy and average precision per generator (fractions, random guess = 0.5):")
    print(table.drop(columns="classifier").round(4).to_string(index=False))
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
