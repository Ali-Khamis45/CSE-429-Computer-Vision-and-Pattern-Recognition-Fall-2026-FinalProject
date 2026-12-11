"""Model C: CLIP ViT-L/14 image encoder + LoRA (rank 8) + linear head, trained on the images.

Model B keeps CLIP frozen and only trains a linear layer on its embedding. Model C
has the same linear layer, but CLIP itself can also change a little: small LoRA
matrices are added to the attention of every block (see src/lora.py) and trained
together with the head. LoRA starts at zero, so at the start Model C sees exactly
the features of Model B.

Images: the jpeg protocol step, then the standard CLIP preprocess, exactly as for
the saved features of Model B. No augmentation. So B and C differ only by LoRA.

Training: AdamW, learning rate 1e-4 for LoRA and 1e-2 for the head, cosine
schedule, at most 5 epochs. Mixed precision (fp16) and gradient checkpointing keep
it inside 6 GB of GPU memory (without checkpointing only batch size 8 fits).

One epoch takes about 20 minutes, so the holdout is checked 4 times per epoch:
    - after every check: last.pt is saved (Ctrl+C + --resume loses at most ~5 minutes)
    - best.pt is the check with the best holdout accuracy
    - early stopping: 4 checks (one epoch) without a better holdout accuracy
In train_log.csv one row is one check; the column epochs_seen says where it is.

ANALYSIS ONLY: after every full epoch the model is also tested on the 8 test
generators and the numbers go to runs/<run>/test_per_epoch.csv. They show whether
longer training on SD v1.4 hurts the other generators. They are NEVER used to
choose the checkpoint; that is done on the holdout alone.

Run:  .venv\\Scripts\\python scripts\\clip_lora.py --timing-test   (short speed test, saves nothing)
      .venv\\Scripts\\python scripts\\clip_lora.py
      .venv\\Scripts\\python scripts\\clip_lora.py --resume        (continue a stopped run)
"""
import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

from src import config, metrics, plots, runs, trainer
from src.data import LabelledImages, load_index, load_split, train_data_description
from src.lora import TrainableWeights, add_lora
from src.report import load_finished_runs, main_run, write_results_md
from src.results import save_run_results

EVAL_BATCH = 64                      # holdout and test batches (no effect on the results)
bce = torch.nn.BCEWithLogitsLoss()


class ClipLoRA(torch.nn.Module):
    """CLIP image encoder with LoRA, followed by a linear head. Output: one logit per image."""

    def __init__(self, visual, rank, alpha):
        super().__init__()
        add_lora(visual, rank, alpha)                # freezes CLIP, adds the trainable LoRA weights
        # Gradient checkpointing: do not keep the values inside all 24 blocks for
        # the backward pass, compute them again block by block. Slower, much less memory.
        visual.set_grad_checkpointing(True)
        self.visual = visual
        self.head = torch.nn.Linear(visual.output_dim, 1)

    def forward(self, images):
        embedding = self.visual(images).float()
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)   # L2-normalised, as for Model B
        return self.head(embedding).squeeze(1)


def build_model(cfg):
    """Returns (model on the GPU, the CLIP preprocess). The weights are already on disk from step 2."""
    # force_quick_gelu: see scripts/extract_clip.py
    clip, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device="cpu", force_quick_gelu=True)
    model = ClipLoRA(clip.visual.float(), cfg["lora_rank"], cfg["lora_alpha"])   # the text encoder is not used
    return model.to("cuda"), preprocess


def make_data(cfg, preprocess, workers):
    """The images and the two loaders.

    train loader  the SD v1.4 train images
    eval loader   everything that is only evaluated: the holdout images and the
                  test images of the 8 generators (`eval_rows.part` says which)

    Each loader has a list of image numbers (`train_items`, `eval_items`). Before
    a pass over the data the list is filled with the images to load, in order.
    The worker processes stay alive between passes: starting them takes about a
    minute on Windows.
    """
    split, index = load_split(), load_index()
    train_rows = split[split.subset == "train"]
    holdout_rows = split[split.subset == "holdout"].assign(part="holdout")
    test_rows = index[index.split == "val"].assign(part=lambda rows: rows.generator)
    eval_rows = pd.concat([holdout_rows, test_rows], ignore_index=True)[["path", "label", "part"]]

    def loader(rows, batch_size, items):
        dataset = LabelledImages(rows.path, rows.label, preprocess, cfg["variant"])
        return DataLoader(dataset, batch_size=batch_size, sampler=items, num_workers=workers,
                          pin_memory=True, persistent_workers=True)

    data = SimpleNamespace(n_train=len(train_rows), eval_rows=eval_rows, train_items=[], eval_items=[])
    data.train_loader = loader(train_rows, cfg["batch_size"], data.train_items)
    data.eval_loader = loader(eval_rows, EVAL_BATCH, data.eval_items)
    return data


def make_optimizer(model, cfg):
    """AdamW with two learning rates: a small one for LoRA, the one of Model B for the head."""
    lora = [p for name, p in model.visual.named_parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": lora, "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]},
        {"params": model.head.parameters(), "lr": cfg["head_lr"], "weight_decay": 0.0},
    ])


def train_step(model, optimizer, scaler, images, labels):
    """One optimizer step in mixed precision. Returns the loss of the batch."""
    y = labels.to("cuda").float()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(images.to("cuda", non_blocking=True))
    loss = bce(logits.float(), y)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()    # the scaler keeps small fp16 gradients from becoming zero
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


@torch.no_grad()
def predict(model, data, which, desc):
    """The model's output (logit) for the rows `which` of data.eval_rows, in that order."""
    model.eval()
    which = [int(i) for i in which]
    data.eval_items[:] = which
    logits = np.zeros(len(data.eval_rows), dtype=np.float64)
    for images, _, i in tqdm(data.eval_loader, desc=desc, leave=False, mininterval=5):
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(images.to("cuda", non_blocking=True))
        logits[i.numpy()] = out.float().cpu().numpy()
    return logits[which]


def sigmoid(logits):
    return 1 / (1 + np.exp(-logits))


def rows_of(data, part):
    """Row numbers in data.eval_rows of one part ("holdout" or a generator name)."""
    return np.flatnonzero((data.eval_rows.part == part).to_numpy())


def test_scores(model, data, generators):
    """One pass over the test images of `generators`. Returns {generator: (paths, labels, scores)}."""
    which = np.concatenate([rows_of(data, g) for g in generators])
    scores = pd.Series(sigmoid(predict(model, data, which, "test")), index=which)
    return {g: (data.eval_rows.path[rows_of(data, g)].to_numpy(),
                data.eval_rows.label[rows_of(data, g)].to_numpy(),
                scores[rows_of(data, g)].to_numpy()) for g in generators}


def save_test_per_epoch(run_dir, epoch, model, data):
    """ANALYSIS ONLY: test the current model on the 8 generators, add the numbers to test_per_epoch.csv.

    Nothing in the training reads this file. The checkpoint is chosen on the holdout.
    """
    scores = test_scores(model, data, config.GENERATORS)
    table = metrics.generator_table("clip_lora", {g: scores[g][1:] for g in config.GENERATORS})
    rows = table.drop(columns="classifier").round({"accuracy": 4, "average_precision": 4})
    rows.insert(0, "epoch", epoch)
    file = run_dir / "test_per_epoch.csv"
    if file.exists():                # after --resume an epoch can be tested a second time
        old = pd.read_csv(file)
        rows = pd.concat([old[old.epoch < epoch], rows])
    rows.to_csv(str(file) + ".tmp", index=False)        # temporary name first, then rename
    os.replace(str(file) + ".tmp", file)


def train(run_dir, cfg, model, data, resume):
    """Train with checkpoints, resume and early stopping (the loop is in src/trainer.py).

    One round of the trainer's loop is one CHECK: a quarter of an epoch of training,
    then the holdout.
    """
    checks_per_epoch = cfg["checks_per_epoch"]
    max_checks = cfg["epochs"] * checks_per_epoch
    # where each quarter of an epoch starts and ends in the epoch's image order
    bounds = [round(data.n_train * k / checks_per_epoch) for k in range(checks_per_epoch + 1)]
    holdout = rows_of(data, "holdout")
    holdout_labels = data.eval_rows.label[holdout].to_numpy()

    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_checks)
    scaler = torch.amp.GradScaler("cuda")

    def train_epoch():
        check = scheduler.last_epoch            # number of finished checks (also right after --resume)
        epoch, quarter = divmod(check, checks_per_epoch)
        # the image order of this epoch depends only on the seed and the epoch number
        order = torch.randperm(data.n_train,
                               generator=torch.Generator().manual_seed(cfg["seed"] * 1000 + epoch)).tolist()
        data.train_items[:] = order[bounds[quarter]:bounds[quarter + 1]]
        model.train()
        loss_sum = 0.0
        for images, labels, _ in tqdm(data.train_loader, desc="train", leave=False, mininterval=5):
            loss_sum += train_step(model, optimizer, scaler, images, labels) * len(labels)
        return {"epochs_seen": (check + 1) / checks_per_epoch,
                "train_loss": loss_sum / len(data.train_items)}

    def evaluate():
        logits = predict(model, data, holdout, "holdout")
        scores = sigmoid(logits)
        loss = bce(torch.tensor(logits), torch.tensor(holdout_labels, dtype=torch.float64)).item()
        numbers = {"holdout_loss": loss,
                   "holdout_accuracy": metrics.accuracy(holdout_labels, scores),
                   "holdout_average_precision": metrics.average_precision(holdout_labels, scores)}
        check = scheduler.last_epoch            # the trainer has already counted this check
        if check % checks_per_epoch == 0:       # a full epoch is done: test numbers, analysis only
            save_test_per_epoch(run_dir, check // checks_per_epoch, model, data)
        return numbers                          # only the holdout numbers go back to the trainer

    trainer.fit(run_dir, cfg,
                {"weights": TrainableWeights(model), "optimizer": optimizer,
                 "scheduler": scheduler, "scaler": scaler},
                train_epoch, evaluate, resume,
                max_epochs=max_checks, patience=cfg["patience_checks"], unit="check")


def evaluate_run(run_dir, cfg, model, data):
    """Test the saved best.pt on all 8 generators.

    The scores of each generator are saved in runs/<run>/predictions/<generator>.csv.
    Only generators without a file are computed, so a second call only reads the
    files (model and data can then be None).
    """
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
    folder = run_dir / "predictions"
    folder.mkdir(exist_ok=True)

    missing = [g for g in config.GENERATORS if not (folder / f"{g}.csv").exists()]
    if missing:
        TrainableWeights(model).load_state_dict(ckpt["parts"]["weights"])
        for generator, (paths, labels, scores) in test_scores(model, data, missing).items():
            file = folder / f"{generator}.csv"
            pd.DataFrame({"path": paths, "label": labels, "score": np.round(scores, 6)}).to_csv(
                str(file) + ".tmp", index=False)            # temporary name first, then rename
            os.replace(str(file) + ".tmp", file)

    scores = {}
    for generator in config.GENERATORS:
        saved = pd.read_csv(folder / f"{generator}.csv")
        scores[generator] = (saved.label.to_numpy(), saved.score.to_numpy())
    table = metrics.generator_table("clip_lora", scores)

    checks_per_epoch = cfg["checks_per_epoch"]
    log = pd.read_csv(run_dir / "train_log.csv")
    best_check = int(ckpt["epoch"])
    save_run_results(run_dir, cfg, table, best_check, checks_per_epoch=checks_per_epoch, extra={
        "best_check": best_check,
        "checks_per_epoch": checks_per_epoch,
        "best_epoch": best_check / checks_per_epoch,              # in epochs, e.g. 1.75
        "epochs_trained": int(log.epoch.max()) / checks_per_epoch,
        "trained_weights": int(sum(v.numel() for v in ckpt["parts"]["weights"].values())),
    })

    per_epoch = run_dir / "test_per_epoch.csv"
    if per_epoch.exists():
        # two figures: accuracy and average precision after every epoch. For comparison
        # they also show Model B, the same CLIP without LoRA (if it has been run).
        label = config.MODEL_LABELS[cfg["model"]]
        model_b = main_run("linearprobe", load_finished_runs()) if cfg["variant"] == config.MAIN_VARIANT else None
        for metric, file in (("accuracy", "test_per_epoch.png"),
                             ("average_precision", "test_per_epoch_ap.png")):
            reference = ({g: model_b["metrics"]["per_generator"][g][metric] for g in config.GENERATORS}
                         if model_b else None)
            plots.test_per_epoch_figure(
                pd.read_csv(per_epoch), log, best_check,
                f"Test {metric.replace('_', ' ')} after every epoch. {label}, {cfg['variant']}",
                run_dir / "figures" / file, checks_per_epoch, metric=metric,
                reference=reference, reference_label="Model B: the same CLIP, frozen (no LoRA)")
    return table


def timing_test(cfg, workers):
    """Train on a few batches, measure the speed, print the expected run time.

    Nothing is saved and no run folder is made.
    """
    runs.seed_everything(cfg["seed"])
    model, preprocess = build_model(cfg)
    data = make_data(cfg, preprocess, workers)
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda")

    # ---- training speed: 35 batches, the first 5 are warm-up and not counted ----
    warmup, n_batches = 5, 35
    data.train_items[:] = torch.randperm(data.n_train)[:n_batches * cfg["batch_size"]].tolist()
    model.train()
    start = time.time()
    for b, (images, labels, _) in enumerate(data.train_loader):
        if b == 0:
            loader_start = time.time() - start     # time to start the worker processes
        if b == warmup:
            torch.cuda.synchronize()
            counted_start, counted = time.time(), 0
        train_step(model, optimizer, scaler, images, labels)
        if b >= warmup:
            counted += len(labels)
    torch.cuda.synchronize()
    train_speed = counted / (time.time() - counted_start)

    # ---- evaluation speed: holdout images, then 100 test images of every generator ----
    holdout = rows_of(data, "holdout")
    predict(model, data, holdout[:EVAL_BATCH], "warm-up")          # starts the worker processes
    start = time.time()
    predict(model, data, holdout[EVAL_BATCH:17 * EVAL_BATCH], "holdout")
    holdout_speed = 16 * EVAL_BATCH / (time.time() - start)
    sample = np.concatenate([rows_of(data, g)[::10] for g in config.GENERATORS])
    start = time.time()
    predict(model, data, sample, "test")
    test_speed = len(sample) / (time.time() - start)

    n_test = int((data.eval_rows.part != "holdout").sum())
    checks = cfg["checks_per_epoch"]
    check_seconds = data.n_train / checks / train_speed + len(holdout) / holdout_speed
    test_seconds = n_test / test_speed
    epoch_seconds = checks * check_seconds + test_seconds
    total = 2 * loader_start + cfg["epochs"] * epoch_seconds + test_seconds
    print(f"\nTiming test (batch size {cfg['batch_size']}, {workers} workers per loader, fp16, "
          f"gradient checkpointing):")
    print(f"  training speed        {train_speed:6.1f} images per second")
    print(f"  holdout speed         {holdout_speed:6.1f} images per second")
    print(f"  test speed            {test_speed:6.1f} images per second")
    print(f"  starting a loader     {loader_start:6.0f} s (2 times per run)")
    print(f"  one check             {check_seconds / 60:6.1f} min ({data.n_train // checks} training images "
          f"+ {len(holdout)} holdout images)")
    print(f"  one test pass         {test_seconds / 60:6.1f} min ({n_test} images)")
    print(f"  one epoch             {epoch_seconds / 60:6.1f} min ({checks} checks + 1 test pass)")
    print(f"  whole run, {cfg['epochs']} epochs   {total / 60:6.1f} min (less if early stopping ends it sooner)")
    print(f"  GPU memory used       {torch.cuda.max_memory_reserved() / 1024**3:6.1f} GB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default=config.MAIN_VARIANT, choices=config.VARIANTS)
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA scale = alpha / rank")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate of the LoRA weights")
    parser.add_argument("--head-lr", type=float, default=1e-2, help="learning rate of the linear head")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="for the LoRA weights (head: 0)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--checks-per-epoch", type=int, default=4,
                        help="holdout checks (and checkpoints) per epoch")
    parser.add_argument("--patience", type=int, default=4,
                        help="stop after this many checks without a better holdout accuracy")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4,
                        help="processes per loader that read images (changes the speed, not the results)")
    parser.add_argument("--timing-test", action="store_true",
                        help="measure the speed on a few batches and print the expected run time")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run from last.pt")
    parser.add_argument("--force", action="store_true", help="start a new run even if one exists")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")

    # Every setting of the experiment. Its hash decides whether an old run is reused.
    cfg = {
        "model": "cliplora",
        "variant": args.variant,
        "backbone": f"{config.CLIP_MODEL} / {config.CLIP_PRETRAINED} image encoder, original weights frozen",
        "lora": "query and value projection of the attention, in every block",
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "head": "linear layer on the L2-normalised image embedding",
        "preprocess": "variant step, then the standard CLIP preprocess (as for the saved features); "
                      "no augmentation",
        "optimizer": "adamw",
        "lr": args.lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "scheduler": "cosine over all checks",
        "epochs": args.epochs,
        "checks_per_epoch": args.checks_per_epoch,
        "patience_checks": args.patience,
        "batch_size": args.batch_size,
        "precision": "fp16 (autocast with gradient scaling), gradient checkpointing",
        "seed": config.SEED,
        "selection_metric": "holdout accuracy",
        "test_per_epoch": "test numbers after every epoch are saved in test_per_epoch.csv. "
                          "Analysis only: never used to choose the checkpoint",
        "train_data": train_data_description(),
    }

    if args.timing_test:
        timing_test(cfg, args.workers)
        return

    run_dir, action = trainer.find_or_create_run(cfg, args.resume, args.force)
    tested = all((run_dir / "predictions" / f"{g}.csv").exists() for g in config.GENERATORS)
    model = data = None
    if action != "skip" or not tested:           # the model is only loaded if there is work for it
        runs.seed_everything(cfg["seed"])
        model, preprocess = build_model(cfg)
        data = make_data(cfg, preprocess, args.workers)
    if action != "skip":
        train(run_dir, cfg, model, data, resume=(action == "resume"))

    table = evaluate_run(run_dir, cfg, model, data)
    print("\nAccuracy and average precision per generator (fractions, random guess = 0.5):")
    print(table.drop(columns="classifier").round(4).to_string(index=False))
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
