"""Experiment 3, size test: does Model C use the size gap between real photos and fakes?

In GenImage the real photos (ImageNet) have a shorter side of about 375 px, the fakes of
each generator one fixed size (shorter side, median): Midjourney 1024, SD v1.4, SD v1.5 and
Wukong 512, ADM, GLIDE and VQDM 256, BigGAN 128 (scripts/robustness_size_check.py).

Two arms, both scored by Models B and C:

    arm R   the 1,000 real test photos of each generator resized (bicubic, shape kept) so that
            their shorter side is the size of that generator's fakes; paired with the fakes
            of the same generator at their own size
    arm F   the 1,000 fakes of each generator resized so that their shorter side is 375 px,
            the median of the real photos; paired with the real photos at their own size

Each in two conditions: clean and jpeg50 (as in scripts/robustness.py). Order:
resize -> condition -> jpeg protocol (JPEG quality 95) -> model preprocess. The images at
their own size are not scored again: their logits come from runs/E3_robustness/logits/.

Threshold: t_95 of each model from its clean real holdout logits, as in robustness.py.
Nothing is chosen here.

Check: the first 16 real and 16 fake images of every generator are also scored WITHOUT the
resize and compared with the saved logits of Experiment 3 (check_native.csv).

Resume / skip-if-done: one file per arm and generator (size_test/logits/); a file that
exists is not computed again.

Output: runs/E3_robustness/size_test/
    logits/<arm>_<generator>.csv   path, label, target size, B_clean, B_jpeg50, C_clean, C_jpeg50
    metrics.csv                    per model, arm, condition and generator, own size against resized
    check_native.csv, experiment.yaml, run_log.txt

Run:  .venv\\Scripts\\python scripts\\size_test.py --timing 32    (timing test, saves nothing)
      .venv\\Scripts\\python scripts\\size_test.py
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from robustness import Models, distort, MODELS as ALL_MODELS
from src import config, metrics, runs, thresholds
from src.data import apply_variant, load_index, resize_shorter_side
from src.report import load_finished_runs, main_run

E3_DIR = config.RUNS_DIR / "E3_robustness"
OUT_DIR = E3_DIR / "size_test"
CONDITIONS = ["clean", "jpeg50"]
LETTERS = ["B", "C"]
REAL_SIZE = 375                                    # median shorter side of the real test photos
FAKE_SIZE = {"midjourney": 1024, "sdv14": 512, "sdv15": 512, "adm": 256, "glide": 256, "wukong": 512,
             "vqdm": 256, "biggan": 128}            # median shorter side of each generator's fakes
ARMS = {"R": "real photos resized to the fake size", "F": "fakes resized to the real size (375 px)"}


class Resized(Dataset):
    """CLIP input of every condition for one image, after resizing its shorter side to `size` (0 = keep)."""

    def __init__(self, paths, sizes, clip_preprocess):
        self.paths, self.sizes, self.preprocess = list(paths), list(sizes), clip_preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(config.ROOT / self.paths[i]).convert("RGB")
        if self.sizes[i]:
            img = resize_shorter_side(img, self.sizes[i])
        x = [self.preprocess(apply_variant(distort(img, c), config.MAIN_VARIANT)) for c in CONDITIONS]
        return torch.stack(x), i


def score(models, paths, sizes, batch_size, workers):
    loader = DataLoader(Resized(paths, sizes, models.preprocess), batch_size=batch_size, num_workers=workers,
                        shuffle=False)
    out = {f"{letter}_{c}": np.zeros(len(paths)) for letter in LETTERS for c in CONDITIONS}
    k = len(CONDITIONS)
    for x, index in loader:
        values = models.logits(x.flatten(0, 1))
        for letter in LETTERS:
            v = values[letter].reshape(-1, k)
            for j, c in enumerate(CONDITIONS):
                out[f"{letter}_{c}"][index.numpy()] = v[:, j]
    return pd.DataFrame(out)


def arm_rows(test, arm, generator, per_class):
    """The images that arm changes, for one generator (all, or a seed-42 sample of per_class)."""
    label = 0 if arm == "R" else 1
    rows = test[(test.generator == generator) & (test.label == label)].sort_values("path").reset_index(drop=True)
    if per_class < len(rows):
        rng = np.random.default_rng(config.SEED)
        rows = rows.iloc[np.sort(rng.choice(len(rows), per_class, replace=False))].reset_index(drop=True)
    size = FAKE_SIZE[generator] if arm == "R" else REAL_SIZE
    return rows[["path", "label"]].assign(size=size)


def evaluate(model_runs):
    rows = []
    for letter in LETTERS:
        run_dir = model_runs[letter]
        saved = pd.read_csv(run_dir / "logits" / "holdout.csv")
        cut = thresholds.threshold_for(saved.logit[saved.label == 0].to_numpy(), 0.05)
        for generator in config.GENERATORS:
            native = pd.read_csv(E3_DIR / "logits" / f"{generator}.csv")
            for arm in ARMS:
                resized = pd.read_csv(OUT_DIR / "logits" / f"{arm}_{generator}.csv")
                changed_label = 0 if arm == "R" else 1
                # the same images at their own size, and the other class unchanged
                own = native[native.path.isin(resized.path)]
                other = native[native.label != changed_label]
                for condition in CONDITIONS:
                    column = f"{letter}_{condition}"
                    for version, changed in (("own size", own[column]), ("resized", resized[column])):
                        labels = np.r_[np.full(len(changed), changed_label), other.label.to_numpy()]
                        values = np.r_[changed.to_numpy(), other[column].to_numpy()]
                        acc, fpr, tpr = thresholds.rates(labels, values, cut)
                        rows.append({"model": letter, "arm": arm, "condition": condition, "generator": generator,
                                     "version": version, "size": int(resized["size"].iloc[0]) if version == "resized"
                                     else 0, "images_changed": len(changed), "t_95": cut,
                                     "accuracy_t_95": acc, "fpr_t_95": fpr, "tpr_t_95": tpr,
                                     "average_precision": metrics.average_precision(labels, values),
                                     "median_logit_changed": float(np.median(changed))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", type=int, default=0, help="timing test: this many images per generator and arm")
    parser.add_argument("--per-class", type=int, default=1000, help="images per generator and arm (seed-42 sample "
                                                                    "if fewer than 1,000)")
    parser.add_argument("--batch-size", type=int, default=16, help="images per batch (x 2 conditions); speed only")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")
    torch.manual_seed(config.SEED)
    finished = load_finished_runs()
    model_runs = {letter: config.RUNS_DIR / main_run(ALL_MODELS[letter], finished)["config"]["run_name"]
                  for letter in LETTERS}
    full_runs = {letter: (config.RUNS_DIR / main_run(m, finished)["config"]["run_name"], main_run(m, finished)["config"])
                 for letter, m in ALL_MODELS.items()}
    test = load_index()
    test = test[test.split == "val"]
    models = Models(full_runs)

    if args.timing:
        jobs = pd.concat([arm_rows(test, arm, g, args.timing) for arm in ARMS for g in config.GENERATORS])
        score(models, list(jobs.path[:8]), list(jobs["size"][:8]), args.batch_size, 0)       # warm-up
        start = time.time()
        score(models, list(jobs.path), list(jobs["size"]), args.batch_size, args.workers)
        seconds = time.time() - start
        n_full = 2 * len(config.GENERATORS) * args.per_class
        print(f"timing: {len(jobs)} images x {len(CONDITIONS)} conditions in {seconds:.1f} s "
              f"= {seconds / len(jobs):.3f} s per image; estimate for {n_full} images: "
              f"{seconds / len(jobs) * n_full / 60:.1f} minutes (+ about 6 s per file to start the workers, 16 files)")
        print(f"GPU memory at most: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        return

    (OUT_DIR / "logits").mkdir(parents=True, exist_ok=True)
    log = [f"{datetime.now():%Y-%m-%d %H:%M} start, device {torch.cuda.get_device_name(0)}, batch {args.batch_size}, "
           f"workers {args.workers}, {args.per_class} images per generator and arm"]
    start = time.time()

    # check: images at their own size must give the saved logits of Experiment 3
    check_rows = []
    for generator in config.GENERATORS:
        native = pd.read_csv(E3_DIR / "logits" / f"{generator}.csv")
        picked = pd.concat([native[native.label == 0].head(16), native[native.label == 1].head(16)])
        ours = score(models, list(picked.path), [0] * len(picked), args.batch_size, 0)
        for column in ours.columns:
            diff = np.abs(ours[column].to_numpy() - picked[column].to_numpy())
            check_rows.append({"generator": generator, "column": column, "images": len(picked),
                               "largest_difference": float(diff.max())})
    check = pd.DataFrame(check_rows)
    check.to_csv(OUT_DIR / "check_native.csv", index=False, float_format="%.4f")
    log.append(f"check at own size against Experiment 3: largest difference "
               f"{check.groupby(check.column.str[0]).largest_difference.max().round(4).to_dict()}")
    print(log[-1], flush=True)

    for arm in ARMS:
        for generator in config.GENERATORS:
            file = OUT_DIR / "logits" / f"{arm}_{generator}.csv"
            if file.exists():
                log.append(f"skip {file.name} (exists)")
                continue
            rows = arm_rows(test, arm, generator, args.per_class)
            scores = score(models, list(rows.path), list(rows["size"]), args.batch_size, args.workers)
            pd.concat([rows, scores], axis=1).round(6).to_csv(str(file) + ".tmp", index=False)
            runs.replace_with_retry(str(file) + ".tmp", file)
            log.append(f"saved {file.name} (total {(time.time() - start) / 60:.1f} min)")
            print(log[-1], flush=True)

    table = evaluate(model_runs)
    table.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.4f")
    log.append("\nper generator, accuracy at t_95 (own size -> resized), FPR (arm R) or TPR (arm F) at t_95:")
    for (letter, arm, condition), part in table.groupby(["model", "arm", "condition"], sort=False):
        p = part.set_index(["generator", "version"])
        rate = "fpr_t_95" if arm == "R" else "tpr_t_95"
        cells = [f"{g} {100 * p.loc[(g, 'own size'), 'accuracy_t_95']:.1f}->{100 * p.loc[(g, 'resized'), 'accuracy_t_95']:.1f}"
                 f" ({100 * p.loc[(g, 'own size'), rate]:.1f}->{100 * p.loc[(g, 'resized'), rate]:.1f})"
                 for g in config.GENERATORS]
        log.append(f"  {letter} arm {arm} {condition}: " + "; ".join(cells))
    print("\n".join(log[-7:]))
    experiment = {"experiment": "E3_size_test", "script": "scripts/size_test.py", "arms": ARMS,
                  "fake_sizes": FAKE_SIZE, "real_size": REAL_SIZE, "conditions": CONDITIONS,
                  "per_class": args.per_class, "runs": {k: v.name for k, v in model_runs.items()},
                  "thresholds": "t_95 from each run's clean real holdout logits",
                  "order": "resize (bicubic, shorter side) -> condition -> JPEG quality 95 -> model preprocess",
                  "git_commit": runs.git_commit(), "finished": datetime.now().isoformat(timespec="seconds"),
                  "minutes": round((time.time() - start) / 60, 1)}
    (OUT_DIR / "experiment.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    (OUT_DIR / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
