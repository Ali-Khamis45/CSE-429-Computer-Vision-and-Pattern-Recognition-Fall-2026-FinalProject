"""Experiment 3: robustness to everyday image changes (table T9, finding F10).

Models A, B and C, the GenImage test images of all 8 generators (2,000 each), under
8 conditions:

    clean         nothing extra (the normal test)
    jpeg90/75/50  JPEG compression at quality 90, 75, 50
    down50        downscaled to 50% of the width and height (bicubic)
    blur1, blur2  Gaussian blur, sigma 1 and 2 pixels (as the training augmentation, src/data.py)
    whatsapp      longest side reduced to 1600 px if longer, then JPEG quality 75 (WhatsApp-like)

The change is made to the ORIGINAL file first; then the normal `jpeg` protocol
(JPEG quality 95) and each model's own preprocess follow, as for every other test.
Thresholds: t_95 of each model from its CLEAN real holdout logits (the saved
runs/<run>/logits/holdout.csv). Nothing is chosen on the changed images.

Each image is read once and all 8 versions are made from it. Models are on the GPU
together: CLIP ViT-L/14 in fp16 for the features of Model B (as scripts/extract_clip.py),
Model C (fp32 weights, fp16 autocast, as scripts/clip_lora.py) and Model A (fp16
autocast, as scripts/resnet50.py).

Resume / skip-if-done: the logits are saved in parts of 250 images
(runs/E3_robustness/parts/); a part that exists is not computed again.

Output: runs/E3_robustness/
    logits/<generator>.csv     path, label, one column per model and condition
    metrics.csv                per model, condition and generator: accuracy at t_95 and 0.5,
                               TPR at 5% FPR (comparison only), AP, FPR and TPR at t_95
    check_clean.csv            clean logits against the saved logits of the main-table runs
    figures/robustness.png     mean accuracy at t_95 over the 7 unseen generators per condition
    run_log.txt

Run:  .venv\\Scripts\\python scripts\\robustness.py --timing 16     (timing test, 16 images per generator)
      .venv\\Scripts\\python scripts\\robustness.py
"""
import argparse
import io
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # see scripts/extract_clip.py

import numpy as np
import open_clip
import pandas as pd
import torch
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

import clip_lora
import resnet50
from threshold_analysis import feature_model
from src import config, metrics, runs, thresholds
from src.data import apply_variant, load_index, resize_shorter_side
from src.lora import TrainableWeights
from src.plots import AQUA, BLUE, ORANGE, TEXT, TEXT_SOFT, plt
from src.report import load_finished_runs, main_run

OUT_DIR = config.RUNS_DIR / "E3_robustness"
MODELS = {"A": "resnet50", "B": "linearprobe", "C": "cliplora"}
CONDITIONS = ["clean", "jpeg90", "jpeg75", "jpeg50", "down50", "blur1", "blur2", "whatsapp"]
CONDITION_NOTES = {
    "clean": "no change", "jpeg90": "JPEG quality 90", "jpeg75": "JPEG quality 75", "jpeg50": "JPEG quality 50",
    "down50": "width and height halved (bicubic)", "blur1": "Gaussian blur, sigma 1 px",
    "blur2": "Gaussian blur, sigma 2 px", "whatsapp": "longest side to 1600 px if longer, then JPEG quality 75"}
PART_SIZE = 250
UNSEEN = [g for g in config.GENERATORS if g != config.TRAIN_GENERATOR]


def jpeg(img, quality):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def blur(img, sigma):
    """Gaussian blur of each colour channel, as the training augmentation in src/data.py."""
    pixels = np.array(img)
    for channel in range(3):
        pixels[:, :, channel] = gaussian_filter(pixels[:, :, channel], sigma=sigma)
    return Image.fromarray(pixels)


def distort(img, condition):
    """The change of one condition, made to the original image (before the jpeg protocol)."""
    if condition == "clean":
        return img
    if condition.startswith("jpeg"):
        return jpeg(img, int(condition[4:]))
    if condition == "down50":
        return img.resize((max(1, round(img.width / 2)), max(1, round(img.height / 2))), Image.BICUBIC)
    if condition.startswith("blur"):
        return blur(img, float(condition[4:]))
    if condition == "whatsapp":
        longest = max(img.size)
        if longest > 1600:
            scale = 1600 / longest
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
        return jpeg(img, 75)
    raise ValueError(condition)


class AllConditions(Dataset):
    """For one image: the CLIP input and the Model A input of every condition."""

    def __init__(self, paths, clip_preprocess, conditions):
        self.paths, self.preprocess, self.conditions = list(paths), clip_preprocess, conditions

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        original = Image.open(config.ROOT / self.paths[i]).convert("RGB")
        clip_x, cnn_x = [], []
        for condition in self.conditions:
            img = apply_variant(distort(original, condition), config.MAIN_VARIANT)   # then JPEG quality 95
            clip_x.append(self.preprocess(img))
            small = resize_shorter_side(img, resnet50.RESIZE)                       # as CropDataset(train=False)
            w, h = small.size
            left, top = (w - resnet50.CROP) // 2, (h - resnet50.CROP) // 2
            small = small.crop((left, top, left + resnet50.CROP, top + resnet50.CROP))
            cnn_x.append(torch.from_numpy(np.array(small)).permute(2, 0, 1))
        return torch.stack(clip_x), torch.stack(cnn_x), i


class Models:
    """CLIP fp16 (features for B), Model C and Model A, all on the GPU."""

    def __init__(self, model_runs):
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, precision="fp16", device="cuda",
            force_quick_gelu=True)
        self.clip.eval()
        run_b, cfg_b = model_runs["B"]
        self.head_b = feature_model(run_b, cfg_b)
        run_c, cfg_c = model_runs["C"]
        self.model_c, _ = clip_lora.build_model(cfg_c)
        TrainableWeights(self.model_c).load_state_dict(
            runs.load_checkpoint(run_c / "checkpoints" / "best.pt")["parts"]["weights"])
        self.model_c.eval()
        run_a, _ = model_runs["A"]
        self.model_a = resnet50.build_model(imagenet_weights=False)
        self.model_a.load_state_dict(runs.load_checkpoint(run_a / "checkpoints" / "best.pt")["parts"]["model"])
        self.model_a.eval()

    @torch.no_grad()
    def logits(self, clip_x, cnn_x=None):
        """{A, B, C: logits} for a batch of model inputs (any number of images); without cnn_x only B and C."""
        feats = self.clip.encode_image(clip_x.to("cuda").half()).float()
        feats = (feats / feats.norm(dim=-1, keepdim=True)).cpu()
        out = {"B": self.head_b(feats).numpy()}
        with torch.autocast("cuda", dtype=torch.float16):
            out["C"] = self.model_c(clip_x.to("cuda")).float().cpu().numpy()
            if cnn_x is not None:
                out["A"] = self.model_a(resnet50.to_model_input(cnn_x)).squeeze(1).float().cpu().numpy()
        return out


def score_images(models, paths, conditions, batch_size, workers, on_progress=None):
    """Logits of A, B, C for these images under every condition. Columns <letter>_<condition>.

    One DataLoader for all images (starting its worker processes takes about 40 s on
    Windows). on_progress(done, out) is called after every batch with the number of
    images finished so far (the loader keeps the order), so finished parts can be saved.
    """
    loader = DataLoader(AllConditions(paths, models.preprocess, conditions), batch_size=batch_size,
                        num_workers=workers, shuffle=False)
    out = {f"{letter}_{c}": np.zeros(len(paths)) for letter in MODELS for c in conditions}
    done = 0
    for clip_x, cnn_x, index in loader:
        k = len(conditions)
        values = models.logits(clip_x.flatten(0, 1), cnn_x.flatten(0, 1))     # images x conditions in one go
        for letter, v in values.items():
            v = v.reshape(-1, k)
            for j, c in enumerate(conditions):
                out[f"{letter}_{c}"][index.numpy()] = v[:, j]
        done = int(index.max()) + 1
        if on_progress:
            on_progress(done, out)
    return pd.DataFrame(out)


def evaluate(logits_by_gen, model_runs, conditions):
    rows = []
    for letter, (run_dir, _) in model_runs.items():
        saved = pd.read_csv(run_dir / "logits" / "holdout.csv")
        cut = thresholds.threshold_for(saved.logit[saved.label == 0].to_numpy(), 0.05)
        for condition in conditions:
            for generator, table in logits_by_gen.items():
                labels, values = table.label.to_numpy(), table[f"{letter}_{condition}"].to_numpy()
                acc_t95, fpr, tpr = thresholds.rates(labels, values, cut)
                own = thresholds.threshold_for(values[labels == 0], 0.05)
                rows.append({"model": letter, "condition": condition, "generator": generator, "t_95": cut,
                             "accuracy_t_95": acc_t95, "fpr_t_95": fpr, "tpr_t_95": tpr,
                             "accuracy_0.5": thresholds.rates(labels, values, 0.0)[0],
                             "tpr_at_5pct_fpr": thresholds.rates(labels, values, own)[2],
                             "average_precision": metrics.average_precision(labels, values)})
    return pd.DataFrame(rows)


def check_clean(logits_by_gen, model_runs):
    rows = []
    for letter, (run_dir, _) in model_runs.items():
        for generator, table in logits_by_gen.items():
            saved = pd.read_csv(run_dir / "logits" / f"{generator}.csv").set_index("path")
            ours = table.set_index("path")[f"{letter}_clean"]
            old = saved.loc[ours.index, "logit"]
            rows.append({"model": letter, "generator": generator, "images": len(ours),
                         "largest_difference": float((ours - old).abs().max()),
                         "median_difference": float((ours - old).abs().median()),
                         "same_decision_at_0.5": float(((ours > 0) == (old > 0)).mean())})
    return pd.DataFrame(rows)


def figure(table, out_path):
    unseen = table[table.generator.isin(UNSEEN)].groupby(["model", "condition"]).accuracy_t_95.mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    labels = {"A": "A: ResNet-50", "B": "B: linear probe on CLIP", "C": "C: CLIP + LoRA"}
    x = np.arange(len(CONDITIONS))
    for letter, colour, marker in (("A", BLUE, "o"), ("B", AQUA, "D"), ("C", ORANGE, "s")):
        values = [100 * unseen[(letter, c)] for c in CONDITIONS]
        ax.plot(x, values, color=colour, linewidth=2, marker=marker, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, label=labels[letter])
        ax.annotate(f"{values[-1]:.1f}", (x[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.axhline(50, color=TEXT_SOFT, linewidth=1)
    ax.text(x[0], 50.8, "random guess", fontsize=8.5, color=TEXT_SOFT, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS)
    ax.set_ylim(30, 100)                      # room for the legend below the random-guess line
    ticks = [30, 40, 50, 60, 70, 80, 90, 100]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v}%" for v in ticks])
    ax.set_xlabel("Change made to every test image before the jpeg protocol")
    ax.set_ylabel("Mean accuracy, 7 unseen generators")
    ax.set_title("Robustness: accuracy at the clean holdout threshold t_95", loc="left", fontsize=11,
                 fontweight="semibold")
    ax.legend(frameon=False, labelcolor=TEXT_SOFT, fontsize=9, loc="lower left")
    fig.text(0.01, -0.02, "t_95 is set once, on the clean real holdout images, and kept for every condition. "
             "2,000 test images per generator (1,000 real + 1,000 fake).", fontsize=8.5, color=TEXT_SOFT, va="top")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", type=int, default=0, help="timing test: this many images per generator, "
                                                               "nothing saved")
    parser.add_argument("--batch-size", type=int, default=8, help="images per batch (x 8 conditions); speed only")
    parser.add_argument("--workers", type=int, default=4, help="processes that read and change the images")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")
    torch.manual_seed(config.SEED)

    finished = load_finished_runs()
    model_runs = {letter: (config.RUNS_DIR / main_run(m, finished)["config"]["run_name"],
                           main_run(m, finished)["config"]) for letter, m in MODELS.items()}
    index = load_index()
    test = index[index.split == "val"]
    models = Models(model_runs)

    if args.timing:
        rng = np.random.default_rng(config.SEED)
        picked = pd.concat([g.iloc[rng.choice(len(g), args.timing, replace=False)]
                            for _, g in test.groupby("generator")])
        score_images(models, list(picked.path[:8]), CONDITIONS, args.batch_size, 0)   # warm-up (CUDA, cuDNN)
        start = time.time()
        score_images(models, list(picked.path), CONDITIONS, args.batch_size, args.workers)
        seconds = time.time() - start
        per_image = seconds / len(picked)
        print(f"timing: {len(picked)} images x {len(CONDITIONS)} conditions x 3 models in {seconds:.1f} s "
              f"= {per_image:.3f} s per image (all conditions)")
        print(f"estimate for {len(test)} images: {per_image * len(test) / 60:.0f} minutes "
              f"(the worker processes start once; this test includes that start, so it overestimates "
              f"a little; run it with two sizes to separate the two)")
        print(f"GPU memory at most: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        return

    (OUT_DIR / "parts").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logits").mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)
    log = [f"{datetime.now():%Y-%m-%d %H:%M} start, device {torch.cuda.get_device_name(0)}, "
           f"batch {args.batch_size}, workers {args.workers}"]
    start = time.time()
    # every part of PART_SIZE images that is not on disk yet, in order
    todo = []
    for generator in config.GENERATORS:
        rows = test[test.generator == generator].reset_index(drop=True)
        for k, first in enumerate(range(0, len(rows), PART_SIZE)):
            part_file = OUT_DIR / "parts" / f"{generator}_{k:02d}.csv"
            if not part_file.exists():
                todo.append((part_file, rows.iloc[first:first + PART_SIZE][["path", "label"]].reset_index(drop=True)))
    log.append(f"{len(todo)} parts of {PART_SIZE} images to compute")
    print(log[-1])
    if todo:
        bounds = np.cumsum([len(chunk) for _, chunk in todo])        # images done when each part is complete
        saved = {"next": 0}

        def save_finished(done, out):
            while saved["next"] < len(todo) and bounds[saved["next"]] <= done:
                k = saved["next"]
                part_file, chunk = todo[k]
                first = bounds[k] - len(chunk)
                scores = pd.DataFrame({name: values[first:bounds[k]] for name, values in out.items()})
                table = pd.concat([chunk, scores], axis=1)
                table.round(6).to_csv(str(part_file) + ".tmp", index=False)
                runs.replace_with_retry(str(part_file) + ".tmp", part_file)
                line = f"saved {part_file.name} (total {(time.time() - start) / 60:.1f} min)"
                print(line, flush=True)
                log.append(line)
                saved["next"] += 1

        paths = [p for _, chunk in todo for p in chunk.path]
        score_images(models, paths, CONDITIONS, args.batch_size, args.workers, on_progress=save_finished)
    logits_by_gen = {}
    for generator in config.GENERATORS:
        table = pd.concat([pd.read_csv(f) for f in sorted((OUT_DIR / "parts").glob(f"{generator}_*.csv"))],
                          ignore_index=True)
        table.to_csv(OUT_DIR / "logits" / f"{generator}.csv", index=False)
        logits_by_gen[generator] = table

    table = evaluate(logits_by_gen, model_runs, CONDITIONS)
    table.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.4f")
    check = check_clean(logits_by_gen, model_runs)
    check.to_csv(OUT_DIR / "check_clean.csv", index=False, float_format="%.4f")
    figure(table, OUT_DIR / "figures" / "robustness.png")
    unseen = table[table.generator.isin(UNSEEN)].groupby(["model", "condition"]).mean(numeric_only=True)
    log.append("\nmean over the 7 unseen generators, in % (accuracy t_95 / accuracy 0.5 / TPR at 5% FPR / AP):")
    for letter in MODELS:
        for condition in CONDITIONS:
            r = unseen.loc[(letter, condition)]
            log.append(f"  {letter} {condition:<9} {100 * r['accuracy_t_95']:5.1f} {100 * r['accuracy_0.5']:5.1f} "
                       f"{100 * r['tpr_at_5pct_fpr']:5.1f} {100 * r['average_precision']:5.1f}")
    log.append(f"check clean vs saved logits: largest difference per model "
               f"{check.groupby('model').largest_difference.max().round(3).to_dict()}")
    print("\n".join(log[-(len(MODELS) * len(CONDITIONS) + 2):]))
    experiment = {"experiment": "E3_robustness", "script": "scripts/robustness.py",
                  "conditions": CONDITION_NOTES, "runs": {k: v[0].name for k, v in model_runs.items()},
                  "thresholds": "t_95 from each run's clean real holdout logits, the same for every condition",
                  "order": "change -> JPEG quality 95 (jpeg protocol) -> model preprocess",
                  "git_commit": runs.git_commit(), "finished": datetime.now().isoformat(timespec="seconds"),
                  "minutes": round((time.time() - start) / 60, 1)}
    (OUT_DIR / "experiment.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    (OUT_DIR / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":   # needed on Windows because the DataLoader starts worker processes
    main()
