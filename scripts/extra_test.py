"""Experiment 1: the extra test on images from outside GenImage (table T7, finding F12).

Fake images: extra_test/fakeChatgpt and extra_test/fakeGemini (50 each, made by us).
Real images: a list of folders, by default
    extra_test/RealCOCO       200 photos drawn from COCO val2017 (scripts/sample_coco.py)
    extra_test/RealImageNet   content control: 200 real ImageNet photos of the GenImage test
                              folders (scripts/sample_imagenet.py); same source as the holdout
                              that sets t_95, so a comparison only
    extra_test/RealCOCO_object  up to 200 object-centred COCO val2017 photos of the subjects of our
                              fakes (scripts/sample_coco_object.py); they replace the phone photos,
                              which there was no time to collect
Folders that do not exist or hold no image are skipped with a note, so the script
can be run again when a set is added: images that are already scored are read from
the saved logits and only the new ones are computed.

Every image goes through the steps of the web app and of the experiments:
    open -> turned upright (EXIF orientation, PIL.ImageOps.exif_transpose) -> RGB
    -> [size-matched pass only: shorter side reduced to 1024 px if it is longer]
    -> `jpeg` protocol (re-encoded to JPEG quality 95 in memory)
    -> the preprocess of each model (CLIP preprocess, or shorter side 256 + centre crop for Model A)
HEIC/HEIF files are not read (no extra package is installed); they are listed.

Models: the seven main-table runs (A, B, C, D v1, D v2, D v2 + aug, B + aug), saved
best.pt only. Thresholds: 0.5 (logit 0), t_95 and t_99, all from each run's REAL
holdout logits (runs/<run>/logits/holdout.csv). Nothing is chosen on these images.

Output: runs/E1_extra_test/
    images.csv                  every file: set, label, size, format, rotation note, skipped or not
    logits_<condition>.csv      one row per image, one column per model (logits)
    rates.csv                   false alarms per real set and caught fakes per tool, with 95% Wilson intervals
    average_precision.csv       AP per tool against each real set
    thresholds.csv              t_95 and t_99 of every model (from the holdout)
    figures/extra_test.png
    run_log.txt
Then scripts/make_report.py writes table T7 from these files.

Run:  .venv\\Scripts\\python scripts\\extra_test.py
      .venv\\Scripts\\python scripts\\extra_test.py --real-folders extra_test/RealCOCO extra_test/RealCOCO_object
"""
import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # see scripts/extract_clip.py

import numpy as np
import open_clip
import pandas as pd
import torch
import yaml
from PIL import Image, ImageOps

# the model definitions come from the training scripts in this folder
import clip_lora
import resnet50
from threshold_analysis import feature_model
from src import config, metrics, runs, thresholds
from src.data import apply_variant, resize_shorter_side
from src.lora import TrainableWeights
from src.plots import AQUA, BLUE, ORANGE, TEXT, TEXT_SOFT, plt
from src.report import load_finished_runs, main_run

OUT_DIR = config.RUNS_DIR / "E1_extra_test"
FAKE_FOLDERS = ["extra_test/fakeChatgpt", "extra_test/fakeGemini"]
REAL_FOLDERS = ["extra_test/RealCOCO", "extra_test/RealCOCO_object", "extra_test/RealImageNet"]
CONTROL_SETS = {"RealImageNet"}      # comparison only (labelled as control in the figure and in T7)
CONDITIONS = {"as_is": "images as they are",
              "size_matched": "shorter side reduced to 1024 px first (never enlarged)"}
SIZE_MATCH = 1024
READ_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HEIC_EXTENSIONS = {".heic", ".heif"}
THRESHOLD_NAMES = ["0.5", "t_95", "t_99"]
FEATURE_MODELS = ["linearprobe", "causalmask", "causalclip", "causalclip-aug", "linearprobe-aug"]
ORIENTATION_TAG = 0x0112


def set_name(folder):
    """extra_test/fakeChatgpt -> 'chatgpt', extra_test/RealCOCO -> 'RealCOCO'."""
    name = Path(folder).name
    return name[4:].lower() if name.lower().startswith("fake") else name


def list_images(real_folders):
    """One row per file in the folders: what it is and whether it can be read."""
    rows = []
    for folder, label in [(f, 1) for f in FAKE_FOLDERS] + [(f, 0) for f in real_folders]:
        path = config.ROOT / folder
        if not path.is_dir():
            print(f"note: {folder} does not exist, skipped")
            continue
        files = sorted(p for p in path.iterdir() if p.is_file())
        if not any(p.suffix.lower() in READ_EXTENSIONS | HEIC_EXTENSIONS for p in files):
            print(f"note: {folder} holds no image, skipped")
            continue
        for p in files:
            suffix = p.suffix.lower()
            if suffix in READ_EXTENSIONS:
                skipped = ""
            elif suffix in HEIC_EXTENSIONS:
                skipped = "HEIC/HEIF: not read (no extra package installed)"
            else:
                continue                                  # sources.csv, notes and other files
            rows.append({"path": p.relative_to(config.ROOT).as_posix(), "set": set_name(folder),
                         "kind": "fake" if label else "real", "label": label, "skipped": skipped})
    return pd.DataFrame(rows)


def open_upright(path):
    """The image as the app sees it: turned upright, RGB. Also returns facts about the file."""
    data = (config.ROOT / path).read_bytes()
    img = Image.open(config.ROOT / path)
    facts = {"sha1": hashlib.sha1(data).hexdigest()[:12], "format": img.format,
             "file_width": img.width, "file_height": img.height,
             "rotation_note": int(img.getexif().get(ORIENTATION_TAG, 1) not in (0, 1))}
    img = ImageOps.exif_transpose(img).convert("RGB")
    facts["width"], facts["height"] = img.size
    return img, facts


def condition_step(img, condition):
    if condition == "size_matched" and min(img.size) > SIZE_MATCH:
        return resize_shorter_side(img, SIZE_MATCH)
    return img


def model_inputs(paths, condition, clip_preprocess):
    """(CLIP inputs N x 3 x 224 x 224, Model A pixels N x 3 x 224 x 224 uint8) after the jpeg protocol."""
    clip_x, cnn_x = [], []
    for path in paths:
        img, _ = open_upright(path)
        img = apply_variant(condition_step(img, condition), config.MAIN_VARIANT)   # JPEG quality 95
        clip_x.append(clip_preprocess(img))
        small = resize_shorter_side(img, resnet50.RESIZE)                          # as CropDataset(train=False)
        w, h = small.size
        left, top = (w - resnet50.CROP) // 2, (h - resnet50.CROP) // 2
        small = small.crop((left, top, left + resnet50.CROP, top + resnet50.CROP))
        cnn_x.append(torch.from_numpy(np.array(small)).permute(2, 0, 1))
    return torch.stack(clip_x), torch.stack(cnn_x)


@torch.no_grad()
def batched(fn, x, batch_size):
    """fn over x in batches; halves the batch size if the GPU runs out of memory."""
    while True:
        try:
            return np.concatenate([fn(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size //= 2
            print(f"GPU out of memory, continuing with batch size {batch_size}")


def score_images(paths, condition, model_runs, batch_size):
    """Logits of every model for these images. Models are loaded one at a time (4 GB GPU)."""
    out = {}
    clip, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, precision="fp16", device="cuda",
        force_quick_gelu=True)                              # exactly as scripts/extract_clip.py
    clip.eval()
    clip_x, cnn_x = model_inputs(paths, condition, preprocess)

    def encode(x):
        feats = clip.encode_image(x.to("cuda").half()).float()
        return (feats / feats.norm(dim=-1, keepdim=True)).cpu().numpy()
    features = batched(encode, clip_x, batch_size)
    del clip
    torch.cuda.empty_cache()
    for model in FEATURE_MODELS:
        run_dir, cfg = model_runs[model]
        fn = feature_model(run_dir, cfg)
        with torch.no_grad():
            out[model] = fn(torch.tensor(features, dtype=torch.float32)).numpy().astype(np.float64)

    run_dir, cfg = model_runs["cliplora"]                   # Model C
    model_c, _ = clip_lora.build_model(cfg)
    TrainableWeights(model_c).load_state_dict(runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")
                                              ["parts"]["weights"])
    model_c.eval()

    def run_c(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return model_c(x.to("cuda")).float().cpu().numpy()
    out["cliplora"] = batched(run_c, clip_x, batch_size).astype(np.float64)
    del model_c
    torch.cuda.empty_cache()

    run_dir, cfg = model_runs["resnet50"]                   # Model A
    model_a = resnet50.build_model(imagenet_weights=False)
    model_a.load_state_dict(runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")["parts"]["model"])
    model_a.eval()

    def run_a(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return model_a(resnet50.to_model_input(x)).squeeze(1).float().cpu().numpy()
    out["resnet50"] = batched(run_a, cnn_x, batch_size).astype(np.float64)
    del model_a
    torch.cuda.empty_cache()
    return out


def holdout_thresholds(model_runs):
    """t_95 and t_99 of every model, from the REAL holdout logits of its main-table run."""
    rows = []
    for model, (run_dir, _) in model_runs.items():
        saved = pd.read_csv(run_dir / "logits" / "holdout.csv")
        real = saved.logit[saved.label == 0].to_numpy()
        rows.append({"model": model, "run": run_dir.name, "0.5": 0.0,
                     **{name: thresholds.threshold_for(real, fpr)
                        for name, fpr in thresholds.FALSE_POSITIVE_RATES.items()}})
    return pd.DataFrame(rows)


def rates_table(logits, cuts):
    """False-alarm rate per real set and share of fakes caught per tool, with 95% Wilson intervals."""
    rows = []
    for model in cuts.model:
        cut = cuts.set_index("model").loc[model]
        for name in THRESHOLD_NAMES:
            for (kind, group), part in logits.groupby(["kind", "set"], sort=False):
                called_fake = int((part[model] > cut[name]).sum())
                low, high = metrics.wilson_interval(called_fake, len(part))
                rows.append({"model": model, "threshold": name, "threshold_logit": cut[name],
                             "kind": kind, "set": group,
                             "measure": "false-alarm rate" if kind == "real" else "share of fakes caught",
                             "n": len(part), "called_fake": called_fake, "rate": called_fake / len(part),
                             "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def ap_table(logits, models):
    """AP of each tool's fakes against each set of real photos (threshold-free)."""
    rows = []
    reals, fakes = logits[logits.kind == "real"], logits[logits.kind == "fake"]
    for model in models:
        for tool, fake_part in fakes.groupby("set", sort=False):
            for real_set, real_part in reals.groupby("set", sort=False):
                both = pd.concat([fake_part, real_part])
                rows.append({"model": model, "tool": tool, "real_set": real_set, "n_fake": len(fake_part),
                             "n_real": len(real_part),
                             "average_precision": metrics.average_precision(both.label, both[model])})
    return pd.DataFrame(rows)


def tpr_at_fpr_table(logits, models, fpr=0.05):
    """Share of each tool's fakes caught when the threshold is set on each real set itself (5% of it called fake).

    Comparison only, as "TPR at 5% FPR" in F11: it uses the real extra-test photos, so it is never a
    result of our rule and never chooses anything. It puts every model at the same false-alarm rate.
    """
    rows = []
    reals, fakes = logits[logits.kind == "real"], logits[logits.kind == "fake"]
    for model in models:
        for real_set, real_part in reals.groupby("set", sort=False):
            cut = thresholds.threshold_for(real_part[model].to_numpy(), fpr)
            for tool, fake_part in fakes.groupby("set", sort=False):
                caught = int((fake_part[model] > cut).sum())
                low, high = metrics.wilson_interval(caught, len(fake_part))
                rows.append({"model": model, "tool": tool, "real_set": real_set, "fpr": fpr,
                             "threshold_logit": cut, "n_fake": len(fake_part), "caught": caught,
                             "rate": caught / len(fake_part), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def figure(rates, out_path):
    """At t_95, as-is images: false alarms per real set and caught fakes per tool, with 95% intervals."""
    part = rates[(rates.condition == "as_is") & (rates.threshold == "t_95")]
    models = list(config.MODEL_LABELS)
    groups = list(dict.fromkeys(part.set))
    # fixed per set (each panel has its own legend); a set not named here gets the next free style
    colours = {"chatgpt": ORANGE, "gemini": AQUA, "RealCOCO": BLUE, "RealCOCO_object": ORANGE, "RealImageNet": TEXT_SOFT}
    markers = {"chatgpt": "s", "gemini": "D", "RealCOCO": "o", "RealCOCO_object": "v", "RealImageNet": "^"}
    for i, g in enumerate(g for g in groups if g not in colours):
        colours[g], markers[g] = [BLUE, ORANGE, AQUA, TEXT_SOFT][i % 4], ["P", "X", "*", "h"][i % 4]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150, sharey=True)
    for ax, kind, title in ((axes[0], "real", "Real photos called fake (false alarms)"),
                            (axes[1], "fake", "Fake images caught")):
        kind_groups = [g for g in groups if (part[part.set == g].kind == kind).all()]
        for k, group in enumerate(kind_groups):
            rows = part[part.set == group].set_index("model").loc[models]
            y = np.arange(len(models)) + (k - (len(kind_groups) - 1) / 2) * 0.22
            ax.errorbar(100 * rows.rate, y, xerr=[100 * (rows.rate - rows.ci_low), 100 * (rows.ci_high - rows.rate)],
                        fmt=markers[group], color=colours[group], markersize=6, markeredgecolor="white",
                        elinewidth=1.5, capsize=3,
                        label=f"{group}{' (control)' if group in CONTROL_SETS else ''} (n = {int(rows.n.iloc[0])})")
        if kind == "real":
            ax.axvline(5, color=TEXT_SOFT, linewidth=1, linestyle="--")
            ax.text(5.8, -0.5, "5% target", fontsize=8.5, color=TEXT_SOFT, va="bottom")   # above the first row
        ax.set_xlim(-2, 102)                       # room for markers at 0% and 100%
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", color="#e7e7e7")
        ax.grid(axis="y", visible=False)
        # legends go where the points are not: false alarms are low (right is empty), catches are high (left is empty)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_SOFT,
                  loc="lower right" if kind == "real" else "lower left")
    axes[0].set_yticks(np.arange(len(models)))
    axes[0].set_yticklabels([config.MODEL_LABELS[m].split(":")[0] for m in models])
    axes[0].invert_yaxis()
    fig.suptitle("Extra test at the holdout threshold t_95 (images as they are)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.01, -0.02, "Bars: 95% Wilson interval. t_95 is set on the real ImageNet holdout images, so it calls "
             "5% of them fake. Every image is turned upright, then re-encoded to JPEG quality 95.",
             fontsize=8.5, color=TEXT_SOFT, va="top")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-folders", nargs="+", default=REAL_FOLDERS)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--batch-size", type=int, default=32, help="speed only; lowered if the GPU is full")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run scripts/check_env.py")
    torch.manual_seed(config.SEED)
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    log = []

    def say(text=""):
        print(text)
        log.append(text)

    finished = load_finished_runs()
    model_runs = {}
    for model in config.MODEL_LABELS:
        run = main_run(model, finished)
        model_runs[model] = (config.RUNS_DIR / run["config"]["run_name"], run["config"])
    cuts = holdout_thresholds(model_runs)
    cuts.to_csv(OUT_DIR / "thresholds.csv", index=False, float_format="%.6f")

    files = list_images(args.real_folders)
    readable = files[files.skipped == ""].copy()
    facts = pd.DataFrame([open_upright(p)[1] for p in readable.path], index=readable.index)
    images = files.join(facts)
    images.to_csv(OUT_DIR / "images.csv", index=False)
    say(f"{datetime.now():%Y-%m-%d %H:%M}  device {torch.cuda.get_device_name(0)}")
    for group, part in images.groupby("set", sort=False):
        ok = part[part.skipped == ""]
        say(f"  {group:<10} {len(ok):4d} images read, {int((part.skipped != '').sum())} skipped, "
            f"{int(ok.rotation_note.sum())} with a rotation note; shorter side median "
            f"{int(np.median(np.minimum(ok.width, ok.height)))} px")
    for row in images[images.skipped != ""].itertuples():
        say(f"  skipped {row.path}: {row.skipped}")

    all_rates, all_ap, all_tpr = [], [], []
    model_columns = list(config.MODEL_LABELS)
    for condition in args.conditions:
        cache_path = OUT_DIR / f"logits_{condition}.csv"
        cached = (pd.read_csv(cache_path) if cache_path.exists()
                  else pd.DataFrame(columns=["path", "sha1"] + model_columns))
        key = readable.join(facts[["sha1"]])                # an image is reused only if its bytes are unchanged
        known = key.merge(cached[["path", "sha1"] + model_columns], on=["path", "sha1"], how="inner")
        todo = key[~key.path.isin(known.path)]
        if len(todo):
            say(f"{condition}: scoring {len(todo)} new images ({len(known)} already saved)")
            scores = score_images(list(todo.path), condition, model_runs, args.batch_size)
            new = todo[["path", "sha1", "set", "kind", "label"]].assign(**scores)
            known = new if known.empty else pd.concat([known, new], ignore_index=True)
        else:
            say(f"{condition}: all {len(known)} images already saved")
        logits = known[["path", "sha1", "set", "kind", "label"] + model_columns]
        logits = logits.set_index("path").loc[key.path].reset_index()   # file order, only current files
        logits.round(6).to_csv(cache_path, index=False)
        all_rates.append(rates_table(logits, cuts).assign(condition=condition))
        all_ap.append(ap_table(logits, list(config.MODEL_LABELS)).assign(condition=condition))
        all_tpr.append(tpr_at_fpr_table(logits, list(config.MODEL_LABELS)).assign(condition=condition))

    rates = pd.concat(all_rates, ignore_index=True)
    ap = pd.concat(all_ap, ignore_index=True)
    rates.to_csv(OUT_DIR / "rates.csv", index=False, float_format="%.4f")
    ap.to_csv(OUT_DIR / "average_precision.csv", index=False, float_format="%.4f")
    pd.concat(all_tpr, ignore_index=True).to_csv(OUT_DIR / "tpr_at_5pct_fpr.csv", index=False, float_format="%.4f")
    if "as_is" in args.conditions:
        figure(rates, OUT_DIR / "figures" / "extra_test.png")

    for condition in args.conditions:
        say(f"\n{condition} ({CONDITIONS[condition]}), in %, at 0.5 / t_95 / t_99:")
        part = rates[rates.condition == condition]
        for model in config.MODEL_LABELS:
            cells = []
            for group in dict.fromkeys(part.set):
                values = part[(part.model == model) & (part.set == group)].set_index("threshold").rate
                cells.append(f"{group} " + "/".join(f"{100 * values[t]:.0f}" for t in THRESHOLD_NAMES))
            say(f"  {config.MODEL_LABELS[model].split(':')[0]:<10} " + "   ".join(cells))
    experiment = {"experiment": "E1_extra_test", "script": "scripts/extra_test.py",
                  "fake_folders": FAKE_FOLDERS, "real_folders": args.real_folders,
                  "conditions": {c: CONDITIONS[c] for c in args.conditions},
                  "runs": {m: d.name for m, (d, _) in model_runs.items()},
                  "thresholds": "0.5, and t_95 / t_99 from each run's real holdout logits",
                  "steps": "exif_transpose -> RGB -> [condition] -> JPEG quality 95 -> model preprocess",
                  "git_commit": runs.git_commit(), "created": datetime.now().isoformat(timespec="seconds")}
    (OUT_DIR / "experiment.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    (OUT_DIR / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"wrote {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
