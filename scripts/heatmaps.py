"""Step 11: heatmaps for Models A, B and C, and the deletion test that checks them.

Which part of an image made the model say "fake"? Three methods draw a map
(Grad-CAM, occlusion, attention rollout), and a deletion test checks each map
against two controls that never look at the model (a random map, a center map).
The methods and the test are in src/heatmaps.py. Nothing is trained here.

Images: a fixed random sample, 50 fake + 50 real test images of every generator
(800 images, seed 42), saved in results/heatmap_sample.csv. Every model and
every method uses the same images.

For each model (its main-table run), saved in runs/<run>/heatmaps/:
    gradcam.npy, occlusion.npy, rollout.npy   the maps, 800 x 16 x 16 (Model A has no rollout)
    deletion.csv                              the deletion test, one row per image, map, fill and share
    sanity.csv                                Model C only: the maps again with a re-initialised head
and in runs/<run>/figures/: heatmap_examples.png, heatmap_deletion.png.
A file that exists is not computed again; occlusion (the slow part, about 30
minutes per CLIP model) is saved every 40 images and continues after a stop.

Then the report is rebuilt: table T6 (results/tables/T6_faithfulness) and a
section of results/RESULTS.md.

Run:  .venv\\Scripts\\python scripts\\heatmaps.py --timing-test   (16 images, saves nothing, prints the expected time)
      .venv\\Scripts\\python scripts\\heatmaps.py
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import open_clip
import pandas as pd
import torch
from tqdm import tqdm

# the model definitions come from the training scripts in this folder
import clip_lora
import resnet50
from src import config, heatmaps, plots, runs, thresholds
from src.data import CropDataset, LabelledImages, load_index
from src.lora import TrainableWeights
from src.report import load_finished_runs, main_run, write_results_md

SAMPLE_CSV = config.RESULTS_DIR / "heatmap_sample.csv"
PER_CLASS = 50                 # fake images and real images per generator
SANITY_IMAGES = 50             # images of the head-randomisation check (Model C)
MODELS = {"A": "resnet50", "B": "linearprobe", "C": "cliplora"}


def load_sample():
    """The fixed sample of test images (path, generator, label). Drawn once, then read from the file."""
    if not SAMPLE_CSV.exists():
        index = load_index()
        val = index[index.split == "val"]
        parts = [val[(val.generator == generator) & (val.label == label)].sample(n=PER_CLASS,
                                                                                 random_state=config.SEED)
                 for generator in config.GENERATORS for label in (1, 0)]
        pd.concat(parts, ignore_index=True)[["path", "generator", "label"]].to_csv(SAMPLE_CSV, index=False)
    return pd.read_csv(SAMPLE_CSV)


def load_detector(letter, finished):
    """The main-table model A, B or C. Returns (detector, run folder, function path -> model input)."""
    run = main_run(MODELS[letter], finished)
    cfg, run_dir = run["config"], config.RUNS_DIR / run["config"]["run_name"]
    ckpt = runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")

    if letter == "A":                                              # ResNet-50 on the image
        net = resnet50.build_model(imagenet_weights=False)
        net.load_state_dict(ckpt["parts"]["model"])
        mean = torch.tensor(resnet50.IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(resnet50.IMAGENET_STD).view(3, 1, 1)

        def load_image(path):
            pixels = CropDataset([path], [0], cfg["variant"], train=False,
                                 resize=resnet50.RESIZE, crop=resnet50.CROP)[0][0]
            return (pixels.float() / 255 - mean) / std
        return heatmaps.Detector("A", net, "cnn", mean, std), run_dir, load_image

    # B and C: the CLIP image encoder followed by a linear head
    lora = cfg if letter == "C" else {"lora_rank": 8, "lora_alpha": 16.0}
    net, preprocess = clip_lora.build_model(lora)
    if letter == "C":
        TrainableWeights(net).load_state_dict(ckpt["parts"]["weights"])      # LoRA weights + head
    else:
        # Model B is the unchanged CLIP + B's linear layer. LoRA starts at zero and
        # stays there, so the encoder is exactly the one that made the saved features.
        net.head.load_state_dict(ckpt["model"])
    net.visual.set_grad_checkpointing(False)                       # only needed for training
    mean = torch.tensor(open_clip.OPENAI_DATASET_MEAN).view(3, 1, 1)
    std = torch.tensor(open_clip.OPENAI_DATASET_STD).view(3, 1, 1)

    def load_image(path):
        return LabelledImages([path], [0], preprocess, cfg["variant"])[0][0]
    return heatmaps.Detector(letter, net, "vit", mean, std), run_dir, load_image


def sanity_check(detector, images, maps, file):
    """Model-randomisation check (Adebayo et al., NeurIPS 2018), in a small form.

    The linear head is replaced by a random one, so the model no longer knows
    fake from real. The maps are computed again on 50 images and compared with
    the maps of the trained model (Spearman rank correlation per image). A map
    that hardly changes does not depend on what the head has learned.
    """
    if file.exists():
        return
    rng = np.random.default_rng(config.SEED)
    chosen = np.sort(rng.choice(len(images), size=min(SANITY_IMAGES, len(images)), replace=False))
    head = detector.net.head
    trained = {name: value.clone() for name, value in head.state_dict().items()}
    torch.manual_seed(config.SEED)
    head.reset_parameters()
    rows = []
    try:
        for method in detector.methods:
            again = heatmaps.METHODS[method](detector, images[chosen])
            agreement = heatmaps.rank_agreement(maps[method][chosen], again)
            rows += [{"check": "head re-initialised", "method": method, "image": int(i), "spearman": a}
                     for i, a in zip(chosen, agreement)]
    finally:
        head.load_state_dict(trained)                               # the trained head again
    pd.DataFrame(rows).to_csv(file, index=False)


def make_figures(detector, images, logits, maps, deletion, sample, t_95, folder):
    """heatmap_examples.png and heatmap_deletion.png of one model."""
    label = config.MODEL_LABELS[MODELS[detector.name]]
    names = heatmaps.METHOD_NAMES

    # ---- examples, picked by a fixed rule: for every generator the first fake image of
    # the sample that the model detects (logit above t_95); if it detects none, the fake
    # image with the highest logit. Then the first real image of the first and the last generator.
    chosen, titles = [], []
    for generator in config.GENERATORS:
        fakes = np.flatnonzero(((sample.generator == generator) & (sample.label == 1)).to_numpy())
        detected = [i for i in fakes if logits[i] > t_95]
        i = detected[0] if detected else fakes[np.argmax(logits[fakes])]
        chosen.append(i)
        titles.append(f"{generator}, fake\nlogit {logits[i]:.1f}" + ("" if detected else " (missed)"))
    for generator in (config.GENERATORS[0], config.GENERATORS[-1]):
        i = np.flatnonzero(((sample.generator == generator) & (sample.label == 0)).to_numpy())[0]
        chosen.append(i)
        titles.append(f"real photo\nlogit {logits[i]:.1f}")
    pictures = (images[chosen] * detector.std + detector.mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    plots.heatmap_examples(
        pictures, {m: maps[m][chosen] for m in detector.methods}, names, titles,
        f"Heatmaps of the fake logit. {label}",
        f"Stronger colour = higher in the map. Each map is scaled between its own lowest and highest value. "
        f"The model calls an image fake above logit {t_95:.2f} (t_95).",
        folder / "heatmap_examples.png")

    # ---- deletion curves: the fakes the model detects, deleted cells replaced by blur ----
    rows = deletion[(deletion.fill == "blur") & (deletion.label == 1) & (deletion.logit_original > t_95)]
    if len(rows):
        rows = rows.assign(drop=rows.logit_original - rows.logit_deleted)
        mean_drop = rows.groupby(["map", "fraction"]).drop.mean()
        curves = {m: [0.0] + [mean_drop[m, f] for f in heatmaps.FRACTIONS] for m in maps}
        plots.deletion_curves(
            curves, names, heatmaps.CONTROLS, f"Deletion test. {label}",
            f"{rows.image.nunique()} fake images that the model detects (logit above t_95). Deleted cells are "
            f"replaced by a blurred copy.\nA map is useful only if its line is above both controls.",
            folder / "heatmap_deletion.png")


def explain(letter, sample, finished, folder=None):
    """Maps, deletion test and figures of one model. Returns the seconds each step took.

    folder=None: results go to the run folder. The timing test passes a temporary folder.
    """
    seconds, start = {}, time.time()

    def lap(step):
        nonlocal start
        torch.cuda.synchronize()
        seconds[step], start = time.time() - start, time.time()

    detector, run_dir, load_image = load_detector(letter, finished)
    out = folder or run_dir / "heatmaps"
    figures = folder or run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    lap("load the model")

    images = torch.stack([load_image(path) for path in tqdm(sample.path, desc=f"Model {letter}: images",
                                                            leave=False)])
    logits = detector.logits(images)
    lap("read the images")

    # the model must be the one of the main table: compare with the logits saved by threshold_analysis.py
    saved = pd.concat(pd.read_csv(thresholds.logits_dir(run_dir) / f"{g}.csv")
                      for g in config.GENERATORS).set_index("path").logit
    difference = float(np.abs(logits - saved.loc[sample.path].to_numpy()).max())
    print(f"Model {letter} ({run_dir.name}): largest difference to the saved logits {difference:.3f}")
    if difference > 0.3:
        raise SystemExit("The logits do not match the saved ones: this is not the main-table model.")

    maps = {}
    for method in detector.methods:
        def compute(first, last, method=method):
            return heatmaps.METHODS[method](detector, images[first:last])
        maps[method] = heatmaps.in_chunks(out / f"{method}.npy", len(images), compute,
                                          desc=f"Model {letter}: {method}")
        assert len(maps[method]) == len(images), f"{out / method}.npy was made for another sample"
        lap(method)
    maps["random"] = heatmaps.random_maps(len(images), config.SEED)
    maps["center"] = heatmaps.center_maps(len(images))

    file = out / "deletion.csv"
    if not file.exists():
        table = heatmaps.deletion_test(detector, images, maps, config.SEED, desc=f"Model {letter}: deletion test")
        for column in ("label", "generator", "path"):              # which image each row is about
            table.insert(1, column, sample[column].to_numpy()[table.image])
        table.round({"logit_original": 5, "logit_deleted": 5}).to_csv(str(file) + ".tmp", index=False)
        os.replace(str(file) + ".tmp", file)                        # temporary name first, then rename
    deletion = pd.read_csv(file)
    lap("deletion test")

    if letter == "C":
        sanity_check(detector, images, maps, out / "sanity.csv")
        lap("sanity check")

    t_95 = thresholds.analyse(thresholds.load_logits(run_dir))[0]["t_95"]
    make_figures(detector, images, logits, maps, deletion, sample, t_95, figures)
    lap("figures")
    return seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--timing-test", action="store_true",
                        help="run everything on 16 images, save nothing, print the expected time")
    args = parser.parse_args()

    finished = load_finished_runs()
    sample = load_sample()

    if args.timing_test:
        small = sample.groupby(["generator", "label"], sort=False).head(1).reset_index(drop=True)
        scale = len(sample) / len(small)
        total = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            for letter in args.models:
                seconds = explain(letter, small, finished, folder=Path(tmp) / letter)
                print(f"\nModel {letter}: {len(small)} images, expected for {len(sample)}:")
                for step, s in seconds.items():
                    # these three steps do not grow with the number of images (the sanity check: 50 images)
                    fixed = {"load the model": 1, "figures": 1, "sanity check": SANITY_IMAGES / len(small)}
                    expected = s * fixed.get(step, scale)
                    total += expected
                    print(f"  {step:18s} {s:7.1f} s  ->  {expected / 60:6.1f} min")
                torch.cuda.empty_cache()
        print(f"\nExpected for the full run: {total / 60:.0f} minutes. "
              f"GPU memory used: {torch.cuda.max_memory_reserved() / 1024**3:.1f} GB")
        return

    for letter in args.models:
        seconds = explain(letter, sample, finished)
        print(f"Model {letter} done: " + ", ".join(f"{step} {s / 60:.1f} min" for step, s in seconds.items()))
        torch.cuda.empty_cache()
    print(f"wrote {write_results_md().relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
