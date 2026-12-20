"""The numbers of the "How it works" page (/api/about).

The shape is the one the frontend asks for in app/frontend/README.md ("API:
/api/about shape"). The sentences are in the frontend; this file supplies the
numbers, and every number is read from the project's result files or measured,
never typed in here:

    results/split_sdv14.csv, results/index.csv   how many images
    results/tables/T1, T3, T5, T6                accuracies, thresholds, the deletion test
    results/tables/T8, T9                        the false alarms on COCO photos, the size test
    results/error_analysis/extra/tags_sample*    the tags of those COCO photos
    runs/<run>/logits/holdout.csv                the threshold and the median of the real photos
    results/FINDINGS.md                          the noise note and the state of finding F10
    the dataset folder                           the image size of each generator

A number whose source is missing on this computer is left out; the page then
leaves it out too. What IS typed in here is text only: names and descriptions.
"""
import re
from collections import Counter

import pandas as pd
from PIL import Image

from src import config, heatmaps, thresholds

from app.backend.results import MODEL_KEYS, model_thresholds, read_table, run_dir

QUESTION = "Is this image a real photo, or was it made by an image generator?"
GENERATOR_NAMES = {"midjourney": "Midjourney", "sdv14": "Stable Diffusion v1.4", "sdv15": "Stable Diffusion v1.5",
                   "adm": "ADM", "glide": "GLIDE", "wukong": "Wukong", "vqdm": "VQDM", "biggan": "BigGAN"}
# the models of the page: letter -> (name in src/config.py, what the model takes as input, short name for the screen)
PAGE_MODELS = {"A": ("resnet50", "pixels", "A · ResNet-50"),
               "B": ("linearprobe", "CLIP features", "B · Frozen CLIP"),
               "C": ("cliplora", "pixels", "C · CLIP + LoRA"),
               "D": ("causalclip", "CLIP features", "D · CausalCLIP")}
DEMO_MODEL = "C"                 # the model of the demo's verdict
NEAR_CHANCE = 65.0               # limits.hard_generators: accuracy at t_95 below this (%); chance is 50%

# the parts of tables T5 and T6 we read (the start of the text in their "Part" column)
T5_ACC_05 = "Accuracy at the usual threshold 0.5"
T5_ACC_T95 = "Accuracy at t_95"
T5_FPR_T95 = "FPR that t_95 gives"
T5_TPR_5FPR = "Comparison only: TPR at 5% FPR"
T6_MAIN = "Detected fakes, deleted cells replaced by a blurred copy"       # the main deletion test
T6_AGREEMENT = "Agreement between two maps"
# the size test in table T9 (finding F10): cells look like "4.3 -> 44.2" (own size -> resized)
T9_REAL_FPR = "Size test, arm R (real photos resized to the fake size): FPR at t_95"
T9_FAKE_TPR = "Size test, arm F (fakes resized to"
# the false alarms on the extra test in table T8 (finding F13) and the tags of the same photos
T8_EXTRA = "Part a, extra test"
COCO_SET = "RealCOCO"                                        # the 200 random COCO photos
EDIT_TAGS = ["real_black_and_white", "real_filter_or_edit"]  # columns of tags_sample.csv


def part(table, start):
    """The rows of one part of a table that has a "Part" column."""
    return table[table["Part"].str.startswith(start)]


def model_row(rows, key):
    """The row of one model (key = its name in src/config.py)."""
    return rows[rows["Model"] == config.MODEL_LABELS[key]].iloc[0]


def number(value):
    """A table value as a plain Python number."""
    return round(float(value), 4)


def without_missing(d):
    """Drop the entries we could not fill, so the page leaves them out."""
    return {key: value for key, value in d.items() if value is not None}


def generator_resolution(index, generator):
    """The usual side length of a generator's fake test images, measured on the first 20 (None without the dataset)."""
    paths = index[(index.split == "val") & (index.generator == generator) & (index.label == 1)].path.head(20)
    if len(paths) == 0 or not (config.ROOT / paths.iloc[0]).exists():
        return None
    sides = Counter(min(Image.open(config.ROOT / p).size) for p in paths)
    return sides.most_common(1)[0][0]


def file_format(index, label):
    """The file format of the real (label 0) or fake (label 1) test images, from their file names."""
    endings = index[(index.split == "val") & (index.label == label)].path.str.rsplit(".", n=1).str[-1].str.upper()
    ending = endings.mode().iloc[0]
    return "JPEG" if ending == "JPG" else ending


def findings_notes():
    """(noise in points per generator, is finding F10 tested) from results/FINDINGS.md; None where not found."""
    file = config.RESULTS_DIR / "FINDINGS.md"
    if not file.exists():
        return None, None
    text = file.read_text(encoding="utf-8")
    noise = re.search(r"\*\*Noise\.\*\*[^\n]*?about (\d+(?:\.\d+)?) points", text)
    f10 = re.search(r"^\| F10 \|[^|]*\|([^|]*)\|", text, flags=re.M)        # the row of F10 in the overview table
    return (float(noise.group(1)) if noise else None,
            (f10.group(1).strip().lower() != "not tested yet") if f10 else None)


def own_and_resized(cell):
    """A size-test cell "4.3 -> 44.2" as two numbers: (at the image's own size, after the resize)."""
    own, resized = str(cell).split("->")
    return number(own), number(resized)


def size_test(letter):
    """What the size test of finding F10 found for one model, from table T9 (None without the table).

    real_to_train_size: the real test photos of the training generator, resized to the size of its fakes.
    real_to_smallest:   the real photos that were made smallest (the smallest fake size of the test).
    fakes:              the fakes resized to the size of the real photos, mean over the unseen generators.
    """
    try:
        _, t9 = read_table("T9")
        clean = t9[(t9["Model"] == letter) & (t9["Condition"] == "clean")]
        real = part(clean, T9_REAL_FPR).iloc[0]
        fake = part(clean, T9_FAKE_TPR).iloc[0]
        # the columns of arm R are named "<generator> (to <pixels>)"
        sizes = {m.group(1): (column, int(m.group(2)))
                 for column in t9.columns if (m := re.fullmatch(r"(\w+) \(to (\d+)\)", column))}
        train_column, train_px = sizes[config.TRAIN_GENERATOR]
        small_column, small_px = min(sizes.values(), key=lambda size: size[1])
        train_own, train_resized = own_and_resized(real[train_column])
        small_own, small_resized = own_and_resized(real[small_column])
        fake_own, fake_resized = own_and_resized(fake["mean unseen (7)"])
        fake_px = int(re.search(r"resized to (\d+) px", fake["Part"]).group(1))
    except (StopIteration, IndexError, KeyError, ValueError, AttributeError):
        return None
    return {"model": letter,
            "real_to_train_size": {"px": train_px, "fpr_own": train_own, "fpr_resized": train_resized},
            "real_to_smallest": {"px": small_px, "fpr_own": small_own, "fpr_resized": small_resized},
            "fakes": {"px": fake_px, "tpr_own": fake_own, "tpr_resized": fake_resized}}


def edited_photos(letter):
    """Finding F13: how many of the model's false alarms on the random COCO photos are black-and-white or
    edited photos, counted from the tag sheet (None when the table or the sheet is missing)."""
    folder = config.RESULTS_DIR / "error_analysis" / "extra"
    try:
        _, t8 = read_table("T8")
        row = t8[t8["Part"].str.startswith(T8_EXTRA) & (t8["Set"] == COCO_SET)].iloc[0]
        tags = pd.read_csv(folder / "tags_sample.csv").merge(pd.read_csv(folder / "tags_sample_key.csv"), on="row")
        tags = tags[(tags["set"] == COCO_SET) & (tags["reviewed"] == 1)]
        edited = tags[EDIT_TAGS].fillna(0).sum(axis=1) > 0           # black-and-white, edited, or both
        alarm = tags[f"error_{letter}"] == 1
    except (StopIteration, IndexError, KeyError, ValueError, FileNotFoundError):
        return None
    return {"model": letter, "photos_source": "COCO",
            "photos": int(row["Images"]), "false_alarms": int(row[f"Errors of {letter}"]),
            "tagged_false_alarms": int(alarm.sum()), "edited_false_alarms": int((alarm & edited).sum()),
            "tagged_other": int((~alarm).sum()), "edited_other": int((~alarm & edited).sum())}


def about_json(models_loaded, heatmap_seconds):
    """models_loaded: letters loaded in this demo. heatmap_seconds: measured time of one map of the demo model, or None."""
    index = pd.read_csv(config.INDEX_CSV)
    split = pd.read_csv(config.SPLIT_CSV)
    val = index[index.split == "val"]
    _, t1 = read_table("T1")
    _, t3 = read_table("T3")
    _, t5 = read_table("T5")
    _, t6 = read_table("T6")
    generators = config.GENERATORS
    unseen = [g for g in generators if g != config.TRAIN_GENERATOR]
    count = lambda subset, label: int(((split.subset == subset) & (split.label == label)).sum())

    # ---- 3: the JPEG protocol (table T1, Model B without and with the JPEG step)
    accuracy = t1[t1["Metric"].str.startswith("accuracy")].set_index("Model")
    drops = {g: accuracy.loc["B on orig", g] - accuracy.loc["B on jpeg", g] for g in generators}
    largest = max(drops, key=drops.get)

    # ---- 4: the models (tables T5 and T3)
    models = []
    for letter, (key, model_input, short_name) in PAGE_MODELS.items():
        models.append({
            "id": letter,
            "name": config.MODEL_LABELS[key],              # the full label, as in the tables
            "short_name": short_name,
            "input": model_input,
            "in_demo": letter in models_loaded,
            "unseen_acc_05": number(model_row(part(t5, T5_ACC_05), key)["mean unseen (7)"]),
            "unseen_acc_t95": number(model_row(part(t5, T5_ACC_T95), key)["mean unseen (7)"]),
            "mean_ap": number(model_row(t3, key)["mean"]),
        })

    # ---- 5: the threshold of the demo model
    demo_key = MODEL_KEYS[DEMO_MODEL]
    holdout = pd.read_csv(thresholds.logits_dir(run_dir(DEMO_MODEL)) / "holdout.csv")
    real_holdout = holdout.logit[holdout.label == 0]
    accuracy_t95 = model_row(part(t5, T5_ACC_T95), demo_key)

    # ---- 6: the heatmap (table T6, main deletion test = detected fakes, blur fill)
    main_test = part(t6, T6_MAIN)
    passes = {name: list(main_test[(main_test["Map"] == name) & (main_test["Beats the best control"] == "yes")]["Model"])
              for name in ("occlusion", "Grad-CAM", "attention rollout")}
    occlusion_rows = main_test[main_test["Map"] == "occlusion"].set_index("Model")
    agreement = part(t6, T6_AGREEMENT)
    rollout_b_c = agreement[agreement["Maps compared"].str.startswith("attention rollout: Model B against Model C")]

    noise_points, robustness_tested = findings_notes()

    return {
        "task": {
            "question": QUESTION,
            "train_generator": config.TRAIN_GENERATOR,
            "n_test_generators": len(generators),
            "n_unseen_generators": len(unseen),
        },
        "data": {
            "source": "GenImage",
            "real_source": "ImageNet photos",
            "train_real": count("train", 0), "train_fake": count("train", 1),
            "holdout_real": count("holdout", 0), "holdout_fake": count("holdout", 1),
            "test_real_per_generator": int(((val.generator == generators[0]) & (val.label == 0)).sum()),
            "test_fake_per_generator": int(((val.generator == generators[0]) & (val.label == 1)).sum()),
            "generators": [without_missing({"id": g, "name": GENERATOR_NAMES.get(g, g),
                                            "resolution_px": generator_resolution(index, g)}) for g in generators],
        },
        "jpeg_protocol": {
            "quality": config.JPEG_QUALITY,
            "real_format": file_format(index, 0), "fake_format": file_format(index, 1),
            "model": "B",
            "mean_acc_orig": number(accuracy.loc["B on orig", "mean"]),
            "mean_acc_jpeg": number(accuracy.loc["B on jpeg", "mean"]),
            "largest_drop": {"generator": largest, "points": number(drops[largest])},
        },
        "models": models,
        "threshold": {
            "model": DEMO_MODEL,
            "real_holdout_images": int(len(real_holdout)),
            "percentile": round(100 * (1 - thresholds.FALSE_POSITIVE_RATES["t_95"])),
            "t_95_logit": round(model_thresholds(DEMO_MODEL)["t_95"], 2),
            "real_median_logit": round(float(real_holdout.median()), 2),
            "unseen_acc_at_05": number(model_row(part(t5, T5_ACC_05), demo_key)["mean unseen (7)"]),
            "unseen_acc_at_t95": number(accuracy_t95["mean unseen (7)"]),
            "fpr_on_real_test_mean_unseen7": number(model_row(part(t5, T5_FPR_T95), demo_key)["mean unseen (7)"]),
            "tpr_at_5fpr_unseen": number(model_row(part(t5, T5_TPR_5FPR), demo_key)["mean unseen (7)"]),
        },
        "heatmap": without_missing({
            "method": "occlusion",
            "grid": heatmaps.GRID,
            "patch_px": heatmaps.OCCLUSION_WINDOW * heatmaps.CELL,
            "positions": (heatmaps.GRID - heatmaps.OCCLUSION_WINDOW + 1) ** 2,
            "seconds_per_image": round(heatmap_seconds, 1) if heatmap_seconds is not None else None,
            "passes_deletion_test": passes["occlusion"],
            "gradcam_passes": len(passes["Grad-CAM"]) > 0,
            "rollout_passes": len(passes["attention rollout"]) > 0,
            "rollout_rank_corr_b_vs_c": number(rollout_b_c["Mean"].iloc[0]),
            "flips_at_30pct": {letter: number(occlusion_rows.loc[letter, "Flips (%)"]) for letter in occlusion_rows.index},
        }),
        "limits": without_missing({
            "hard_generators": [{"id": g, "acc_t95": number(accuracy_t95[g])}
                                for g in generators if accuracy_t95[g] < NEAR_CHANCE],
            "real_photos_source": "ImageNet",
            "seeds": 1,                       # one frozen run per model (src/config.py FROZEN_RUNS), each with seed 42
            "noise_points": noise_points,
            "robustness_tested": robustness_tested,
            "size_test": size_test(DEMO_MODEL),
            "edited_photos": edited_photos(DEMO_MODEL),
        }),
    }
