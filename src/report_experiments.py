"""Tables T7 to T10 and their figures, from the folders of the four later experiments.

Each table is written only when its experiment has run, so the report can be
rebuilt at any point. src/report.py calls these functions; nothing is computed
from images here, only files in runs/E*_*/ and results/error_analysis/ are read.

    T7   extra test (images from outside GenImage)    runs/E1_extra_test/       scripts/extra_test.py
    T8   error analysis                               results/error_analysis/   scripts/error_analysis.py
    T9   robustness to image changes                  runs/E3_robustness/       scripts/robustness.py
    T10  training data size, Model B                  runs/E4_data_size/        scripts/data_size.py
"""
import pandas as pd

from src import config

E1_DIR = config.RUNS_DIR / "E1_extra_test"
E2_DIR = config.RESULTS_DIR / "error_analysis"
E3_DIR = config.RUNS_DIR / "E3_robustness"
E4_DIR = config.RUNS_DIR / "E4_data_size"
UNSEEN = [g for g in config.GENERATORS if g != config.TRAIN_GENERATOR]

# (source figure, name in results/figures_report/)
FIGURES = [
    (E1_DIR / "figures" / "extra_test.png", "E1_extra_test.png"),
    (E3_DIR / "figures" / "robustness.png", "E3_robustness.png"),
    (E4_DIR / "figures" / "accuracy_vs_size.png", "E4_data_size.png"),
]


def pct(x):
    return f"{100 * x:.1f}"


def spread(mean, low, high):
    """'95.2 (95.0-95.5)' in %."""
    return f"{100 * mean:.1f} ({100 * low:.1f}-{100 * high:.1f})"


# ---- T10: training data size --------------------------------------------------------------

DATA_SIZE_CAPTION = (
    "Training data size. Model B (one linear layer on the frozen CLIP ViT-L/14 features, `jpeg` protocol) "
    "trained on 1,000 to 18,000 images per class of the SD v1.4 training split, seeds 42, 43 and 44 (15 runs). "
    "Same settings as Model B (Adam, lr 1e-2, cosine schedule, early stopping with patience 10 on the holdout "
    "accuracy); the holdout (2,000 real + 2,000 fake SD v1.4 images) is the same in every run. For one seed the "
    "smaller sets are inside the larger ones; at 18,000 per class the three seeds use the same images and differ "
    "only in initialisation and batch order (seed 42 gives back Model B exactly). t_95 is set from each run's own "
    "2,000 real holdout images. Mean over the 3 seeds, lowest to highest seed in brackets. 7 unseen = mean over "
    "the 7 test generators that are not SD v1.4 (1,000 real + 1,000 fake each). All numbers in %, except the "
    "image counts and epochs.")


def data_size_parts():
    summary_file, per_gen_file = E4_DIR / "summary.csv", E4_DIR / "per_generator.csv"
    if not summary_file.exists():
        return []
    s = pd.read_csv(summary_file)
    rows = []
    for r in s.to_dict("records"):
        def cell(key):
            return spread(r[f"{key}_mean"], r[f"{key}_min"], r[f"{key}_max"])
        rows.append([f"{int(r['n_per_class']):,}", f"{2 * int(r['n_per_class']):,}", cell("holdout_accuracy"),
                     cell("mean_unseen_accuracy_0.5"), cell("mean_unseen_accuracy_t_95"),
                     cell("mean_unseen_average_precision"), cell("mean_unseen_fpr_t_95"),
                     f"{r['best_epoch_mean']:.0f}"])
    header = ["Images per class", "Training images", "Holdout accuracy", "7 unseen: accuracy at 0.5",
              "7 unseen: accuracy at t_95", "7 unseen: AP", "7 unseen: FPR of t_95 on real test images",
              "Best epoch (mean)"]
    parts = [("Mean over the 3 seeds (lowest-highest)", header, rows, 2)]

    g = pd.read_csv(per_gen_file)
    for column, title in (("accuracy_t_95", "Accuracy at t_95 per generator, mean over the 3 seeds"),
                          ("average_precision", "AP per generator, mean over the 3 seeds")):
        table = g.groupby(["n_per_class", "generator"])[column].mean().unstack()[config.GENERATORS]
        rows = [[f"{int(n):,}"] + [pct(table.loc[n, gen]) for gen in config.GENERATORS]
                + [pct(table.loc[n, UNSEEN].mean())] for n in table.index]
        parts.append((title, ["Images per class"] + config.GENERATORS + ["mean unseen (7)"], rows, 1))
    return parts


# ---- T7: extra test -----------------------------------------------------------------------------

E1_CONTROL_SETS = {"RealImageNet"}   # same as CONTROL_SETS in scripts/extra_test.py
MODEL_ORDER = list(config.MODEL_LABELS)
SHORT = {m: config.MODEL_LABELS[m].split(":")[0] for m in MODEL_ORDER}


def extra_test_caption():
    images = pd.read_csv(E1_DIR / "images.csv")
    ok = images[images.skipped.fillna("") == ""]
    counts = ", ".join(f"{s} {len(p)}" for s, p in ok.groupby("set", sort=False))
    rotated = ok[ok.kind == "real"].groupby("set", sort=False).rotation_note.sum()
    rotated_text = ", ".join(f"{s} {int(v)}" for s, v in rotated.items())
    skipped = images[images.skipped.fillna("") != ""]
    skipped_text = (f" Not read: {len(skipped)} HEIC files ({', '.join(skipped.path.map(lambda p: p.split('/')[-1]))})."
                    if len(skipped) else "")
    return (
        "Extra test on images from outside GenImage. Fake: ChatGPT and Gemini images made by us (the collection "
        "guide `results/EXTRA_TEST_GUIDE.md` asks for \"a photo of a <ImageNet class>\" and the first image; the "
        "file names show that not every image follows its prompt list). All 100 show one centred animal or "
        "object, the same 50 subjects for both tools; most ChatGPT images look like studio shots on a plain "
        "background, the Gemini images like casual photos. "
        "Real: RealCOCO = 200 photos drawn at random (seed 42) from COCO val2017, mostly everyday scenes with "
        "several objects, so content and style differ from the fakes; RealCOCO_object = 200 object-centred COCO "
        "val2017 photos of the subjects of our fakes (scripts/sample_coco_object.py: the largest annotated object "
        "is of one of the 28 COCO categories our subjects map to and covers at least 25% of the photo; equal "
        "quota per category, seed 42; no overlap with RealCOCO). 32 of each tool's 50 images show a subject with "
        "a COCO category (results/extra_test/coco_subject_mapping.csv). RealCOCO_object replaces the phone photos "
        "of the plan, which there was no time to collect. Both COCO sets have the same source and the same size "
        "(median 640 x 480), so they differ mainly in content. "
        f"Images read: {counts}. Every image is turned upright first (EXIF orientation, "
        f"`PIL.ImageOps.exif_transpose`; real photos with a rotation note: {rotated_text}), then re-encoded to JPEG "
        "quality 95 (the `jpeg` protocol) and given to the seven main-table models (saved checkpoints, no "
        "training). Thresholds: 0.5 (logit 0), t_95 and t_99, all set on the 2,000 real ImageNet holdout images "
        "before this test; nothing is chosen on these images. Rates in %, with the 95% Wilson interval in "
        "brackets. COCO photos are web photos, like the ImageNet photos the thresholds were set on, so they are a "
        "milder test of the false-alarm rate than phone photos would have been." + skipped_text)


def extra_test_parts():
    rates_file, ap_file = E1_DIR / "rates.csv", E1_DIR / "average_precision.csv"
    if not rates_file.exists():
        return []
    rates_all, ap_all = pd.read_csv(rates_file), pd.read_csv(ap_file)
    # the control set is reported only in its own part at the end
    rates = rates_all[~rates_all.set.isin(E1_CONTROL_SETS)]
    ap = ap_all[~ap_all.real_set.isin(E1_CONTROL_SETS)]

    def rate_rows(condition, kind, thresholds_shown):
        part = rates[(rates.condition == condition) & (rates.kind == kind)]
        groups = list(dict.fromkeys(part.set))
        header = ["Model"] + [f"{g} at {t}" for g in groups for t in thresholds_shown]
        rows = []
        for model in MODEL_ORDER:
            row = [SHORT[model]]
            for g in groups:
                for t in thresholds_shown:
                    r = part[(part.model == model) & (part.set == g) & (part.threshold == t)].iloc[0]
                    row.append(f"{100 * r.rate:.0f} ({100 * r.ci_low:.0f}-{100 * r.ci_high:.0f})")
            rows.append(row)
        return header, rows

    all_t = ["0.5", "t_95", "t_99"]
    parts = []
    header, rows = rate_rows("as_is", "real", all_t)
    parts.append(("False-alarm rate: share of real photos called fake (targets: 5% at t_95, 1% at t_99)",
                  header, rows, 1))
    header, rows = rate_rows("as_is", "fake", all_t)
    parts.append(("Share of fakes caught, per tool", header, rows, 1))
    part = ap[ap.condition == "as_is"]
    pairs = list(dict.fromkeys(zip(part.tool, part.real_set)))
    rows = [[SHORT[m]] + [pct(part[(part.model == m) & (part.tool == t) & (part.real_set == r)]
                              .average_precision.iloc[0]) for t, r in pairs] for m in MODEL_ORDER]
    first = part.iloc[0]
    chance = first.n_fake / (first.n_fake + first.n_real)          # AP of a random ranking = share of fakes
    parts.append((f"AP of each tool's fakes against each set of real photos (no threshold; a random ranking "
                  f"gives the share of fakes, {100 * chance:.0f} for {int(first.n_fake)} fakes against "
                  f"{int(first.n_real)} real photos)", ["Model"] + [f"{t} vs {r}" for t, r in pairs], rows, 1))
    tpr_file = E1_DIR / "tpr_at_5pct_fpr.csv"
    tpr_all = pd.read_csv(tpr_file) if tpr_file.exists() else None
    if tpr_all is not None:
        tpr = tpr_all[(tpr_all.condition == "as_is") & ~tpr_all.real_set.isin(E1_CONTROL_SETS)]
        pairs = list(dict.fromkeys(zip(tpr.tool, tpr.real_set)))
        rows = []
        for m in MODEL_ORDER:
            row = [SHORT[m]]
            for t, r in pairs:
                x = tpr[(tpr.model == m) & (tpr.tool == t) & (tpr.real_set == r)].iloc[0]
                row.append(f"{100 * x.rate:.0f} ({100 * x.ci_low:.0f}-{100 * x.ci_high:.0f})")
            rows.append(row)
        parts.append(("Comparison only: share of fakes caught at 5% false alarms on each real set (threshold set on "
                      "that real set itself, so every model has the same false-alarm rate; uses the real extra-test "
                      "photos, so it is not a result of our rule and chooses nothing)",
                      ["Model"] + [f"{t} vs {r}" for t, r in pairs], rows, 1))
    if (rates.condition == "size_matched").any():
        for kind, title in (("real", "Control, size-matched pass (shorter side reduced to 1024 px first): "
                                     "false-alarm rate at t_95"),
                            ("fake", "Control, size-matched pass: share of fakes caught at t_95")):
            header, rows = rate_rows("size_matched", kind, ["t_95"])
            parts.append((title, header, rows, 1))
    parts += extra_test_control_part(rates_all, tpr_all)
    return parts


def extra_test_control_part(rates_all, tpr_all):
    """Content control: the ImageNet photos next to the COCO photos (FPR at t_95, TPR at 5% FPR)."""
    controls = [s for s in dict.fromkeys(rates_all.set) if s in E1_CONTROL_SETS]
    if not controls or tpr_all is None:
        return []
    r = rates_all[(rates_all.condition == "as_is") & (rates_all.threshold == "t_95") & (rates_all.kind == "real")]
    t = tpr_all[tpr_all.condition == "as_is"]
    real_sets = list(dict.fromkeys(r.set))                 # main real sets first, then the control
    real_sets = [s for s in real_sets if s not in E1_CONTROL_SETS] + controls
    tools = list(dict.fromkeys(t.tool))

    def label(s):
        return f"{s} (control)" if s in E1_CONTROL_SETS else s

    header = (["Model"] + [f"Real photos called fake at t_95: {label(s)}" for s in real_sets]
              + [f"{tool} caught at 5% FPR vs {label(s)}" for tool in tools for s in real_sets])
    rows = []
    for m in MODEL_ORDER:
        row = [SHORT[m]]
        for s in real_sets:
            x = r[(r.model == m) & (r.set == s)].iloc[0]
            row.append(f"{100 * x.rate:.0f} ({100 * x.ci_low:.0f}-{100 * x.ci_high:.0f})")
        for tool in tools:
            for s in real_sets:
                x = t[(t.model == m) & (t.tool == tool) & (t.real_set == s)].iloc[0]
                row.append(f"{100 * x.rate:.0f} ({100 * x.ci_low:.0f}-{100 * x.ci_high:.0f})")
        rows.append(row)
    title = ("Content control (comparison only): 200 real ImageNet photos, 25 from each of the 8 GenImage test "
             "folders (seed 42). They are centred on one object, like the fakes, so content differs less than with "
             "COCO. They come from the same source as the holdout photos that set t_95, so their false-alarm rate "
             "is expected near 5% and is no test of the threshold; TPR at 5% FPR uses a threshold set on each real "
             "set itself")
    return [(title, header, rows, 1)]


# ---- T8: error analysis -------------------------------------------------------------------------

ERROR_CAPTION = (
    "Error analysis. Part a: Model C on the extra test at its holdout threshold t_95 (false alarm = real photo "
    "called fake, miss = fake called real), with the decisions of Models A and B at their own t_95. Part b: the "
    "GenImage test images that all three of Models A, B and C get wrong at their own t_95, per generator "
    "(1,000 real + 1,000 fake each). Lists of every error, the tag sheets and the contact sheets are in "
    "`results/error_analysis/`; pictures that show real photos of the extra test are kept out of git "
    "(`extra_test/Real_private/`). Parts c and d: error rate per tag on the 60-row tagging samples "
    "(`tags_sample.csv`). The tags were proposed by a vision-language model in a separate session that saw only "
    "the images and their row numbers, blind to the group (error or comparison); 10 rows per sample were checked "
    "by eye and none was corrected. Error rate = weighted share of the tagged images that are errors, re-weighted "
    "to the full sets (part c: Model C's false alarms among the 200 random COCO photos; part d: images wrong for "
    "all three models among the 8,000 real or 8,000 fake GenImage test images); in brackets a 95% Wilson interval "
    "on the effective sample size of the weighted rows. (all reviewed) = every tagged row of that class, "
    "(no tag) = rows with none of the tags. The samples are small: read only large differences.")


def error_parts():
    parts = []
    extra = E2_DIR / "extra" / "summary.csv"
    if extra.exists():
        s = pd.read_csv(extra)
        rows = [[r.set, r.kind, r.images, r.errors_C, pct(r.errors_C / r.images), r.errors_A, r.errors_B,
                 r.errors_A_B_C] for r in s.itertuples()]
        parts.append(("Part a, extra test: errors at t_95 (Model C; and how many of the same images A and B get "
                      "wrong at their own t_95)",
                      ["Set", "Class", "Images", "Errors of C", "Errors of C (%)", "Errors of A", "Errors of B",
                       "Wrong for A, B and C"], rows, 2))
    genimage = E2_DIR / "genimage" / "summary.csv"
    if genimage.exists():
        s = pd.read_csv(genimage)
        rows = []
        for generator in config.GENERATORS:
            g = s[s.generator == generator].set_index("kind")
            rows.append([generator] + [f"{int(g.loc[k, c])}" for k in ("fake", "real")
                                       for c in ("wrong_A", "wrong_B", "wrong_C", "wrong_A_B_C")])
        header = ["Generator"] + [f"{k}: wrong {c}" for k in ("fakes", "reals") for c in ("A", "B", "C", "A+B+C")]
        parts.append(("Part b, GenImage test: images wrong at t_95, out of 1,000 fakes and 1,000 reals per "
                      "generator (A+B+C = wrong for all three)", header, rows, 1))
    counts = E2_DIR / "tag_counts.csv"
    if counts.exists():
        t = pd.read_csv(counts)
        rate_column = "weighted_error_rate" if "weighted_error_rate" in t.columns else "error_rate"

        def fmt(v):
            return MISSING if pd.isna(v) else (f"{100 * v:.1f}" if v >= 0.01 or v == 0 else f"{100 * v:.2f}")

        titles = {"extra": "Part c, extra test: Model C's false-alarm rate at t_95 per tag (random COCO photos)",
                  "GenImage": "Part d, GenImage test: rate of images wrong for all three models at t_95 per tag"}
        for key, title in titles.items():
            g = t[t.part.str.startswith(key) & (t.reviewed > 0)
                  & ((t.with_tag > 0) | t.tag.str.startswith("("))]
            if g.empty:
                continue
            rows = [[r.kind, r.tag, r.with_tag, r.errors_with_tag,
                     f"{fmt(getattr(r, rate_column))} ({fmt(r.ci_low)}-{fmt(r.ci_high)})"]
                    for r in g.itertuples()]
            parts.append((title, ["Class", "Tag", "Tagged rows", "Errors among them", "Error rate (%), 95% CI"],
                          rows, 2))
    return parts


# ---- T9: robustness -----------------------------------------------------------------------------

ROBUSTNESS_CAPTION = (
    "Robustness to everyday image changes. Models A, B and C on the GenImage test images of all 8 generators "
    "(1,000 real + 1,000 fake each). The change is made to the original file, then the normal `jpeg` protocol "
    "(JPEG quality 95) and the model's own preprocess follow. clean = no change; jpeg90/75/50 = JPEG quality 90, "
    "75, 50; down50 = width and height halved (bicubic); blur1/blur2 = Gaussian blur with sigma 1 and 2 pixels; "
    "whatsapp = longest side reduced to 1600 px if longer, then JPEG quality 75. t_95 is set once from the clean "
    "real holdout images and kept for every condition. TPR at 5% FPR is for comparison only (threshold set on "
    "each generator's own real test images under the same change). 7 unseen = mean over the 7 generators that "
    "are not SD v1.4. All numbers in %.")
CONDITION_ORDER = ["clean", "jpeg90", "jpeg75", "jpeg50", "down50", "blur1", "blur2", "whatsapp"]


def robustness_parts():
    file = E3_DIR / "metrics.csv"
    if not file.exists():
        return []
    m = pd.read_csv(file)
    unseen = m[m.generator.isin(UNSEEN)].groupby(["model", "condition"]).mean(numeric_only=True)
    parts = []
    for column, title in (("accuracy_t_95", "Accuracy at t_95, mean over the 7 unseen generators"),
                          ("accuracy_0.5", "Accuracy at 0.5, mean over the 7 unseen generators"),
                          ("tpr_at_5pct_fpr", "TPR at 5% FPR (comparison only), mean over the 7 unseen generators"),
                          ("average_precision", "AP, mean over the 7 unseen generators"),
                          ("fpr_t_95", "FPR that t_95 gives on the real test images, mean over the 7 unseen "
                                       "generators (5 on the clean holdout)")):
        rows = [[letter] + [pct(unseen.loc[(letter, c), column]) for c in CONDITION_ORDER] for letter in "ABC"]
        parts.append((title, ["Model"] + CONDITION_ORDER, rows, 1))
    for letter in "ABC":
        part = m[m.model == letter].set_index(["condition", "generator"]).accuracy_t_95
        rows = [[c] + [pct(part.loc[(c, g)]) for g in config.GENERATORS] + [pct(part.loc[c].loc[UNSEEN].mean())]
                for c in CONDITION_ORDER]
        parts.append((f"Model {letter}: accuracy at t_95 per generator", ["Condition"] + config.GENERATORS
                      + ["mean unseen (7)"], rows, 1))
    return parts + size_test_parts()


SIZE_TEST_CAPTION = (
    " Size test (runs/E3_robustness/size_test/, Models B and C): arm R = the 1,000 real test photos of each "
    "generator resized (bicubic, shape kept) so that their shorter side equals the median shorter side of that "
    "generator's fakes (sizes in px in the column headers), scored against the fakes at their own size; arm F = the "
    "1,000 fakes of each generator resized to a shorter side of 375 px (median of the real photos), scored "
    "against the real photos at their own size. Order: resize, then the condition (clean or jpeg50), then the "
    "`jpeg` protocol and the model's preprocess. Cells: own size -> resized; the own-size numbers are those of "
    "the robustness run on the same images. Same t_95 as above.")


def size_test_parts():
    file = E3_DIR / "size_test" / "metrics.csv"
    if not file.exists():
        return []
    raw = pd.read_csv(file)
    m = raw.set_index(["model", "arm", "condition", "generator", "version"]).sort_index()
    resized = raw[raw.version == "resized"]
    fake_size = dict(zip(resized[resized.arm == "R"].generator, resized[resized.arm == "R"]["size"]))
    real_size = int(resized[resized.arm == "F"]["size"].iloc[0])
    titles = {"R": lambda g: f"{g} (to {int(fake_size[g])})", "F": lambda g: f"{g} ({int(fake_size[g])} to {real_size})"}
    parts = []
    for arm, column, what in (("R", "fpr_t_95", "FPR at t_95 on the real photos"),
                              ("F", "tpr_t_95", "TPR at t_95 on the fakes"),
                              ("R", "accuracy_t_95", "accuracy at t_95"),
                              ("F", "accuracy_t_95", "accuracy at t_95")):
        header = ["Model", "Condition"] + [titles[arm](g) for g in config.GENERATORS] + ["mean unseen (7)"]
        rows = []
        for letter in ("B", "C"):
            for condition in ("clean", "jpeg50"):
                own = [m.loc[(letter, arm, condition, g, "own size"), column] for g in config.GENERATORS]
                new = [m.loc[(letter, arm, condition, g, "resized"), column] for g in config.GENERATORS]
                mean_own = sum(o for o, g in zip(own, config.GENERATORS) if g in UNSEEN) / len(UNSEEN)
                mean_new = sum(n for n, g in zip(new, config.GENERATORS) if g in UNSEEN) / len(UNSEEN)
                rows.append([letter, condition] + [f"{pct(o)} -> {pct(n)}" for o, n in zip(own, new)]
                            + [f"{pct(mean_own)} -> {pct(mean_new)}"])
        name = "real photos resized to the fake size" if arm == "R" else "fakes resized to 375 px"
        parts.append((f"Size test, arm {arm} ({name}): {what}, own size -> resized", header, rows, 2))
    return parts


def robustness_caption():
    return ROBUSTNESS_CAPTION + (SIZE_TEST_CAPTION if (E3_DIR / "size_test" / "metrics.csv").exists() else "")


# ---- registry -------------------------------------------------------------------------------

def tables():
    """[(name, caption, parts)] of every experiment table whose experiment has run."""
    out = []
    registry = (
        ("T7_extra_test", lambda: extra_test_caption(), extra_test_parts),
        ("T8_error_analysis", lambda: ERROR_CAPTION, error_parts),
        ("T9_robustness", robustness_caption, robustness_parts),
        ("T10_data_size", lambda: DATA_SIZE_CAPTION, data_size_parts),
    )
    for name, caption, parts_fn in registry:
        parts = parts_fn()
        if parts:
            out.append((name, caption(), parts))
    return out
