"""Experiment 2: error analysis (table T8, finding F13).

Main steps (see also "sample" and "sheets" below):

  export   writes the lists of errors, the tag sheets to fill in by hand, contact
           sheets and (part a) occlusion heatmaps
  count    reads the filled tag sheets and counts errors per tag (error rate per tag)

Part a, extra test: Model C at its holdout threshold t_95, on the images of
  runs/E1_extra_test/logits_as_is.csv (run scripts/extra_test.py first), without the
  ImageNet content control (RealImageNet), which is not part of the extra test.
  false alarm = real photo with a logit above t_95; miss = fake image at or below t_95.
  Also listed: the decisions of Models A and B at their own t_95. Occlusion maps of
  Model C for up to 10 errors of each type (the farthest from t_95 first).
  Real sets: random COCO photos (RealCOCO) and object-centred COCO photos of our prompt
  subjects (RealCOCO_object, which replaced the planned phone photos). After a change to
  the extra test: re-run extra_test.py, then "export --part extra" (filled tags are kept).

Part b, GenImage test: the test images that ALL THREE of Models A, B and C get
  wrong at their own t_95 (saved logits in runs/<run>/logits/), per generator. These
  are many, so the tag sheet holds a random sample (seed 42) of them per generator
  and class, plus an equal sample of the other images of the same group as the
  comparison (for the error rate per tag). Occlusion maps of Model C for at most one
  error per generator and type (the one farthest from C's t_95).

Real photos never go into results/: every picture that shows a real photo of the
extra test (contact sheets, heatmaps) is written to extra_test/Real_private/, which
is in .gitignore (extra_test/Real*/). Fake images of the extra test are ours and are
already in git; GenImage pictures are treated like the heatmap figures of the report.

Tag sheets (tags.csv) are never overwritten: tags already filled in are kept when the
export runs again. Fill a tag column with 1 (or x) when the tag applies, set
reviewed = 1 when a row has been looked at.

Tagging by hand: the "sample" step cuts every tag sheet with more than 60 rows to a
seed-42 sample of 60, shuffled and numbered (tags_sample.csv); fill that one. What would
reveal the group of a row (error or comparison, logits, weights) is kept in
tags_sample_key.csv, so the tagging is blind to it; "count" joins the key back in and
re-weights. The "sheets" step draws one numbered contact sheet per sample
(tags_sample_sheet.jpg; number = the "row" column); the extra one shows real photos and
goes to extra_test/Real_private/.

Run:  .venv\\Scripts\\python scripts\\error_analysis.py export                 (parts a and b)
      .venv\\Scripts\\python scripts\\error_analysis.py export --part extra    (part a only)
      .venv\\Scripts\\python scripts\\error_analysis.py sample                 (60-row sheets to tag)
      .venv\\Scripts\\python scripts\\error_analysis.py sheets                 (numbered contact sheets)
      .venv\\Scripts\\python scripts\\error_analysis.py count                  (after tagging)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src import config, metrics, thresholds
from src.plots import TEXT, TEXT_SOFT, plt
from src.report import load_finished_runs, main_run

OUT = config.RESULTS_DIR / "error_analysis"
PRIVATE = config.ROOT / "extra_test" / "Real_private" / "error_analysis"     # git-ignored
E1_DIR = config.RUNS_DIR / "E1_extra_test"
MODELS = {"A": "resnet50", "B": "linearprobe", "C": "cliplora"}
CONTROL_SETS = {"RealImageNet"}   # content control of Experiment 1 (ImageNet photos): not part of the extra test
# Short fixed tag lists (2026-12-20). night_or_low_light and text_or_document are kept from the
# first list because a hypothesis written before the export names them; the other real tags come
# from what the contact sheets show by eye, so their rates are exploratory. portrait_blur and
# screenshot (first list) were meant for phone photos, which were replaced by object-centred COCO
# photos, so they stay out. A row can have several tags.
REAL_TAGS = ["black_and_white", "filter_or_edit", "studio_or_product", "close_up_or_pattern", "night_or_low_light",
             "text_or_document", "other"]
FAKE_TAGS = ["illustration_or_art", "smooth_or_low_detail", "visible_artifacts", "faces", "text_in_image", "other"]
TAG_COLUMNS = ["reviewed"] + [f"real_{t}" for t in REAL_TAGS] + [f"fake_{t}" for t in FAKE_TAGS] + ["notes"]
SAMPLE_PER_GROUP = 20          # part b: errors (and as many comparison images) per generator and class
HEATMAPS_PER_TYPE = 10         # part a: occlusion maps for up to this many errors of each type
HAND_SAMPLE = 60               # "sample" step: a tag sheet longer than this is cut to this many rows (seed 42)
# tags_sample.csv shows only these and the tag columns. Not even the path: in 2b it names the
# generator folder, and most shared misses come from ADM, VQDM and BigGAN.
SHOWN_COLUMNS = ["row", "kind"]
KEY_FILE = "tags_sample_key.csv"               # the group of each sampled row, hidden from the tagger


# ---- helpers ---------------------------------------------------------------------------

def model_runs():
    finished = load_finished_runs()
    return {letter: config.RUNS_DIR / main_run(model, finished)["config"]["run_name"]
            for letter, model in MODELS.items()}


def t95_of(run_dir):
    saved = pd.read_csv(run_dir / "logits" / "holdout.csv")
    return thresholds.threshold_for(saved.logit[saved.label == 0].to_numpy(), 0.05)


def short(name, width):
    """Cut a file name to width characters (textwrap.shorten would drop a long name without spaces)."""
    return name if len(name) <= width else name[:width - 3] + "..."


def thumbnail(path, size=220):
    img = ImageOps.exif_transpose(Image.open(config.ROOT / path)).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    return img


def contact_sheet(rows, title, out_path, columns=6):
    """Thumbnails with the file name and Model C's logit under each. Several pages if needed."""
    if len(rows) == 0:
        return []
    written, per_page = [], columns * 6
    for page, start in enumerate(range(0, len(rows), per_page), start=1):
        part = rows.iloc[start:start + per_page]
        n_rows = int(np.ceil(len(part) / columns))
        fig, axes = plt.subplots(n_rows, columns, figsize=(2.1 * columns, 2.45 * n_rows + 0.6), dpi=110,
                                 squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, part.itertuples()):
            ax.imshow(thumbnail(row.path))
            name = short(Path(row.path).name, 28)
            ax.set_title(f"{name}\nC logit {row.logit_C:+.2f}", fontsize=7, color=TEXT)
        pages = f" (page {page} of {int(np.ceil(len(rows) / per_page))})" if len(rows) > per_page else ""
        fig.suptitle(title + pages, x=0.01, ha="left", fontsize=10, fontweight="bold", color=TEXT)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = out_path if page == 1 else out_path.with_name(f"{out_path.stem}_p{page}{out_path.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        # JPEG: the sheets are photos, as PNG they were about 1.5 MB each (38 MB in git for part b)
        fig.savefig(path, bbox_inches="tight", pil_kwargs={"quality": 85})
        plt.close(fig)
        written.append(path)
    return written


def write_tags(rows, path):
    """Write the tag sheet, keeping every tag already filled in (matched by path)."""
    sheet = rows.copy()
    for column in TAG_COLUMNS:
        sheet[column] = ""
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("").set_index("path")
        for column in TAG_COLUMNS:
            if column in old.columns:
                known = sheet.path.isin(old.index)
                sheet.loc[known, column] = old.loc[sheet.path[known], column].to_numpy()
        lost = sorted(set(old.index) - set(sheet.path))
        filled = [p for p in lost if (old.loc[p, [c for c in TAG_COLUMNS if c in old.columns]] != "").any()]
        if filled:
            keep = old.loc[filled].reset_index()
            sheet = pd.concat([sheet, keep], ignore_index=True)
            print(f"note: {len(filled)} tagged rows of {path.name} are no longer in the list; kept at the end")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False)
    return sheet


# ---- part a: extra test -------------------------------------------------------------------

def extra_errors(runs_by_letter):
    logits = pd.read_csv(E1_DIR / "logits_as_is.csv")
    logits = logits[~logits.set.isin(CONTROL_SETS)].reset_index(drop=True)   # the ImageNet control is not the extra test
    rows = logits[["path", "set", "kind", "label"]].copy()
    for letter, model in MODELS.items():
        cut = t95_of(runs_by_letter[letter])
        rows[f"logit_{letter}"] = logits[model]
        rows[f"t95_{letter}"] = cut
        rows[f"decision_{letter}"] = np.where(logits[model] > cut, "fake", "real")
        rows[f"wrong_{letter}"] = (rows[f"decision_{letter}"] == "fake") != (rows.label == 1)
    rows["error_type"] = np.where(~rows.wrong_C, "", np.where(rows.label == 0, "false alarm", "miss"))
    rows["wrong_A_B_C"] = rows.wrong_A & rows.wrong_B & rows.wrong_C
    return rows


def heatmap_figure(rows, inputs, maps, title, out_path):
    from src.plots import heatmap_examples
    pictures = inputs
    labels = rows.generator if "generator" in rows.columns else [short(Path(p).name, 16) for p in rows.path]
    titles = [f"{label}\n{v:+.2f}" for label, v in zip(labels, rows.logit_C)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    heatmap_examples(pictures, {"occlusion": maps}, {"occlusion": "occlusion\n(Model C)"}, titles, title,
                     "Occlusion map of Model C (passed the deletion test, T6). Orange = hiding this part lowers "
                     "the fake logit. Number = Model C's logit.", out_path)


class ModelC:
    """Model C (CLIP + LoRA) loaded once, for the occlusion maps of parts a and b."""

    def __init__(self, run_dir):
        import open_clip
        import torch
        import clip_lora
        from src.heatmaps import Detector
        from src.lora import TrainableWeights
        from src import runs

        cfg = runs.load_run_config(run_dir)
        model, self.preprocess = clip_lora.build_model(cfg)
        TrainableWeights(model).load_state_dict(
            runs.load_checkpoint(run_dir / "checkpoints" / "best.pt")["parts"]["weights"])
        self.mean = torch.tensor(open_clip.OPENAI_DATASET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(open_clip.OPENAI_DATASET_STD).view(3, 1, 1)
        self.detector = Detector("C", model, "vit", self.mean, self.std)
        self.batch = 128                  # copies per forward pass in occlusion(); halved if the GPU is full

    def maps(self, paths):
        """Occlusion maps, logits (as a check) and the 224 x 224 pictures the model saw."""
        import torch
        from extra_test import condition_step, open_upright
        from src.data import apply_variant
        from src.heatmaps import occlusion

        x = torch.stack([self.preprocess(apply_variant(condition_step(open_upright(p)[0], "as_is"),
                                                       config.MAIN_VARIANT)) for p in paths])
        while True:
            try:
                maps = occlusion(self.detector, x, batch=self.batch)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.batch == 1:
                    raise
                self.batch //= 2               # speed only: the maps do not depend on it
                print(f"  GPU full, occlusion batch lowered to {self.batch}")
        check = self.detector.logits(x, batch=min(self.batch, 32))
        pictures = (x * self.std + self.mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        return maps, check, pictures


def save_heatmaps(model_c, part, title, folder, name):
    """Occlusion maps of Model C for the rows of part: figure, maps (.npy) and logits (.csv)."""
    maps, check, pictures = model_c.maps(list(part.path))
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"occlusion_{name}.npy", maps)
    keep = [c for c in ("path", "set", "generator", "kind", "logit_C") if c in part.columns]
    part[keep].assign(logit_check=check).to_csv(folder / f"occlusion_{name}.csv", index=False, float_format="%.4f")
    heatmap_figure(part, pictures, maps, title, folder / f"heatmaps_{name}.png")
    print(f"  heatmaps {name}: {len(part)} images, largest logit difference to the saved logit "
          f"{np.abs(check - part.logit_C.to_numpy()).max():.3f}")
    return folder / f"heatmaps_{name}.png"


def extra_heatmaps(errors, model_c):
    """Occlusion maps of Model C for up to 10 errors of each type (the clearest errors first)."""
    written = []
    for error_type in ("miss", "false alarm"):
        part = errors[errors.error_type == error_type].copy()
        part["distance"] = (part.logit_C - part.t95_C).abs()
        part = part.sort_values("distance", ascending=False).head(HEATMAPS_PER_TYPE)
        if part.empty:
            print(f"  heatmaps: no {error_type} of Model C, nothing to draw")
            continue
        name = "misses" if error_type == "miss" else "false_alarms"
        folder = OUT / "extra" if error_type == "miss" else PRIVATE / "extra"
        title = (f"Extra test: {'fakes Model C missed' if error_type == 'miss' else 'real photos C called fake'}"
                 f" (t_95 = {part.t95_C.iloc[0]:.2f})")
        written.append(save_heatmaps(model_c, part, title, folder, name))
    return written


def export_extra(runs_by_letter, model_c):
    rows = extra_errors(runs_by_letter)
    errors = rows[rows.error_type != ""]
    out = OUT / "extra"
    out.mkdir(parents=True, exist_ok=True)
    columns = ["path", "set", "kind", "error_type"] + [f"{k}_{l}" for l in MODELS for k in ("logit", "decision")] \
        + ["t95_C", "wrong_A_B_C"]
    errors[columns].to_csv(out / "errors.csv", index=False, float_format="%.4f")
    # every image goes into the tag sheet, so that the error RATE per tag can be counted
    write_tags(rows[["path", "set", "kind"]].assign(error_C=rows.wrong_C.astype(int),
                                                     wrong_A_B_C=rows.wrong_A_B_C.astype(int)),
               out / "tags.csv")
    sheets = []
    for (group, error_type), part in errors.groupby(["set", "error_type"]):
        part = part.sort_values("logit_C", ascending=error_type == "false alarm")
        folder = PRIVATE / "extra" if error_type == "false alarm" else out
        sheets += contact_sheet(part, f"Extra test, Model C at t_95: {group}, {error_type}s ({len(part)})",
                                folder / f"contact_{group}_{error_type.replace(' ', '_')}s.jpg")
    summary = (rows.groupby(["set", "kind"])
               .agg(images=("path", "size"), errors_C=("wrong_C", "sum"), errors_A=("wrong_A", "sum"),
                    errors_B=("wrong_B", "sum"), errors_A_B_C=("wrong_A_B_C", "sum")).reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    print("part a (extra test, t_95):")
    print(summary.to_string(index=False))
    if model_c is not None:
        sheets += extra_heatmaps(errors, model_c)
    return sheets


# ---- part b: GenImage -----------------------------------------------------------------------

def genimage_errors(runs_by_letter):
    frames = []
    cuts = {letter: t95_of(run_dir) for letter, run_dir in runs_by_letter.items()}
    for generator in config.GENERATORS:
        merged = None
        for letter, run_dir in runs_by_letter.items():
            saved = pd.read_csv(run_dir / "logits" / f"{generator}.csv")
            saved = saved.rename(columns={"logit": f"logit_{letter}"})
            merged = saved if merged is None else merged.merge(saved, on=["path", "label"], how="inner")
        assert len(merged) == 2000, f"{generator}: {len(merged)} rows after joining A, B and C"
        merged["generator"] = generator
        for letter in MODELS:
            merged[f"decision_{letter}"] = np.where(merged[f"logit_{letter}"] > cuts[letter], "fake", "real")
            merged[f"wrong_{letter}"] = (merged[f"decision_{letter}"] == "fake") != (merged.label == 1)
        frames.append(merged)
    rows = pd.concat(frames, ignore_index=True)
    rows["kind"] = np.where(rows.label == 1, "fake", "real")
    rows["wrong_A_B_C"] = rows.wrong_A & rows.wrong_B & rows.wrong_C
    rows["error_type"] = np.where(~rows.wrong_A_B_C, "", np.where(rows.label == 0, "false alarm", "miss"))
    return rows, cuts


def genimage_heatmaps(rows, cuts, model_c):
    """Occlusion maps of Model C for the errors of all three models: for each error type, at most one
    image per generator, the one whose logit is farthest from C's t_95 (so at most 8 per type)."""
    written = []
    errors = rows[rows.wrong_A_B_C].copy()
    errors["distance"] = (errors.logit_C - cuts["C"]).abs()
    for error_type in ("miss", "false alarm"):
        part = errors[errors.error_type == error_type]
        if part.empty:
            print(f"  heatmaps: no {error_type} shared by A, B and C")
            continue
        part = (part.sort_values("distance", ascending=False).groupby("generator", sort=False).head(1)
                .set_index("generator").loc[[g for g in config.GENERATORS if g in set(part.generator)]].reset_index())
        name = "misses" if error_type == "miss" else "false_alarms"
        title = (f"GenImage: {'fakes' if error_type == 'miss' else 'real photos'} wrong for A, B and C "
                 f"(C's t_95 = {cuts['C']:.2f})")
        written.append(save_heatmaps(model_c, part, title, OUT / "genimage", name))
    return written


def export_genimage(runs_by_letter, model_c):
    rows, cuts = genimage_errors(runs_by_letter)
    out = OUT / "genimage"
    out.mkdir(parents=True, exist_ok=True)
    errors = rows[rows.wrong_A_B_C]
    columns = ["generator", "path", "kind", "error_type"] + [f"{k}_{l}" for l in MODELS for k in ("logit", "decision")]
    errors[columns].to_csv(out / "errors.csv", index=False, float_format="%.4f")

    # tag sheet: a sample of the errors and of the other images, per generator and class
    rng = np.random.default_rng(config.SEED)
    picked = []
    for (generator, kind), group in rows.groupby(["generator", "kind"], sort=False):
        for is_error, part in ((True, group[group.wrong_A_B_C]), (False, group[~group.wrong_A_B_C])):
            take = min(SAMPLE_PER_GROUP, len(part))
            chosen = part.iloc[np.sort(rng.choice(len(part), size=take, replace=False))] if take else part.iloc[:0]
            picked.append(chosen.assign(sample="error" if is_error else "comparison",
                                        group_size=len(part), weight=len(part) / max(take, 1)))
    sample = pd.concat(picked, ignore_index=True)
    write_tags(sample[["path", "generator", "kind", "sample", "group_size", "weight"]].assign(
        logit_A=sample.logit_A.round(3), logit_B=sample.logit_B.round(3), logit_C=sample.logit_C.round(3)),
        out / "tags.csv")
    sheets = []
    for (generator, kind, which), part in sample.groupby(["generator", "kind", "sample"], sort=False):
        word = {"error": "wrong for A, B and C", "comparison": "comparison sample (not wrong for all three)"}[which]
        sheets += contact_sheet(part, f"GenImage {generator}, {kind}: {word}, {len(part)} of {part.group_size.iloc[0]}",
                                out / "sheets" / f"{generator}_{kind}_{which}.jpg")
    summary = (rows.groupby(["generator", "kind"], sort=False)
               .agg(images=("path", "size"), wrong_A=("wrong_A", "sum"), wrong_B=("wrong_B", "sum"),
                    wrong_C=("wrong_C", "sum"), wrong_A_B_C=("wrong_A_B_C", "sum")).reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame([{"model": letter, "t_95": cut} for letter, cut in cuts.items()]).to_csv(
        out / "thresholds.csv", index=False, float_format="%.6f")
    print("part b (GenImage, all of A, B and C wrong at their own t_95):")
    print(summary.to_string(index=False))
    if model_c is not None:
        sheets += genimage_heatmaps(rows, cuts, model_c)
    return sheets


# ---- count ------------------------------------------------------------------------------------

def is_set(value):
    return str(value).strip().lower() not in ("", "0", "nan", "no", "false")


def count_part(sheet, part_name, error_column, weight_column=None):
    """Error rate per tag among the reviewed rows, plus two reference rows per class: "(all reviewed)"
    and "(no tag)". With weights (the samples) the rate is re-weighted, and its 95% Wilson interval
    uses the effective sample size n_eff = (sum w)^2 / sum w^2 (Kish), so rows with large weights
    count for less than one row each."""
    reviewed = sheet[sheet.reviewed.map(is_set)]
    rows = []
    for kind, tags in (("real", REAL_TAGS), ("fake", FAKE_TAGS)):
        part = reviewed[reviewed.kind == kind]
        errors = part[error_column].map(is_set)
        tagged = pd.DataFrame({tag: part[f"{kind}_{tag}"].map(is_set) for tag in tags}, index=part.index)
        groups = [("(all reviewed)", pd.Series(True, index=part.index))]
        groups += [(tag, tagged[tag]) for tag in tags]
        groups += [("(no tag)", ~tagged.any(axis=1))]
        for tag, has in groups:
            n_tag, n_err = int(has.sum()), int((has & errors).sum())
            row = {"part": part_name, "kind": kind, "tag": tag, "reviewed": len(part), "with_tag": n_tag,
                   "errors_with_tag": n_err, "errors_reviewed": int(errors.sum())}
            if weight_column:
                w = part.loc[has, weight_column].astype(float)
                rate = (w[errors[has]].sum() / w.sum()) if n_tag else np.nan
                n_eff = (w.sum() ** 2 / (w ** 2).sum()) if n_tag else 0.0
                row["weighted_error_rate"], row["n_eff"] = rate, n_eff
                row["ci_low"], row["ci_high"] = (metrics.wilson_interval(rate * n_eff, n_eff) if n_tag
                                                 else (np.nan, np.nan))
            else:
                row["error_rate"] = n_err / n_tag if n_tag else np.nan
                row["ci_low"], row["ci_high"] = metrics.wilson_interval(n_err, n_tag)
            rows.append(row)
    return pd.DataFrame(rows)


def stratified(sheet, strata, n_per_stratum, rng):
    """n rows (or all, if fewer) from each stratum, at random; weight = stratum size / rows taken."""
    picked = []
    for key, part in sheet.groupby(strata, sort=False):
        n = n_per_stratum[key] if isinstance(n_per_stratum, dict) else n_per_stratum
        take = min(n, len(part))
        chosen = part.iloc[np.sort(rng.choice(len(part), size=take, replace=False))]
        picked.append(chosen.assign(stratum_size=len(part), stratum_weight=len(part) / take))
    return pd.concat(picked, ignore_index=True)


def hand_sample():
    """Cut each tag sheet with more than HAND_SAMPLE rows to HAND_SAMPLE rows for tagging by hand
    (tags_sample.csv), and bring tags.csv to the current tag columns. Seed 42.

    extra:    Model C has no misses on the fakes, so only the COCO photos are sampled: all of
              C's false alarms, the rest of the 60 from C's other COCO photos.
    genimage: 15 rows from each of: false alarms, misses, real comparison, fake comparison.
              The weight of a row is its weight in tags.csv times stratum size / rows taken.

    The sample is shuffled (seed 42) and numbered (column "row"), and tags_sample.csv shows only
    row, real/fake and the tag columns. The path, the generator, the group (error_C, sample), the
    logits and the weights go to tags_sample_key.csv, so the tagging is blind to the group.
    """
    rng = np.random.default_rng(config.SEED)
    tag_like = set(TAG_COLUMNS) | {c for c in pd.read_csv(OUT / "extra" / "tags.csv", nrows=0).columns
                                   if c.startswith(("real_", "fake_"))}
    for part in ("extra", "genimage"):
        path = OUT / part / "tags.csv"
        if not path.exists():
            continue
        full = pd.read_csv(path)
        base = full[[c for c in full.columns if c not in tag_like]]
        write_tags(base, path)                                   # same rows, current tag columns
        if len(base) <= HAND_SAMPLE:
            print(f"{part}: {len(base)} rows, no sample needed")
            continue
        if part == "extra":
            coco = base[base.set == "RealCOCO"]
            n_errors = int(coco.error_C.sum())
            sample = stratified(coco, "error_C", {1: n_errors, 0: HAND_SAMPLE - n_errors}, rng)
            sample["sample_weight"] = sample.stratum_weight
        else:
            sample = stratified(base, ["sample", "kind"], HAND_SAMPLE // 4, rng)
            sample["sample_weight"] = sample.weight * sample.stratum_weight
        sample = sample.drop(columns="stratum_weight")
        print(f"{part}: {len(base)} rows -> tags_sample.csv with {len(sample)} rows (seed {config.SEED})")
        print(sample.groupby([c for c in ("set", "sample", "kind", "error_C") if c in sample.columns]).size()
              .to_string())
        # Blind tagging: shuffle the rows (own seed-42 generator, so the rows drawn above stay the
        # same) and keep everything that reveals the group (error or comparison, logits, weights)
        # in a separate key file; "count" joins it back in by row.
        sample = sample.iloc[np.random.default_rng(config.SEED).permutation(len(sample))].reset_index(drop=True)
        sample.insert(0, "row", np.arange(1, len(sample) + 1))
        write_blind(sample, part)
        print(f"  shuffled; tags_sample.csv shows {', '.join(SHOWN_COLUMNS)} and the tags; moved to {KEY_FILE}: "
              f"{', '.join(c for c in sample.columns if c not in SHOWN_COLUMNS)}")


def write_blind(sample, part):
    """tags_sample.csv (row, kind, tags) and tags_sample_key.csv (row and every other column).
    Tags already filled in are kept, matched by path through the old key."""
    target, key_file = OUT / part / "tags_sample.csv", OUT / part / KEY_FILE
    sheet = sample[["path"] + SHOWN_COLUMNS].copy()
    for column in TAG_COLUMNS:
        sheet[column] = ""
    if target.exists():
        old = pd.read_csv(target, dtype=str).fillna("")
        if "path" not in old.columns:                                   # blind sheet: path is in the key
            old = old.merge(pd.read_csv(key_file, dtype=str)[["row", "path"]], on="row")
        old = old.set_index("path")
        known = sheet.path.isin(old.index)
        for column in TAG_COLUMNS:
            if column in old.columns:
                sheet.loc[known, column] = old.loc[sheet.path[known], column].to_numpy()
        filled = old[(old[[c for c in TAG_COLUMNS if c in old.columns]] != "").any(axis=1)]
        dropped = filled[~filled.index.isin(sheet.path)]
        if len(dropped):
            dropped.reset_index().to_csv(OUT / part / "tags_sample_dropped.csv", index=False)
            print(f"note: {len(dropped)} tagged rows are no longer in the sample; saved to tags_sample_dropped.csv")
    sheet.drop(columns="path").to_csv(target, index=False)
    sample[["row"] + [c for c in sample.columns if c not in SHOWN_COLUMNS]].to_csv(key_file, index=False)


def numbered_sheets(columns=10):
    """One numbered contact sheet per tags_sample.csv, for tagging by hand. The number above each
    image is the "row" column of the CSV (the rows are shuffled, so the order says nothing about
    the group). Only the number and real/fake (which tag columns apply) are shown: not the
    generator, not whether the image is an error. The extra sheet shows real photos: it goes to
    extra_test/Real_private/ (not in git); the GenImage sheet goes next to its CSV."""
    written = []
    for part, folder in (("extra", PRIVATE / "extra"), ("genimage", OUT / "genimage")):
        path = OUT / part / "tags_sample.csv"
        if not path.exists():
            continue
        sheet = sample_with_key(part).assign(row=lambda d: d.row.astype(int)).sort_values("row")
        n_rows = int(np.ceil(len(sheet) / columns))
        fig, axes = plt.subplots(n_rows, columns, figsize=(2.3 * columns, 2.55 * n_rows + 0.5), dpi=120,
                                 squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, sheet.itertuples()):
            ax.imshow(thumbnail(row.path, size=300))
            ax.set_title(f"#{row.row}", fontsize=13, fontweight="bold", color=TEXT, loc="left", pad=3)
            ax.set_title(row.kind, fontsize=9, color=TEXT_SOFT, loc="right", pad=4)
        fig.suptitle(f"{part}/tags_sample.csv: {len(sheet)} images, number = the \"row\" column of the CSV",
                     x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        out = folder / "tags_sample_sheet.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", pil_kwargs={"quality": 88})
        plt.close(fig)
        written.append(out)
        print(f"wrote {out.relative_to(config.ROOT)} ({len(sheet)} images)")
    return written


def sample_with_key(part):
    """tags_sample.csv of one part with its key (path, group, logits, weights) joined back in by row.
    Do not change the "row" column while tagging; sorting or reordering the rows is fine."""
    sheet = pd.read_csv(OUT / part / "tags_sample.csv", dtype=str).fillna("")
    key = pd.read_csv(OUT / part / KEY_FILE, dtype=str).fillna("")
    if sorted(sheet.row) != sorted(key.row) or sheet.row.duplicated().any():
        raise SystemExit(f"{part}: the 'row' column of tags_sample.csv does not match {KEY_FILE}")
    return sheet.merge(key.drop(columns="kind", errors="ignore"), on="row", how="left", validate="one_to_one")


def count():
    """Counts tags_sample.csv where it exists (weighted, with its key joined in), else tags.csv."""
    tables = []
    extra = OUT / "extra" / "tags_sample.csv"
    if extra.exists():
        tables.append(count_part(sample_with_key("extra"), "extra test (Model C, t_95), sample of 60",
                                 "error_C", "sample_weight"))
    elif (OUT / "extra" / "tags.csv").exists():
        tables.append(count_part(pd.read_csv(OUT / "extra" / "tags.csv", dtype=str).fillna(""),
                                 "extra test (Model C, t_95)", "error_C"))
    genimage = OUT / "genimage" / "tags_sample.csv"
    weight = "sample_weight"
    if not genimage.exists():
        genimage, weight = OUT / "genimage" / "tags.csv", "weight"
    if genimage.exists():
        sheet = sample_with_key("genimage") if weight == "sample_weight" else pd.read_csv(genimage, dtype=str).fillna("")
        sheet["is_error"] = (sheet["sample"] == "error").astype(int).astype(str)
        tables.append(count_part(sheet, "GenImage (A, B and C all wrong, t_95)", "is_error", weight))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "tag_counts.csv", index=False, float_format="%.4f")
    per_kind = table.groupby(["part", "kind"], sort=False).reviewed.first()     # same count on every tag row
    for part in table["part"].unique():
        counts = per_kind[part]
        print(f"{part}: {counts.sum()} rows reviewed ({counts['real']} real, {counts['fake']} fake; see tag_counts.csv)")
    print(f"wrote {(OUT / 'tag_counts.csv').relative_to(config.ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["export", "sample", "sheets", "count"])
    parser.add_argument("--part", choices=["extra", "genimage", "both"], default="both",
                        help="extra = part a (re-run it when the extra test changes), genimage = part b")
    parser.add_argument("--no-heatmaps", action="store_true", help="without the occlusion maps (no GPU)")
    args = parser.parse_args()
    if args.step == "count":
        count()
        return
    if args.step == "sample":
        hand_sample()
        return
    if args.step == "sheets":
        numbered_sheets()
        return
    runs_by_letter = model_runs()
    model_c = None if args.no_heatmaps else ModelC(runs_by_letter["C"])
    written = []
    if args.part in ("extra", "both"):
        written += export_extra(runs_by_letter, model_c)
    if args.part in ("genimage", "both"):
        written += export_genimage(runs_by_letter, model_c)
    private = [p for p in written if PRIVATE in p.parents]
    print(f"wrote {len(written)} pictures; {len(private)} show real photos and are in "
          f"{PRIVATE.relative_to(config.ROOT)} (not in git)")


if __name__ == "__main__":
    main()
