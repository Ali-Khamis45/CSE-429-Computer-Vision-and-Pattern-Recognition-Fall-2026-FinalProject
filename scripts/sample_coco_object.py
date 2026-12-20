"""Extra test: object-centred COCO photos of the same subjects as our fakes (seed 42).

They replace the phone photos, which there was no time to collect. The 200 random COCO
photos (extra_test/RealCOCO) show everyday scenes; our fakes show one centred subject.
This set keeps COCO as the source but picks photos of one large object of a subject
that our fakes also show.

Steps:
  1. Map the 50 subjects of our fakes to COCO categories (SUBJECTS below; written to
     results/extra_test/coco_subject_mapping.csv). The subjects are those the fake images
     show (ChatGPT file names; the Gemini images follow the same numbers, checked by eye:
     03/04 are both dogs in swapped order, 10/11 swap espresso cup and teapot).
  2. From instances_val2017.json (COCO 2017 annotations, in
     extra_test/RealCOCO_annotations/annotations_trainval2017.zip, not in git): keep a
     photo when its largest annotated object (by mask area, any category, ties excluded)
     is of a mapped category, is not a crowd region, and covers at least 25% of the image.
     Photos already in extra_test/RealCOCO are left out, so the two COCO sets do not overlap.
  3. Draw up to 200 photos, spread over the categories as evenly as possible: every
     category gets the same quota, a category with fewer candidates gives all it has, and
     the rest is shared out again; within a category the photos are drawn at random
     (seed 42, candidates sorted by file name first).
  4. Unzip the drawn photos from extra_test/Real.zip (COCO val2017) into
     extra_test/RealCOCO_object (not in git: it matches extra_test/Real*/).

Output (committed): results/extra_test/coco_subject_mapping.csv,
results/extra_test/realcoco_object_categories.csv (candidates and drawn per category),
results/extra_test/realcoco_object_files.csv (file, category, object share, sha256).

Run:  .venv\\Scripts\\python scripts\\sample_coco_object.py
"""
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd

from src import config

ANNOTATIONS_ZIP = config.ROOT / "extra_test" / "RealCOCO_annotations" / "annotations_trainval2017.zip"
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
PHOTOS_ZIP = config.ROOT / "extra_test" / "Real.zip"
OUT_DIR = config.ROOT / "extra_test" / "RealCOCO_object"
RESULTS = config.RESULTS_DIR / "extra_test"
RANDOM_COCO_LIST = RESULTS / "realcoco_files.csv"
N_PHOTOS = 200
MIN_SHARE = 0.25

# number: (subject of the ChatGPT image, subject of the Gemini image, COCO category or None, note)
SUBJECTS = {
    1: ("tabby cat", "tabby cat", "cat", ""),
    2: ("Egyptian Mau cat", "Egyptian cat", "cat", ""),
    3: ("golden retriever", "German shepherd", "dog", ""),
    4: ("German shepherd", "golden retriever", "dog", ""),
    5: ("goldfish", "goldfish", None, "COCO has no fish category"),
    6: ("hen", "hen", "bird", "COCO's bird category covers all birds"),
    7: ("goose", "goose", "bird", "COCO's bird category covers all birds"),
    8: ("horse-drawn hay cart", "horse-drawn cart", "horse", "the horse is the COCO object; the cart is not a category"),
    9: ("latte in a cup", "coffee mug", "cup", ""),
    10: ("teapot", "espresso cup", None, "ChatGPT: teapot, no COCO category; Gemini: espresso cup (cup)"),
    11: ("espresso in a glass cup", "teapot", "cup", "ChatGPT: espresso cup (cup); Gemini: teapot, no COCO category"),
    12: ("water bottle", "water bottle", "bottle", ""),
    13: ("banana", "banana", "banana", ""),
    14: ("orange", "orange", "orange", ""),
    15: ("lemon", "lemon", None, "COCO has no lemon category"),
    16: ("pomegranates", "pomegranate", None, ""),
    17: ("strawberry", "strawberry", None, ""),
    18: ("pineapple", "pineapple", None, ""),
    19: ("red bell pepper", "red bell pepper", None, ""),
    20: ("cucumber", "cucumber", None, ""),
    21: ("cabbage", "cabbage", None, "COCO's broccoli is another vegetable"),
    22: ("cauliflower", "cauliflower", None, "COCO's broccoli is another vegetable"),
    23: ("pepperoni pizza", "pizza", "pizza", ""),
    24: ("cheeseburger", "cheeseburger", "sandwich", "closest COCO category (COCO has no burger category)"),
    25: ("baguette", "baguette", None, "COCO has no bread category"),
    26: ("frying pan", "frying pan on a stove", None, "COCO's oven is not the pan"),
    27: ("toaster", "toaster", "toaster", ""),
    28: ("microwave", "microwave", "microwave", ""),
    29: ("refrigerator", "refrigerator", "refrigerator", ""),
    30: ("washing machine", "washing machine", None, ""),
    31: ("laptop", "laptop", "laptop", ""),
    32: ("keyboard", "keyboard", "keyboard", ""),
    33: ("computer mouse", "computer mouse", "mouse", ""),
    34: ("smartphone", "mobile phone", "cell phone", ""),
    35: ("TV remote", "TV remote", "remote", ""),
    36: ("wall clock", "wall clock", "clock", ""),
    37: ("sunglasses", "sunglasses", None, ""),
    38: ("backpack", "backpack", "backpack", ""),
    39: ("running shoe", "running shoe", None, ""),
    40: ("umbrella", "umbrella", "umbrella", ""),
    41: ("table lamp", "table lamp", None, ""),
    42: ("rocking chair", "rocking chair", "chair", ""),
    43: ("mountain bike", "mountain bike", "bicycle", ""),
    44: ("motor scooter", "motor scooter", "motorcycle", "COCO's motorcycle category includes scooters"),
    45: ("taxi", "taxi", "car", ""),
    46: ("minibus", "minibus", "bus", ""),
    47: ("traffic light", "traffic light", "traffic light", ""),
    48: ("park bench", "park bench", "bench", ""),
    49: ("mosque", "mosque", None, ""),
    50: ("fountain", "fountain", None, ""),
}


def quotas(counts, total):
    """Equal share per category; a category with fewer candidates gives all it has; repeat with the rest.
    The last few photos (fewer than the open categories) go to the categories in COCO id order."""
    quota = {c: 0 for c in counts}
    remaining = total
    open_cats = [c for c in counts if counts[c] > 0]
    while remaining > 0 and open_cats:
        share = max(1, remaining // len(open_cats))
        for c in open_cats:                                   # COCO id order
            add = min(share, counts[c] - quota[c], remaining)
            quota[c] += add
            remaining -= add
        open_cats = [c for c in open_cats if quota[c] < counts[c]]
    return quota


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    mapping = pd.DataFrame([{"number": n, "chatgpt_subject": a, "gemini_subject": b,
                             "coco_category": c if c else "unmatched", "note": note}
                            for n, (a, b, c, note) in SUBJECTS.items()])
    mapping.to_csv(RESULTS / "coco_subject_mapping.csv", index=False)

    with zipfile.ZipFile(ANNOTATIONS_ZIP) as archive:
        coco = json.loads(archive.read(ANNOTATIONS_MEMBER))
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    wanted = sorted({c for _, _, c, _ in SUBJECTS.values() if c})
    unknown = set(wanted) - set(categories.values())
    if unknown:
        raise SystemExit(f"not COCO categories: {sorted(unknown)}")
    wanted_ids = sorted(i for i, name in categories.items() if name in wanted)

    images = {im["id"]: im for im in coco["images"]}
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        by_image[a["image_id"]].append(a)
    already = set(pd.read_csv(RANDOM_COCO_LIST).file)

    candidates = defaultdict(list)
    for image_id, anns in by_image.items():
        im = images[image_id]
        areas = sorted((a["area"] for a in anns), reverse=True)
        top = max(anns, key=lambda a: a["area"])
        share = top["area"] / (im["width"] * im["height"])
        if (top["category_id"] in wanted_ids and not top["iscrowd"] and share >= MIN_SHARE
                and (len(areas) == 1 or areas[0] > areas[1]) and im["file_name"] not in already):
            candidates[top["category_id"]].append({"file": im["file_name"], "category": categories[top["category_id"]],
                                                   "object_share": round(share, 4), "width": im["width"],
                                                   "height": im["height"], "objects_in_photo": len(anns)})
    counts = {c: len(candidates[c]) for c in wanted_ids}
    quota = quotas(counts, N_PHOTOS)

    rng = np.random.default_rng(config.SEED)
    drawn = []
    for c in wanted_ids:                                      # COCO id order, so the draw depends only on the seed
        pool = sorted(candidates[c], key=lambda r: r["file"])
        if quota[c]:
            drawn += [pool[i] for i in sorted(rng.choice(len(pool), size=quota[c], replace=False))]
    pd.DataFrame([{"coco_category": categories[c], "candidates": counts[c], "drawn": quota[c],
                   "subjects": "; ".join(f"{n:02d} {a}" for n, (a, _, cat, _) in SUBJECTS.items()
                                         if cat == categories[c])} for c in wanted_ids]) \
        .to_csv(RESULTS / "realcoco_object_categories.csv", index=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PHOTOS_ZIP) as archive:
        for row in drawn:
            data = archive.read(f"val2017/{row['file']}")
            target = OUT_DIR / row["file"]                     # file name only: nothing is written outside OUT_DIR
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
            row["bytes"], row["sha256"] = len(data), hashlib.sha256(data).hexdigest()
    pd.DataFrame(drawn).to_csv(RESULTS / "realcoco_object_files.csv", index=False)
    extra = sorted(p.name for p in OUT_DIR.iterdir() if p.name not in {r["file"] for r in drawn})
    if extra:
        print(f"note: {len(extra)} other files are in {OUT_DIR} and are not part of the draw: {extra[:5]}")

    print(f"subjects: {len(mapping)}, matched {int((mapping.coco_category != 'unmatched').sum())}, "
          f"COCO categories {len(wanted)}")
    print(f"candidates (largest object of a mapped category, >= {MIN_SHARE:.0%} of the image, not in RealCOCO): "
          f"{sum(counts.values())}; drawn {len(drawn)}")
    print(", ".join(f"{categories[c]} {quota[c]}/{counts[c]}" for c in wanted_ids))
    print(f"wrote {len(drawn)} photos to {OUT_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
