"""Extra test, content control: copy 200 real ImageNet photos into extra_test/RealImageNet (seed 42).

The photos are the real ("nature") val images of the 8 GenImage test folders, 25 per folder.
ImageNet photos are mostly centred on one object, like our ChatGPT and Gemini fakes, so the
content differs less from the fakes than the COCO scenes do. They are a comparison only:
they come from the same source (ImageNet) as the real holdout images that set t_95, so they
cannot test whether the threshold carries over to other photos, and they choose nothing.

The draw: one numpy generator with seed 42; for each generator in config.GENERATORS order,
25 of its 1,000 real val images (paths sorted first, as listed in results/index.csv). A file
name that was already drawn from another folder is not drawn twice (the 8,000 names are all
different in our copy of GenImage, so this never happens there).

Files are copied as "<generator>_<original name>"; the list with SHA-256 is written to
results/extra_test/realimagenet_files.csv (committed). The folder is never committed
(it matches extra_test/Real*/ in .gitignore).

Run:  .venv\\Scripts\\python scripts\\sample_imagenet.py
"""
import csv
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np
import pandas as pd

from src import config

OUT_DIR = config.ROOT / "extra_test" / "RealImageNet"
LIST_CSV = config.RESULTS_DIR / "extra_test" / "realimagenet_files.csv"
PER_GENERATOR = 25


def main():
    index = pd.read_csv(config.RESULTS_DIR / "index.csv")
    real_val = index[(index.split == "val") & (index.label == 0)]
    rng = np.random.default_rng(config.SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, taken = [], set()
    for generator in config.GENERATORS:
        paths = sorted(p for p in real_val[real_val.generator == generator].path
                       if Path(p).name not in taken)
        picked = sorted(paths[i] for i in rng.choice(len(paths), size=PER_GENERATOR, replace=False))
        for source in picked:
            taken.add(Path(source).name)
            target = OUT_DIR / f"{generator}_{Path(source).name}"
            data = (config.ROOT / source).read_bytes()
            if not target.exists() or target.read_bytes() != data:
                shutil.copyfile(config.ROOT / source, target)
            rows.append({"file": target.name, "generator": generator, "source": source,
                         "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    extra = sorted(p.name for p in OUT_DIR.iterdir() if p.name not in {r["file"] for r in rows})
    if extra:
        print(f"note: {len(extra)} other files are in {OUT_DIR} and are not part of the draw: {extra[:5]}")
    LIST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LIST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "generator", "source", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} photos to {OUT_DIR.relative_to(config.ROOT)} "
          f"and the list to {LIST_CSV.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
