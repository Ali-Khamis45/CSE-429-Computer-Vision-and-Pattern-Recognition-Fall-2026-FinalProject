"""Extra test: draw 200 real photos from COCO val2017 into extra_test/RealCOCO (seed 42).

extra_test/Real.zip holds the 5,000 photos of COCO val2017 (folder val2017/). Only the
200 drawn photos are unzipped. The file names are sorted first, so the draw depends
only on the seed and the zip's list of names, not on the order inside the zip.

extra_test/RealCOCO is never committed (it matches extra_test/Real*/ in .gitignore).
The list of the 200 names is written to results/extra_test/realcoco_files.csv, which
is committed, so the same photos can be drawn again.

Run:  .venv\\Scripts\\python scripts\\sample_coco.py
"""
import csv
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

import numpy as np

from src import config

ZIP_PATH = config.ROOT / "extra_test" / "Real.zip"
OUT_DIR = config.ROOT / "extra_test" / "RealCOCO"
LIST_CSV = config.RESULTS_DIR / "extra_test" / "realcoco_files.csv"
N_PHOTOS = 200


def main():
    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = sorted(n for n in archive.namelist()
                       if n.startswith("val2017/") and n.lower().endswith(".jpg"))
        print(f"{ZIP_PATH.name}: {len(names)} photos in val2017/")
        rng = np.random.default_rng(config.SEED)
        picked = sorted(names[i] for i in rng.choice(len(names), size=N_PHOTOS, replace=False))

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        for name in picked:
            target = OUT_DIR / Path(name).name          # file name only: nothing is written outside OUT_DIR
            data = archive.read(name)
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
            rows.append({"file": target.name, "zip_member": name, "bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()})

    extra = sorted(p.name for p in OUT_DIR.iterdir() if p.name not in {r["file"] for r in rows})
    if extra:
        print(f"note: {len(extra)} other files are in {OUT_DIR} and are not part of the draw: {extra[:5]}")
    LIST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LIST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "zip_member", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} photos to {OUT_DIR.relative_to(config.ROOT)} "
          f"and the list to {LIST_CSV.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
