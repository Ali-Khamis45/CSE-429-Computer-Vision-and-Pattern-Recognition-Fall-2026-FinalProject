"""The example images a user can pick instead of uploading one.

- 2 real + 2 fake test images of each of the 8 generators, always the same ones:
  drawn from results/index.csv with the project's seed (42).
- the images of our extra test set that are in git: extra_test/FakeChatgpt and
  extra_test/FakeGemini (50 each). The generator name is the part after "Fake".

An entry whose file is not on this computer (no dataset folder) is left out.
"""
import re

import pandas as pd

from src import config

PER_CLASS = 2                                   # real images and fake images per generator
EXTRA_TOOLS = ["Chatgpt", "Gemini"]             # extra_test/Fake<tool>
LABEL_NAMES = {0: "real", 1: "fake"}


def build_gallery():
    """The gallery as a dict: id -> {id, generator, label, source, path}. Keeps the order of the contract."""
    items = []

    index = pd.read_csv(config.INDEX_CSV)
    val = index[index.split == "val"]
    for generator in config.GENERATORS:
        for label in (0, 1):                    # real first, then fake
            rows = val[(val.generator == generator) & (val.label == label)]
            chosen = rows.sample(n=PER_CLASS, random_state=config.SEED)
            for number, path in enumerate(chosen.path, start=1):
                items.append({"id": f"{generator}_{LABEL_NAMES[label]}_{number}", "generator": generator,
                              "label": LABEL_NAMES[label], "source": "genimage", "path": config.ROOT / path})

    extra = config.ROOT / "extra_test"
    folders = {f.name.lower(): f for f in extra.iterdir() if f.is_dir()} if extra.exists() else {}
    for tool in EXTRA_TOOLS:
        folder = folders.get("fake" + tool.lower())        # the folder name may be written fakeGemini or FakeGemini
        if folder is None:
            continue
        files = [f for f in folder.iterdir() if f.suffix.lower() in config.IMAGE_EXTENSIONS]
        for file in sorted(files, key=leading_number):
            items.append({"id": f"{tool.lower()}_{leading_number(file):02d}", "generator": tool,
                          "label": "fake", "source": "extra_test", "path": file})

    return {item["id"]: item for item in items if item["path"].exists()}


def leading_number(file):
    """The number a file name starts with ("03.jpeg" -> 3, "01Cozy Cat.png" -> 1); it is the prompt number."""
    match = re.match(r"\d+", file.name)
    return int(match.group()) if match else 0
