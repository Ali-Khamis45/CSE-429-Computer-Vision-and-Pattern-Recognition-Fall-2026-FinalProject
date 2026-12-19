"""Tests of /api/heatmap: the occlusion map, the crop box and the overlay picture."""
import base64
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.data import resize_shorter_side
from app.backend import heatmap, preprocess
from app.backend.results import run_dir


@pytest.mark.parametrize("letter", ["A", "B", "C"])
def test_same_map_as_the_experiment(models, letter):
    """The app's occlusion map equals the map that the heatmap experiment saved for the same image.

    runs/<run>/heatmaps/occlusion.npy has one map per row of results/heatmap_sample.csv.
    """
    sample = pd.read_csv(config.RESULTS_DIR / "heatmap_sample.csv")
    saved = np.load(run_dir(letter) / "heatmaps" / "occlusion.npy")
    if not (config.ROOT / sample.path[0]).exists():
        pytest.skip("the dataset folder is not on this computer")
    for row in (0, 430):                                   # one fake Midjourney image, one real one further down
        img = preprocess.open_path(config.ROOT / sample.path[row])
        ours = heatmap.occlusion_grid(models, letter, models.model_input(letter, img))
        assert ours.shape == (16, 16)
        assert np.abs(ours - saved[row]).max() <= 0.05, f"Model {letter}, sample row {row}"


def test_heatmap_route(client, models):
    picture = Image.fromarray(np.random.default_rng(5).integers(0, 256, (200, 300, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    image_id = client.post("/api/predict", files={"file": ("p.png", buffer.getvalue())}).json()["image_id"]

    answer = client.post("/api/heatmap", json={"image_id": image_id, "model": "A"})
    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"image_id", "model", "grid", "crop_box", "overlay_png_base64", "time_ms"}
    assert (body["image_id"], body["model"]) == (image_id, "A")
    assert len(body["grid"]) == 16 and all(len(row) == 16 for row in body["grid"])
    assert body["crop_box"] == preprocess.crop_box("A", 300, 200)
    overlay = Image.open(io.BytesIO(base64.b64decode(body["overlay_png_base64"])))
    assert overlay.format == "PNG" and overlay.size == (448, 448)

    # the default model is C, and its box is the largest centered square
    default = client.post("/api/heatmap", json={"image_id": image_id}).json()
    assert default["model"] == "C"
    assert default["crop_box"] == [50, 0, 250, 200]

    # a gallery image needs no upload: its image_id never expires
    from app.backend.main import state
    gallery_id = "g-" + next(iter(state.gallery))
    assert client.post("/api/heatmap", json={"image_id": gallery_id, "model": "A"}).status_code == 200


def test_heatmap_errors(client, models):
    assert client.post("/api/heatmap", json={"image_id": "u-0000000000000000"}).status_code == 404
    assert client.post("/api/heatmap", json={"image_id": "g-no_such_image"}).status_code == 404
    assert client.post("/api/heatmap", json={"model": "C"}).status_code == 400
    assert client.post("/api/heatmap", json={"image_id": "u-0000000000000000", "model": "A,B"}).status_code == 400
    assert client.post("/api/heatmap", json={"image_id": "u-0000000000000000", "model": "D"}).status_code == 400


@pytest.mark.parametrize("width, height", [(1500, 1000), (1000, 1500), (640, 640), (4000, 3000), (130, 257)])
@pytest.mark.parametrize("letter", ["A", "C"])
def test_crop_box_is_the_square_the_model_sees(width, height, letter):
    """Check the box against the real resize-and-crop on a picture whose pixel values say where they are.

    The picture gets brighter from left to right (or from top to bottom). After
    the model's own resize and crop, the brightness of the first and the last
    column (row) tells which part of the picture is left.
    """
    box = preprocess.crop_box(letter, width, height)
    assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height

    for axis in (0, 1):                                    # 0: left-right, 1: top-bottom
        length = (width, height)[axis]
        ramp = np.linspace(0, 255, length, dtype=np.float32)
        pixels = np.tile(ramp, (height, 1)) if axis == 0 else np.tile(ramp[:, None], (1, width))
        picture = Image.fromarray(pixels.astype(np.uint8)).convert("RGB")
        if letter == "A":
            resized = resize_shorter_side(picture, preprocess.RESNET_RESIZE)
            left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
            seen = np.asarray(resized.crop((left, top, left + 224, top + 224)), dtype=np.float32)[..., 0]
        else:
            from torchvision.transforms import CenterCrop, InterpolationMode, Resize
            seen = np.asarray(CenterCrop(224)(Resize(224, interpolation=InterpolationMode.BICUBIC)(picture)),
                              dtype=np.float32)[..., 0]
        line = seen.mean(axis=0) if axis == 0 else seen.mean(axis=1)
        # brightness -> position in the original picture; the first and last of the 224 values sit half a cell inside the box
        first, last = line[0] / 255 * (length - 1), line[-1] / 255 * (length - 1)
        cell = (box[2 + axis] - box[axis]) / 224
        assert abs(first - (box[axis] + cell / 2)) <= 1.5 * cell + 2
        assert abs(last - (box[2 + axis] - cell / 2)) <= 1.5 * cell + 2
