"""The occlusion heatmap of the web app.

Which part of an image pushes a model towards "fake"? The app shows the one
method that passed our deletion test (results/tables/T6, finding F9): occlusion,
in exactly the tested setting:

    a gray patch of 28 x 28 pixels is put on the 224 x 224 model input at
    15 x 15 = 225 positions (one 14-pixel cell apart). For each position the
    drop of the fake logit is noted. The value of a cell of the 16 x 16 grid is
    the mean drop over the patches that covered it.

The computation is the one of src/heatmaps.py `occlusion`, written again here
only because that function needs a GPU and the app must also run on a CPU.
app/backend/tests/test_heatmap.py checks it against the maps saved by the experiment.
"""
import base64
import io

import numpy as np
import torch
from matplotlib.colors import to_rgb
from PIL import Image

from src.heatmaps import CELL, GRID, OCCLUSION_WINDOW
from src.plots import ORANGE

from app.backend import preprocess

OVERLAY_SIZE = 448                  # side of the overlay picture in pixels


def occlusion_grid(models, letter, model_input):
    """The 16 x 16 occlusion map (numpy array) of one model input (3 x 224 x 224)."""
    positions = GRID - OCCLUSION_WINDOW + 1                       # 15 per side
    # covered[p] is True where patch number p lies
    covered = torch.zeros(positions * positions, 1, GRID * CELL, GRID * CELL, dtype=torch.bool)
    for p in range(positions * positions):
        i, j = divmod(p, positions)
        covered[p, :, i * CELL:(i + OCCLUSION_WINDOW) * CELL, j * CELL:(j + OCCLUSION_WINDOW) * CELL] = True

    image = model_input[None]
    original = models.logits(letter, image)[0]
    # 225 copies, each with one gray patch. The input is normalised, so 0 is the mean colour, a gray.
    occluded = np.array(models.logits(letter, image * ~covered))
    drops = (original - occluded).reshape(positions, positions)

    total, count = np.zeros((GRID, GRID)), np.zeros((GRID, GRID))
    for di in range(OCCLUSION_WINDOW):                            # hand each drop to the cells its patch covered
        for dj in range(OCCLUSION_WINDOW):
            total[di:di + positions, dj:dj + positions] += drops
            count[di:di + positions, dj:dj + positions] += 1
    return (total / count).astype(np.float32)


def overlay_png(img, box, grid):
    """The square `box` of the image with the map drawn on top, as the bytes of a PNG file.

    Drawn like the heatmap figures of the report (src/plots.py heatmap_examples):
    a pale gray copy of the picture, and on it one colour that is stronger where
    the map is higher. The map is scaled between its lowest and highest value;
    values below zero are not drawn. A map without a positive value shows only
    the gray picture.
    """
    picture = img.crop(box).resize((OVERLAY_SIZE, OVERLAY_SIZE), Image.LANCZOS)
    gray = np.asarray(picture, dtype=np.float32).mean(axis=2) / 255
    base = (0.55 * gray + 0.45)[..., None].repeat(3, axis=2)      # 55% gray picture on white

    values = np.clip(grid, 0, None)
    low, high = values.min(), values.max()
    strength = (values - low) / (high - low) if high > low else np.zeros_like(values)
    # from 16 x 16 cells to a smooth layer of the picture's size
    strength = np.asarray(Image.fromarray(strength.astype(np.float32), mode="F")
                          .resize((OVERLAY_SIZE, OVERLAY_SIZE), Image.BILINEAR))
    alpha = (0.9 * np.clip(strength, 0, 1))[..., None]            # see-through where the map is low
    mixed = base * (1 - alpha) + np.array(to_rgb(ORANGE)) * alpha

    buffer = io.BytesIO()
    Image.fromarray((255 * mixed).round().astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def heatmap(models, letter, img):
    """Everything /api/heatmap returns for one image and one model, except the ids and the time."""
    grid = occlusion_grid(models, letter, models.model_input(letter, img))
    box = preprocess.crop_box(letter, img.width, img.height)
    return {
        "grid": [[round(float(value), 4) for value in row] for row in grid],
        "crop_box": box,
        "overlay_png_base64": base64.b64encode(overlay_png(img, box, grid)).decode("ascii"),
    }
