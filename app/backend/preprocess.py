"""From an uploaded file to the tensors the models take.

The steps are the ones of our experiments (the `jpeg` protocol), so the app
gives the same logits as the saved runs:

    image -> turned upright -> RGB -> re-encoded to JPEG quality 95 (in memory)
      Models B and C: the CLIP preprocess (shorter side to 224, central 224 x 224 square)
      Model A:        shorter side to 256, central 224 x 224 square

The only step the experiments did not have is "turned upright": a phone photo
is often stored rotated, with a note (EXIF orientation) that says how to turn
it. The files of the test set have no such note, so nothing changes for them.
"""
import io

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src import config
from src.data import apply_variant, resize_shorter_side

MAX_UPLOAD_BYTES = 20 * 2**20             # 20 MB
MAX_PIXELS = 60_000_000                   # refuse images with more pixels than this (memory)
# what PIL calls the formats we accept. "MPO" is a JPEG with a second picture inside (many phones)
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}
HEIC_MESSAGE = "HEIC not supported, export as JPEG"
HEIC_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")

SIZE = 224                                # side of the square every model takes
RESNET_RESIZE = 256                       # Model A: shorter side before the crop (scripts/resnet50.py)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class BadImage(Exception):
    """An upload we refuse. `status` is the HTTP status, `detail` the sentence for the user."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


def is_heic(data, filename="", content_type=""):
    """True for a HEIC/HEIF file (iPhone photos), by its name, its type or its first bytes."""
    name = (filename or "").lower()
    kind = (content_type or "").lower()
    by_bytes = data[4:8] == b"ftyp" and data[8:12] in HEIC_BRANDS
    return name.endswith((".heic", ".heif")) or kind in ("image/heic", "image/heif") or by_bytes


def decode_upload(data, filename="", content_type=""):
    """The bytes of an uploaded file -> an upright RGB image. Raises BadImage if we refuse it."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise BadImage(413, "The file is larger than 20 MB.")
    if is_heic(data, filename, content_type):
        raise BadImage(415, HEIC_MESSAGE)
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise BadImage(415, "Not an image we can read. Allowed: JPEG, PNG, WebP, BMP.")
        if img.width * img.height > MAX_PIXELS:
            raise BadImage(413, "The image has too many pixels (more than 60 million).")
        return upright_rgb(img)
    except BadImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise BadImage(415, "Not an image we can read. Allowed: JPEG, PNG, WebP, BMP.")


def open_path(path):
    """An image file of the project (gallery, test set) -> an upright RGB image."""
    return upright_rgb(Image.open(path))


def upright_rgb(img):
    """Turn the image as its EXIF note says (if it has one), then convert to RGB."""
    return ImageOps.exif_transpose(img).convert("RGB")


def after_protocol(img):
    """The `jpeg` protocol step: re-encode to JPEG quality 95 in memory (src/data.py)."""
    return apply_variant(img, config.MAIN_VARIANT)


def vit_input(img, clip_preprocess):
    """Input of Models B and C, 3 x 224 x 224, as in src/data.py LabelledImages."""
    return clip_preprocess(after_protocol(img))


def cnn_input(img):
    """Input of Model A, 3 x 224 x 224, as in src/data.py CropDataset(train=False) and scripts/resnet50.py."""
    img = resize_shorter_side(after_protocol(img), RESNET_RESIZE)
    width, height = img.size
    left, top = (width - SIZE) // 2, (height - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1)      # height x width x 3 -> 3 x height x width
    return (pixels.float() / 255 - IMAGENET_MEAN) / IMAGENET_STD


def crop_box(letter, width, height):
    """[x0, y0, x1, y1]: the square of the image that a model sees, in pixels of the image itself.

    Both kinds of model resize the image so that its shorter side has a fixed
    length and then cut out the central 224 x 224 square:
        Models B and C  shorter side to 224 (the CLIP preprocess of open_clip / torchvision)
        Model A         shorter side to 256 (src/data.py resize_shorter_side)
    The arithmetic below is the one of those two functions, so the box is exact
    up to the rounding to whole pixels.
    """
    if letter == "A":
        scale = RESNET_RESIZE / min(width, height)
        new_width = max(RESNET_RESIZE, round(width * scale))
        new_height = max(RESNET_RESIZE, round(height * scale))
        left, top = (new_width - SIZE) // 2, (new_height - SIZE) // 2
    else:
        if width <= height:
            new_width, new_height = SIZE, int(SIZE * height / width)
        else:
            new_width, new_height = int(SIZE * width / height), SIZE
        left, top = int(round((new_width - SIZE) / 2.0)), int(round((new_height - SIZE) / 2.0))
    to_x, to_y = width / new_width, height / new_height          # resized pixels -> original pixels
    return [round(left * to_x), round(top * to_y), round((left + SIZE) * to_x), round((top + SIZE) * to_y)]
