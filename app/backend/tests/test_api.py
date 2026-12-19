"""Tests of the API routes (docs/API.md).

Run from the project root:
    .venv\\Scripts\\python -m pytest app\\backend\\tests
"""
import io
import tempfile

import numpy as np
import pytest
from PIL import Image

from app.backend import preprocess
from app.backend.main import state

RESULT_KEYS = {"model", "logit", "prob", "t_95", "t_99", "verdict_at_05", "verdict_at_t95"}


def png_bytes(width=300, height=200, seed=0):
    """A small made-up picture as the bytes of a PNG file."""
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


# ---- health ------------------------------------------------------------------------------

def test_health(client):
    answer = client.get("/api/health")
    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"status", "device", "models_loaded", "gpu_memory_mb"}
    assert body["status"] == "ok"
    assert body["device"] in ("cuda", "cpu")
    assert set(body["models_loaded"]) <= {"A", "B", "C"}
    # on a CPU there is no GPU memory to report
    assert (body["gpu_memory_mb"] is None) == (body["device"] == "cpu")


def test_cors_allows_the_vite_dev_server(client):
    answer = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert answer.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/api/health", headers={"Origin": "http://example.com"})
    assert "access-control-allow-origin" not in other.headers


# ---- predict -----------------------------------------------------------------------------

def test_predict_upload(client, models):
    answer = client.post("/api/predict", files={"file": ("picture.png", png_bytes(), "image/png")},
                         data={"models": "c, a,B"})
    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"image_id", "width", "height", "time_ms", "results"}
    assert body["image_id"].startswith("u-")
    assert (body["width"], body["height"]) == (300, 200)
    assert [r["model"] for r in body["results"]] == ["A", "B", "C"]          # always in this order
    for r in body["results"]:
        assert set(r) == RESULT_KEYS
        assert 0 <= r["prob"] <= 1
        assert r["verdict_at_05"] == ("fake" if r["logit"] > 0 else "real")
        assert r["verdict_at_t95"] == ("fake" if r["logit"] > r["t_95"] else "real")
        assert r["t_95"] == round(state.thresholds[r["model"]]["t_95"], 6)


def test_predict_default_model_is_c(client, models):
    body = client.post("/api/predict", files={"file": ("picture.png", png_bytes(), "image/png")}).json()
    assert [r["model"] for r in body["results"]] == ["C"]


def test_predict_gallery_image_equals_its_upload(client, models):
    """A gallery image gives the same logits when the same file is uploaded."""
    entry = next(iter(state.gallery.values()))
    by_id = client.post("/api/predict", json={"gallery_id": entry["id"], "models": "A,B,C"}).json()
    assert by_id["image_id"] == "g-" + entry["id"]
    uploaded = client.post("/api/predict", files={"file": (entry["path"].name, entry["path"].read_bytes())},
                           data={"models": "A,B,C"}).json()
    assert (by_id["width"], by_id["height"]) == (uploaded["width"], uploaded["height"])
    for a, b in zip(by_id["results"], uploaded["results"]):
        assert a["logit"] == b["logit"]


def test_a_rotated_phone_photo_is_turned_upright(client, models):
    """A photo stored on its side with an EXIF note is treated like the upright photo."""
    upright = Image.open(io.BytesIO(png_bytes(300, 200, seed=1)))
    on_its_side = upright.transpose(Image.ROTATE_90)                 # stored turned to the left: 200 x 300 pixels
    exif = Image.Exif()
    exif[0x0112] = 6                                                 # the note: "turn me 90 degrees to the right"
    stored_upright, stored_rotated = io.BytesIO(), io.BytesIO()
    upright.save(stored_upright, format="BMP")
    on_its_side.save(stored_rotated, format="PNG", exif=exif)
    a = client.post("/api/predict", files={"file": ("a.bmp", stored_upright.getvalue())}).json()
    b = client.post("/api/predict", files={"file": ("b.png", stored_rotated.getvalue())}).json()
    assert (b["width"], b["height"]) == (300, 200)
    assert a["results"][0]["logit"] == b["results"][0]["logit"]


def test_upload_is_never_written_to_disk(client, models, monkeypatch):
    """A file of several MB stays in memory: the upload reader must not move it to a temporary file."""
    def forbidden(self):
        raise AssertionError("an upload was written to a temporary file")
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbidden)
    big = png_bytes(1800, 1200, seed=2)                              # random pixels do not compress: about 6 MB
    assert len(big) > 5 * 2**20
    answer = client.post("/api/predict", files={"file": ("big.png", big, "image/png")})
    assert answer.status_code == 200


def test_the_cache_forgets_old_uploads(client, models):
    first = client.post("/api/predict", files={"file": ("p.png", png_bytes(seed=3))}).json()["image_id"]
    for seed in range(state.uploads.size):
        client.post("/api/predict", files={"file": ("p.png", png_bytes(60, 60, seed=10 + seed))})
    assert state.uploads.get(first) is None
    assert len(state.uploads.images) == state.uploads.size


@pytest.mark.parametrize("name, kind, data", [
    ("photo.heic", "image/heic", b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"),
    ("photo.HEIF", "application/octet-stream", b"anything"),
    ("renamed.jpg", "image/jpeg", b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00heic"),
])
def test_heic_is_refused_with_the_agreed_sentence(client, name, kind, data):
    answer = client.post("/api/predict", files={"file": (name, data, kind)})
    assert answer.status_code == 415
    assert answer.json() == {"detail": "HEIC not supported, export as JPEG"}


def test_predict_errors(client, models):
    picture = {"file": ("picture.png", png_bytes(), "image/png")}
    assert client.post("/api/predict", files={"file": ("notes.txt", b"not an image")}).status_code == 415
    gif = io.BytesIO()
    Image.new("RGB", (50, 50)).save(gif, format="GIF")
    assert client.post("/api/predict", files={"file": ("a.gif", gif.getvalue())}).status_code == 415
    assert client.post("/api/predict", files=picture, data={"models": "D"}).status_code == 400
    assert client.post("/api/predict", files=picture, data={"models": ","}).status_code == 400
    assert client.post("/api/predict", data={"models": "C"}).status_code == 400            # no file
    assert client.post("/api/predict", json={"gallery_id": "no_such_image"}).status_code == 404
    assert client.post("/api/predict", json={"something": "else"}).status_code == 400
    too_big = b"\x00" * (preprocess.MAX_UPLOAD_BYTES + 3 * 2**20)
    assert client.post("/api/predict", files={"file": ("big.png", too_big)}).status_code == 413
    for answer in (client.post("/api/predict", files=picture, data={"models": "D"}),
                   client.post("/api/predict", json={"gallery_id": "no_such_image"})):
        assert isinstance(answer.json()["detail"], str)


# ---- the routes that are not built yet -------------------------------------------------------

@pytest.mark.parametrize("method, path", [
    ("post", "/api/heatmap"), ("get", "/api/gallery"),
    ("get", "/api/gallery/midjourney_fake_1/image"), ("get", "/api/gallery/midjourney_fake_1/thumb"),
    ("get", "/api/results"), ("get", "/api/results/figures/x.png"), ("get", "/api/about"),
])
def test_routes_exist_but_are_not_built_yet(client, method, path):
    answer = getattr(client, method)(path)
    assert answer.status_code == 501
    assert "Not built yet" in answer.json()["detail"]
