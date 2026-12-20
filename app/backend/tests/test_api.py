"""Tests of the API routes (docs/API.md).

Run from the project root:
    .venv\\Scripts\\python -m pytest app\\backend\\tests
"""
import io
import tempfile
from pathlib import Path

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


# ---- gallery ------------------------------------------------------------------------------


def test_model_that_is_not_loaded(client, models, monkeypatch):
    """A computer without the checkpoint of Model A: asking for A is a 400 that names the model.
    Not a 503, because the frontend shows 502/503/504 as "the backend is down"."""
    monkeypatch.setattr(state.models, "loaded", ["B", "C"])
    assert client.get("/api/health").json()["models_loaded"] == ["B", "C"]
    answer = client.post("/api/predict", json={"gallery_id": "midjourney_fake_1", "models": "A,C"})
    assert answer.status_code == 400
    assert "Model A is not loaded" in answer.json()["detail"]
    assert client.post("/api/predict", json={"gallery_id": "midjourney_fake_1", "models": "C"}).status_code == 200

def test_gallery(client):
    entries = client.get("/api/gallery").json()
    assert all(set(e) == {"id", "generator", "label", "source", "thumb_url", "image_url"} for e in entries)
    assert len({e["id"] for e in entries}) == len(entries)
    assert all(e["label"] in ("real", "fake") and e["source"] in ("genimage", "extra_test") for e in entries)
    extra = [e for e in entries if e["source"] == "extra_test"]
    assert {e["generator"] for e in extra} <= {"Chatgpt", "Gemini"} and all(e["label"] == "fake" for e in extra)
    test_set = [e for e in entries if e["source"] == "genimage"]
    if test_set:                                               # needs the dataset folder
        assert len(test_set) == 32
        assert [e["id"] for e in test_set[:4]] == ["midjourney_real_1", "midjourney_real_2",
                                                   "midjourney_fake_1", "midjourney_fake_2"]
        for generator in {e["generator"] for e in test_set}:
            labels = [e["label"] for e in test_set if e["generator"] == generator]
            assert labels == ["real", "real", "fake", "fake"]
    if extra:                                                  # the extra images are in git
        assert [e["id"] for e in extra if e["generator"] == "Chatgpt"][:2] == ["chatgpt_01", "chatgpt_02"]


def test_gallery_images_and_thumbs(client):
    entries = client.get("/api/gallery").json()
    if not entries:
        pytest.skip("no gallery image is on this computer")
    for entry in (entries[0], entries[-1]):
        image = client.get(entry["image_url"])
        assert image.status_code == 200 and image.headers["content-type"].startswith("image/")
        full = Image.open(io.BytesIO(image.content))
        thumb = client.get(entry["thumb_url"])
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        small = Image.open(io.BytesIO(thumb.content))
        assert max(small.size) == min(256, max(full.size))
    assert client.get("/api/gallery/no_such_image/image").status_code == 404
    assert client.get("/api/gallery/no_such_image/thumb").status_code == 404


# ---- results --------------------------------------------------------------------------------

def test_results(client):
    body = client.get("/api/results").json()
    assert set(body) == {"tables", "figures"}
    assert set(body["tables"]) == {"T1", "T2", "T5", "T6"}
    for name, table in body["tables"].items():
        assert set(table) == {"caption", "columns", "rows"}
        assert table["caption"].startswith(f"Table {name}.")
        assert all(len(row) == len(table["columns"]) for row in table["rows"])
    t2 = body["tables"]["T2"]
    assert t2["columns"][0] == "Model" and t2["columns"][1:9] == ["midjourney", "sdv14", "sdv15", "adm", "glide",
                                                                 "wukong", "vqdm", "biggan"]
    model_c = next(row for row in t2["rows"] if row[0].startswith("C:"))
    assert all(isinstance(value, (int, float)) for value in model_c[1:])
    assert any(value is None for row in t2["rows"] for value in row)          # the published rows have empty cells
    assert body["tables"]["T5"]["columns"][0] == "Part" and body["tables"]["T6"]["columns"][0] == "Part"

    assert all(set(f) == {"name", "url", "caption"} for f in body["figures"])
    figure = body["figures"][0]
    picture = client.get(figure["url"])
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    assert client.get("/api/results/figures/no_such_figure.png").status_code == 404
    assert client.get("/api/results/figures/..%2F..%2FREADME.md").status_code == 404


# ---- about ----------------------------------------------------------------------------------

def test_about(client):
    """The shape the frontend asks for in app/frontend/README.md, and a few numbers against the tables."""
    body = client.get("/api/about").json()
    assert set(body) == {"task", "data", "jpeg_protocol", "models", "threshold", "heatmap", "limits"}
    assert body["task"]["train_generator"] == "sdv14"
    assert (body["task"]["n_test_generators"], body["task"]["n_unseen_generators"]) == (8, 7)
    data = body["data"]
    assert (data["train_real"], data["train_fake"], data["holdout_real"], data["holdout_fake"]) == (18000, 18000, 2000, 2000)
    assert (data["test_real_per_generator"], data["test_fake_per_generator"]) == (1000, 1000)
    assert [g["id"] for g in data["generators"]] == ["midjourney", "sdv14", "sdv15", "adm", "glide", "wukong", "vqdm", "biggan"]
    assert body["jpeg_protocol"]["quality"] == 95
    assert body["jpeg_protocol"]["largest_drop"]["generator"] == "biggan"

    assert [m["id"] for m in body["models"]] == ["A", "B", "C", "D"]
    assert all(set(m) == {"id", "name", "short_name", "input", "in_demo", "unseen_acc_05", "unseen_acc_t95", "mean_ap"}
               for m in body["models"])
    assert [m["short_name"] for m in body["models"]] == ["A · ResNet-50", "B · Frozen CLIP", "C · CLIP + LoRA", "D · CausalCLIP"]
    t2_models = [row[0] for row in client.get("/api/results").json()["tables"]["T2"]["rows"]]
    assert all(m["name"] in t2_models for m in body["models"])            # the name is the label of the tables
    assert [m["in_demo"] for m in body["models"]] == [letter in state.models.loaded for letter in "ABCD"]

    # the same numbers as table T5, read here in another way
    t5 = client.get("/api/results").json()["tables"]["T5"]
    column = t5["columns"].index("mean unseen (7)")
    at_t95 = next(row for row in t5["rows"] if row[0] == "Accuracy at t_95" and row[1].startswith("C:"))
    assert body["threshold"]["unseen_acc_at_t95"] == at_t95[column]
    assert body["models"][2]["unseen_acc_t95"] == at_t95[column]
    assert body["threshold"]["model"] == "C" and body["threshold"]["percentile"] == 95
    fpr = next(row for row in t5["rows"] if row[0].startswith("FPR that t_95 gives") and row[1].startswith("C:"))
    assert body["threshold"]["fpr_on_real_test_mean_unseen7"] == fpr[column]
    assert "fpr_on_real_test_mean" not in body["threshold"]
    assert body["threshold"]["t_95_logit"] == round(state.thresholds["C"]["t_95"], 2) if "C" in state.thresholds else True

    heat = body["heatmap"]
    assert (heat["method"], heat["grid"], heat["patch_px"], heat["positions"]) == ("occlusion", 16, 28, 225)
    assert set(heat["flips_at_30pct"]) == {"A", "B", "C"}
    assert isinstance(heat["gradcam_passes"], bool) and isinstance(heat["rollout_passes"], bool)
    assert all(set(g) == {"id", "acc_t95"} for g in body["limits"]["hard_generators"])

    # the size test (table T9, finding F10) and the edited photos (table T8 and the tag sheet, finding F13)
    size = body["limits"]["size_test"]
    assert size["model"] == "C"
    assert size["real_to_train_size"] == {"px": 512, "fpr_own": 4.3, "fpr_resized": 44.2}
    assert size["real_to_smallest"] == {"px": 128, "fpr_own": 4.7, "fpr_resized": 20.8}
    assert size["fakes"] == {"px": 375, "tpr_own": 67.0, "tpr_resized": 31.4}
    edited = body["limits"]["edited_photos"]
    assert (edited["photos"], edited["false_alarms"], edited["tagged_false_alarms"]) == (200, 23, 23)
    assert (edited["edited_false_alarms"], edited["tagged_other"], edited["edited_other"]) == (15, 37, 1)


# ---- the built frontend at "/" ---------------------------------------------------------------

@pytest.fixture
def folder():
    """An empty temporary folder, removed after the test."""
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


def test_frontend_is_served(client, folder, monkeypatch):
    from app.backend import main
    dist = folder / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>the app</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (folder / "secret.txt").write_text("not part of the frontend", encoding="utf-8")
    monkeypatch.setattr(main, "FRONTEND_DIST", dist)

    page = client.get("/")
    assert page.status_code == 200 and "the app" in page.text
    script = client.get("/assets/app.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/..%2Fsecret.txt").status_code == 404           # nothing outside dist
    assert client.get("/api/no_such_route").status_code == 404
    assert client.get("/api/health").status_code == 200               # the API still wins


def test_without_a_built_frontend_the_root_page_says_so(client, folder, monkeypatch):
    from app.backend import main
    monkeypatch.setattr(main, "FRONTEND_DIST", folder / "no_dist_here")
    page = client.get("/")
    assert page.status_code == 200 and "has not been built yet" in page.text
