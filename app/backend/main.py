"""The backend of the web app: a FastAPI server around Models A, B and C.

The API is described in docs/API.md. The frontend (app/frontend/, built
separately) talks only to the routes under /api.

Start it from the project root:
    .venv\\Scripts\\python -m uvicorn app.backend.main:app --port 8000
or double-click run_app.bat.

Besides the API, the server hands out the built frontend (app/frontend/dist,
made by "npm run build" in app/frontend) at "/".
"""
import io
import math
import time
from contextlib import asynccontextmanager

import starlette.formparsers
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from starlette.datastructures import UploadFile

from app.backend import ROOT
from app.backend import heatmap as heatmap_code
from app.backend import preprocess
from app.backend.about import DEMO_MODEL, about_json
from app.backend.cache import ImageCache
from app.backend.gallery import build_gallery
from app.backend.models import LETTERS, Models
from app.backend.results import FIGURES_DIR, model_thresholds, results_json

# An upload must never be written to disk. The library that reads uploads keeps
# a file in memory up to this size and writes larger ones to a temporary file.
# We refuse uploads over 20 MB before reading them, so with this limit above
# 20 MB a file can never reach the disk.
UPLOAD_SLACK = 2**20                           # room for the other form fields and the separators
starlette.formparsers.MultiPartParser.spool_max_size = preprocess.MAX_UPLOAD_BYTES + 2 * UPLOAD_SLACK


# the built frontend: "npm run build" in app/frontend writes it here (the folder is not in git)
FRONTEND_DIST = ROOT / "app" / "frontend" / "dist"
# Content types of the frontend files, written out here. Python would look them up in the Windows
# registry, and on some computers ".js" is "text/plain" there: the browser then refuses the script.
FRONTEND_TYPES = {".html": "text/html", ".js": "application/javascript", ".css": "text/css",
                  ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


class State:
    """Everything the server loads once, at startup."""
    models = None            # Models (app/backend/models.py)
    thresholds = {}          # letter -> {"t_95": logit, "t_99": logit}
    gallery = {}             # gallery id -> entry (app/backend/gallery.py)
    uploads = None           # ImageCache: the last uploaded images, in memory only
    thumbs = {}              # gallery id -> the bytes of its small JPEG (made when first asked for)
    heatmap_seconds = []     # measured times of the last heatmaps of the demo model
    startup_seconds = None


state = State()


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts: load the models and the small result files."""
    started = time.perf_counter()
    state.models = Models()
    state.models.load()
    state.thresholds = {letter: model_thresholds(letter) for letter in state.models.loaded}
    state.gallery = build_gallery()
    state.uploads = ImageCache(size=16)
    warm_up()
    state.startup_seconds = time.perf_counter() - started
    print(f"Backend ready in {state.startup_seconds:.1f} s on {state.models.device}: models {state.models.loaded}, "
          f"{len(state.gallery)} gallery images")
    yield


app = FastAPI(title="AI-image detector", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)

# The frontend's development server (Vite) runs on port 5173 and calls this
# server on port 8000. A browser only allows that if this server says so (CORS).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def warm_up():
    """Run every model once at startup, so the first request of a user is not the slow one.

    On a GPU it also makes one heatmap of the demo model and notes how long it
    took (/api/about reports the time). On a CPU a heatmap takes minutes, so
    that part is skipped there.
    """
    models = state.models
    picture = Image.new("RGB", (256, 256), (128, 128, 128))
    models.predict(picture, models.loaded)
    if models.device == "cuda" and DEMO_MODEL in models.loaded:
        started = time.perf_counter()
        heatmap_code.heatmap(models, DEMO_MODEL, picture)
        state.heatmap_seconds.append(time.perf_counter() - started)


def error(status, detail):
    raise HTTPException(status_code=status, detail=detail)


def parse_models(text, default="C"):
    """"A,B,C" -> ["A", "B", "C"] (always in this order). 400 for a letter we do not have.

    A model that is not loaded here is a 400 too, not a 503: the frontend (and any proxy)
    reads 502/503/504 as "the backend is down", and the server is up in this case.
    """
    if text is None or text == "":
        text = default
    if isinstance(text, (list, tuple)):                       # a JSON list is accepted too
        text = ",".join(str(t) for t in text)
    wanted = {part.strip().upper() for part in str(text).split(",") if part.strip()}
    unknown = sorted(wanted - set(LETTERS))
    if unknown or not wanted:
        error(400, f"models must be letters out of A, B, C separated by commas (got: {text!r}).")
    missing = sorted(wanted - set(state.models.loaded))
    if missing:
        error(400, f"Model {', '.join(missing)} is not loaded on this server (its checkpoint file is missing).")
    return [letter for letter in LETTERS if letter in wanted]


def find_image(image_id):
    """The image behind an image_id of /api/predict. 404 if unknown or forgotten."""
    if image_id.startswith("g-") and image_id[2:] in state.gallery:
        return preprocess.open_path(state.gallery[image_id[2:]]["path"])
    img = state.uploads.get(image_id)
    if img is None:
        error(404, "image_id not found or expired. Send the image to /api/predict again.")
    return img


@app.get("/api/health")
def health():
    return {"status": "ok", "device": state.models.device, "models_loaded": state.models.loaded,
            "gpu_memory_mb": state.models.gpu_memory_mb()}


@app.post("/api/predict")
async def predict(request: Request):
    started = time.perf_counter()
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("multipart/form-data"):            # form 1: an uploaded file
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            error(411, "The upload must say how large it is (Content-Length).")
        if int(length) > preprocess.MAX_UPLOAD_BYTES + UPLOAD_SLACK:
            error(413, "The file is larger than 20 MB.")
        try:
            form = await request.form(max_files=1, max_fields=5)
        except Exception:
            error(400, "The upload could not be read (expected multipart/form-data with a field 'file').")
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            error(400, "The field 'file' with the image is missing.")
        letters = parse_models(form.get("models"))
        data = await upload.read()
        try:
            img = preprocess.decode_upload(data, upload.filename, upload.content_type)
        except preprocess.BadImage as bad:
            error(bad.status, bad.detail)
        image_id = state.uploads.put(img)                          # kept in memory, never on disk
    else:                                                          # form 2: {"gallery_id": ...}
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("gallery_id"), str):
            error(400, "Send an image file (multipart field 'file') or JSON with a 'gallery_id'.")
        letters = parse_models(body.get("models"))
        entry = state.gallery.get(body["gallery_id"])
        if entry is None:
            error(404, f"Unknown gallery_id: {body['gallery_id']!r}.")
        img = preprocess.open_path(entry["path"])
        image_id = "g-" + entry["id"]

    # the models are slow compared with everything else: run them outside the server's main loop
    logits = await run_in_threadpool(state.models.predict, img, letters)

    results = []
    for letter in letters:
        logit, t = logits[letter], state.thresholds[letter]
        results.append({
            "model": letter,
            "logit": round(logit, 6),
            "prob": 1 / (1 + math.exp(-logit)),
            "t_95": round(t["t_95"], 6),
            "t_99": round(t["t_99"], 6),
            "verdict_at_05": "fake" if logit > 0 else "real",
            "verdict_at_t95": "fake" if logit > t["t_95"] else "real",
        })
    return {"image_id": image_id, "width": img.width, "height": img.height,
            "time_ms": round(1000 * (time.perf_counter() - started), 1), "results": results}


@app.post("/api/heatmap")
async def heatmap(request: Request):
    started = time.perf_counter()
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("image_id"), str):
        error(400, "Send JSON with an 'image_id' (from /api/predict) and, if you like, a 'model'.")
    letters = parse_models(body.get("model"))
    if len(letters) != 1:
        error(400, "model must be one letter: A, B or C.")
    img = find_image(body["image_id"])
    # 225 runs of the model: about 2.3 seconds for B and C on our GPU
    answer = await run_in_threadpool(heatmap_code.heatmap, state.models, letters[0], img)
    if letters[0] == DEMO_MODEL:                                   # remember the last 20 times for /api/about
        state.heatmap_seconds = (state.heatmap_seconds + [time.perf_counter() - started])[-20:]
    return {"image_id": body["image_id"], "model": letters[0], **answer,
            "time_ms": round(1000 * (time.perf_counter() - started), 1)}


# ---- the gallery ---------------------------------------------------------------------------

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".bmp": "image/bmp"}
THUMB_SIDE = 256                 # longer side of a thumbnail in pixels


def gallery_entry(gallery_id):
    entry = state.gallery.get(gallery_id)
    if entry is None:
        error(404, f"Unknown gallery id: {gallery_id!r}.")
    return entry


@app.get("/api/gallery")
def gallery():
    return [{"id": e["id"], "generator": e["generator"], "label": e["label"], "source": e["source"],
             "thumb_url": f"/api/gallery/{e['id']}/thumb", "image_url": f"/api/gallery/{e['id']}/image"}
            for e in state.gallery.values()]


@app.get("/api/gallery/{gallery_id}/image")
def gallery_image(gallery_id: str):
    path = gallery_entry(gallery_id)["path"]
    return FileResponse(path, media_type=IMAGE_TYPES.get(path.suffix.lower(), "application/octet-stream"))


@app.get("/api/gallery/{gallery_id}/thumb")
def gallery_thumb(gallery_id: str):
    entry = gallery_entry(gallery_id)
    if gallery_id not in state.thumbs:                 # made once, kept in memory, never written to disk
        img = preprocess.open_path(entry["path"])
        img.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        state.thumbs[gallery_id] = buffer.getvalue()
    return Response(state.thumbs[gallery_id], media_type="image/jpeg")


# ---- results and about: read from the result files at the time of the request -------------------

@app.get("/api/results")
def results():
    return results_json()


@app.get("/api/results/figures/{name}")
def results_figure(name: str):
    # only a file that is really in results/figures_report/ can be asked for
    files = {file.name: file for file in FIGURES_DIR.glob("*.png")}
    if name not in files:
        error(404, f"Unknown figure: {name!r}.")
    return FileResponse(files[name], media_type="image/png")


@app.get("/api/about")
def about():
    seconds = state.heatmap_seconds
    return about_json(state.models.loaded, sum(seconds) / len(seconds) if seconds else None)


# ---- the frontend ----------------------------------------------------------------------------

NO_FRONTEND_PAGE = """<!doctype html><meta charset="utf-8"><title>AI-image detector: backend</title>
<body style="font-family: sans-serif; max-width: 40em; margin: 3em auto; line-height: 1.5">
<h1>The backend is running</h1>
<p>The frontend has not been built yet, so there is no page to show here.
Build it once with <code>npm install</code> and <code>npm run build</code> in <code>app/frontend</code>,
then load this page again.</p>
<p>The API is up: <a href="/api/health">/api/health</a>, and every route can be tried at
<a href="/api/docs">/api/docs</a>.</p>"""


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    """Everything that is not an /api route: a file of the built frontend.

    "/" is dist/index.html, any other path is the file with that name in dist
    (the scripts and styles in dist/assets). This route is the last one, so the
    /api routes above win.
    """
    if path == "api" or path.startswith("api/"):
        error(404, f"Unknown API route: /{path}.")
    dist = FRONTEND_DIST.resolve()
    if path == "":
        index = dist / "index.html"
        if not index.is_file():
            return HTMLResponse(NO_FRONTEND_PAGE)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})     # so a new build shows at once
    file = (dist / path).resolve()
    if dist not in file.parents or not file.is_file():          # only files inside dist can be asked for
        error(404, f"Not found: /{path}.")
    return FileResponse(file, media_type=FRONTEND_TYPES.get(file.suffix.lower()))
