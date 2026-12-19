"""The backend of the web app: a FastAPI server around Models A, B and C.

The API is described in docs/API.md. The frontend (app/frontend/, built
separately) talks only to the routes under /api.

Start it from the project root:
    .venv\\Scripts\\python -m uvicorn app.backend.main:app --port 8000
or double-click run_app.bat.

State of the work: this is the skeleton. /api/health works; the other routes
answer 501 ("not built yet") until their part is added.
"""
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI-image detector", docs_url="/api/docs", openapi_url="/api/openapi.json")

# The frontend's development server (Vite) runs on port 5173 and calls this
# server on port 8000. A browser only allows that if this server says so (CORS).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# GPU if there is one, otherwise the CPU (slower; /api/health reports which)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# the letters of the models that are loaded; filled when the models are added
MODELS_LOADED = []


def gpu_memory_mb():
    """GPU memory that this server holds, in MB (None on a CPU)."""
    if DEVICE != "cuda":
        return None
    return round(torch.cuda.memory_reserved() / 2**20)


def not_built_yet(part):
    """The answer of a route whose part is not written yet."""
    raise HTTPException(status_code=501, detail=f"Not built yet ({part}). The response is described in docs/API.md.")


@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "models_loaded": MODELS_LOADED, "gpu_memory_mb": gpu_memory_mb()}


@app.post("/api/predict")
def predict():
    not_built_yet("models and predict")


@app.post("/api/heatmap")
def heatmap():
    not_built_yet("heatmap")


@app.get("/api/gallery")
def gallery():
    not_built_yet("gallery")


@app.get("/api/gallery/{gallery_id}/image")
def gallery_image(gallery_id: str):
    not_built_yet("gallery")


@app.get("/api/gallery/{gallery_id}/thumb")
def gallery_thumb(gallery_id: str):
    not_built_yet("gallery")


@app.get("/api/results")
def results():
    not_built_yet("results")


@app.get("/api/results/figures/{name}")
def results_figure(name: str):
    not_built_yet("results")


@app.get("/api/about")
def about():
    not_built_yet("about")
