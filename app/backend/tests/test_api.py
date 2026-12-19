"""Tests of the API routes.

Run from the project root:
    .venv\\Scripts\\python -m pytest app\\backend\\tests
"""
import pytest
from fastapi.testclient import TestClient

from app.backend.main import app

client = TestClient(app)


def test_health():
    answer = client.get("/api/health")
    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {"status", "device", "models_loaded", "gpu_memory_mb"}
    assert body["status"] == "ok"
    assert body["device"] in ("cuda", "cpu")
    assert isinstance(body["models_loaded"], list)
    # on a CPU there is no GPU memory to report
    assert (body["gpu_memory_mb"] is None) == (body["device"] == "cpu")


def test_cors_allows_the_vite_dev_server():
    answer = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert answer.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/api/health", headers={"Origin": "http://example.com"})
    assert "access-control-allow-origin" not in other.headers


@pytest.mark.parametrize("method, path", [
    ("post", "/api/predict"), ("post", "/api/heatmap"), ("get", "/api/gallery"),
    ("get", "/api/gallery/midjourney_fake_1/image"), ("get", "/api/gallery/midjourney_fake_1/thumb"),
    ("get", "/api/results"), ("get", "/api/results/figures/x.png"), ("get", "/api/about"),
])
def test_routes_exist_but_are_not_built_yet(method, path):
    """The skeleton has every route of the contract; the unfinished ones say so with 501."""
    answer = getattr(client, method)(path)
    assert answer.status_code == 501
    assert "Not built yet" in answer.json()["detail"]
