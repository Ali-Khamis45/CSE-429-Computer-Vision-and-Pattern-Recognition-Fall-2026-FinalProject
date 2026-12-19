"""Shared by all tests: one running app (the models are loaded once for the whole test run).

Run from the project root:
    .venv\\Scripts\\python -m pytest app\\backend\\tests
"""
import pytest
from fastapi.testclient import TestClient

from app.backend.main import app, state


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:        # "with" starts the app, which loads the models
        yield test_client


@pytest.fixture(scope="session")
def models(client):
    """The loaded models. Tests that need all three are skipped on a computer without the checkpoints."""
    if state.models.loaded != ["A", "B", "C"]:
        pytest.skip("the checkpoints of Models A, B and C are not on this computer")
    return state.models
