"""The backend of the web app (FastAPI). See app/backend/main.py and docs/API.md.

This file runs before any other file of the backend. It makes the project's own
code importable: `src` (the code of the experiments) and the training scripts in
`scripts` that define the models.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # the FinalProject folder
for folder in (ROOT, ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

# The CLIP weights are already on this computer (downloaded in step 2 of the
# README). Do not ask the internet for them again when the server starts.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# The CLIP weights are public: do not use (or try to renew) a saved Hugging Face login.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
