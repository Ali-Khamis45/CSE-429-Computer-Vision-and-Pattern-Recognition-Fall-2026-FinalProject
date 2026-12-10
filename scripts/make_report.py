"""Rebuild results/RESULTS.md from the run folders. Trains nothing, evaluates nothing.

Run:  .venv\\Scripts\\python scripts\\make_report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

from src import config
from src.report import write_results_md

if __name__ == "__main__":
    path = write_results_md()
    print(f"wrote {path.relative_to(config.ROOT)}")
