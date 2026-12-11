"""Rebuild the result files from the run folders. Trains nothing, evaluates nothing.

Writes:
  results/RESULTS.md          every table, with notes
  results/tables/             the tables of the written report, each as .md and .csv:
                                T1_format_shortcut  Model B on orig / res_only / jpeg / jpeg_res
                                T2_main             all models, accuracy
                                T3_main_ap          all models, average precision
                                T4_d_settings       the Model D settings tried
                                T5_threshold        threshold set from real holdout images only
                                                    (needs scripts/threshold_analysis.py first)
                                T6_faithfulness     deletion test of the heatmaps, Models A, B, C
                                                    (needs scripts/heatmaps.py first)
                              (the first line of every file is its caption; read the
                               .csv files with pd.read_csv(file, comment="#"))
  results/figures_report/     copies of the key figures, with INDEX.md saying where each is from

Run:  .venv\\Scripts\\python scripts\\make_report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "import src" works

from src import config
from src.report import FIGURES_DIR, TABLES_DIR, write_results_md

if __name__ == "__main__":
    path = write_results_md()
    for written in (path, TABLES_DIR, FIGURES_DIR):
        print(f"wrote {written.relative_to(config.ROOT)}")
