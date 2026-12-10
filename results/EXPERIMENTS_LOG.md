# Experiments log

Written by hand after each experiment: what we ran, why, the key number, what we learned.
The full tables are in `RESULTS.md`; the settings of each run are in `runs/<run>/config.yaml`.

## 2026-12-10: QuickGELU fix in feature extraction (obstacle)

- **What was wrong:** `open_clip` built ViT-L-14 with the standard GELU activation, but the OpenAI CLIP weights were trained with QuickGELU. The model still loads and runs with the wrong activation, so the embeddings would have been silently wrong.
- **How we caught it:** before the full extraction we ran a 2,000-image test chunk. Its log had the warning `QuickGELU mismatch between final model config (quick_gelu=False) and pretrained tag 'openai' (quick_gelu=True)`.
- **Fix:** `scripts/extract_clip.py` now loads the model with `force_quick_gelu=True`. The warning is gone, and the two test parts made before the fix were deleted and extracted again.
- **What we learned:** read the log of a short test run before a long one. No features made with the wrong activation were used for any result.
