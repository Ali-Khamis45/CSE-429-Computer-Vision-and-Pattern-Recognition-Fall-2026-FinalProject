# Experiments log

Written by hand after each experiment: what we ran, why, the key number, what we learned.
The full tables are in `RESULTS.md`; the settings of each run are in `runs/<run>/config.yaml`.

## 2026-12-10: QuickGELU fix in feature extraction (obstacle)

- **What was wrong:** `open_clip` built ViT-L-14 with the standard GELU activation, but the OpenAI CLIP weights were trained with QuickGELU. The model still loads and runs with the wrong activation, so the embeddings would have been silently wrong.
- **How we caught it:** before the full extraction we ran a 2,000-image test chunk. Its log had the warning `QuickGELU mismatch between final model config (quick_gelu=False) and pretrained tag 'openai' (quick_gelu=True)`.
- **Fix:** `scripts/extract_clip.py` now loads the model with `force_quick_gelu=True`. The warning is gone, and the two test parts made before the fix were deleted and extracted again.
- **What we learned:** read the log of a short test run before a long one. No features made with the wrong activation were used for any result.

## 2026-12-10: Linear probe on frozen CLIP ViT-L/14, orig vs jpeg features

Runs: `20261210-2053_linearprobe_orig`, `20261210-2054_linearprobe_jpeg` (lr 1e-3, batch 256, early stopping on the holdout).

- **What we ran:** one linear layer on the CLIP image embedding, trained on 36,000 SD v1.4 images, best epoch picked on the 4,000-image holdout, tested on 8 generators. Once on the standard features (`orig`) and once with every image re-encoded to JPEG quality 95 first (`jpeg`).
- **Why:** the UnivFD baseline, and a check for the file-format shortcut (real images are JPEG files, fake ones are PNG).
- **Key numbers (accuracy, mean of 8 generators):** orig 82.1%, jpeg 76.8%. Mean of the 7 unseen generators: orig 80.1%, jpeg 74.0%. Random guess is 50%.
- **Where the JPEG step changes the result:** BigGAN 75.7% -> 53.0%, VQDM 64.5% -> 53.3%, ADM 66.3% -> 60.7%, GLIDE 84.4% -> 79.8%. Midjourney, SD v1.4, SD v1.5 and Wukong move by less than 1 point.
- **What we learned:** the four generators that lose accuracy are the low-resolution ones (BigGAN 128 px, ADM / GLIDE / VQDM 256 px); the four that do not are 512 px or larger. With the JPEG step, BigGAN and VQDM are close to random guess. This fits the file-format shortcut, but it does not prove it: re-encoding could also remove real traces of the generator. We report the `jpeg` row as the cautious number.
- **Cross-check:** scikit-learn logistic regression on the same features gives a mean accuracy of 82.5% (orig) and 78.0% (jpeg), within 1.2 points of the probe. It is better on the holdout (97.6% vs 96.2% for orig), so the PyTorch probe is slightly under-trained; its loss was still falling when the learning rate decayed. Next: try a higher learning rate.
