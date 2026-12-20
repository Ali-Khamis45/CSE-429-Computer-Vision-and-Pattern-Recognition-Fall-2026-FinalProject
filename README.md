# Detecting AI-generated images with CLIP (CSE 429 final project)

Ali Mohammed Abdelmgeed | Nadeen Hany Mohammed Ahmed

We train a real-vs-fake detector on images from one generator (Stable Diffusion v1.4)
and test how well it works on 8 generators (cross-generator generalisation).
The main model follows UnivFD (Ojha et al., CVPR 2023): a frozen CLIP ViT-L/14 with a
light classifier on its image features.

## Setup (Windows, NVIDIA GPU)

1. Install Python 3.12.
2. In the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. Check that PyTorch sees the GPU:
   ```
   .venv\Scripts\python scripts\check_env.py
   ```
4. Put the extracted GenImage subset in `dataset\` (not in git). Expected layout:
   ```
   dataset\imagenet_ai_0419_sdv4\train\ai, train\nature, val\ai, val\nature
   dataset\<7 other generators>\val\ai, val\nature
   ```
   `ai` = fake (label 1), `nature` = real (label 0). The scripts only read this folder.

Always run the scripts with `.venv\Scripts\python`, from the project folder.

## Steps

| Step | Command | Output |
|---|---|---|
| 1. Index the images, fix the split | `.venv\Scripts\python scripts\build_index.py` | `results\index.csv`, `results\split_sdv14.csv` |
| 2. Extract CLIP features | `.venv\Scripts\python scripts\extract_clip.py` | `features\<variant>\<generator>\<split>\all.npy` + `all.csv` |
| 3. Linear probe | `.venv\Scripts\python scripts\linear_probe.py` | a folder in `runs\`, `results\linear_probe.csv`, `results\RESULTS.md` |
| 4. Model D v1 (simplified mask) | `.venv\Scripts\python scripts\causal_mask.py --sparsity 0.1 --hsic 0` | a folder in `runs\`, `results\RESULTS.md` |
| 5. Model D v2 (CausalCLIP as in the paper) | `.venv\Scripts\python scripts\causal_clip.py --lr 1e-2 --sparsity 1` | a folder in `runs\`, `results\RESULTS.md` |
| 6. Augmented copy of the training images | `.venv\Scripts\python scripts\extract_clip.py --variants jpeg_aug` | `features\jpeg_aug\sdv14\train\all.npy` |
| 7. Models B and D v2 with augmentation | add `--aug` to the commands of step 3 and step 5 | a folder in `runs\`, `results\RESULTS.md` |
| 8. Model A (ResNet-50, trained on the images) | `.venv\Scripts\python scripts\resnet50.py` (add `--timing-test` for a 4-minute speed test that saves nothing) | a folder in `runs\` (with `predictions\`), `results\RESULTS.md` |
| 9. Model C (CLIP + LoRA, trained on the images) | `.venv\Scripts\python scripts\clip_lora.py` (add `--timing-test` for a 4-minute speed test that saves nothing) | a folder in `runs\` (with `predictions\` and `test_per_epoch.csv`), `results\RESULTS.md` |
| 10. Threshold analysis (no training) | `.venv\Scripts\python scripts\threshold_analysis.py` | `logits\` in the main-table run folders, `results\tables\T5_threshold`, `results\RESULTS.md` |
| 11. Heatmaps and their deletion test (no training) | `.venv\Scripts\python scripts\heatmaps.py` (add `--timing-test` for a 3-minute test on 16 images that saves nothing) | `heatmaps\` and two figures in the run folders of Models A, B and C, `results\heatmap_sample.csv`, `results\tables\T6_faithfulness`, `results\RESULTS.md` |
| 12. Training data size for Model B (Experiment 4, no image is read) | `.venv\Scripts\python scripts\data_size.py` (about 2 minutes; `--sizes` and `--seeds` run a part) | `runs\E4_data_size\`, then `make_report.py` writes `results\tables\T10_data_size` and `results\figures_report\E4_data_size.png`; write-up `docs\experiments\E_data_size.md` |
| 13. Extra test: ChatGPT and Gemini images against real photos from outside ImageNet (Experiment 1, no training) | `.venv\Scripts\python scripts\sample_coco.py` once (200 COCO photos from `extra_test\Real.zip` into `extra_test\RealCOCO`) and `.venv\Scripts\python scripts\sample_imagenet.py` once (200 ImageNet photos into `extra_test\RealImageNet`, the content control) and `.venv\Scripts\python scripts\sample_coco_object.py` once (needs the COCO 2017 annotations, `annotations_trainval2017.zip` from cocodataset.org, in `extra_test\RealCOCO_annotations\`; writes the subject-to-category mapping to `results\extra_test\` and copies 200 object-centred COCO photos of our prompt subjects into `extra_test\RealCOCO_object`, which replaced the planned phone photos), then `.venv\Scripts\python scripts\extra_test.py` (about 2 minutes; only new images are scored) | `runs\E1_extra_test\`, then `make_report.py` writes `results\tables\T7_extra_test` and `results\figures_report\E1_extra_test.png`; write-up `docs\experiments\E_extra_test.md` |
| 14. Error analysis (Experiments 2a and 2b, no training) | `.venv\Scripts\python scripts\error_analysis.py export` (about 2 minutes; `--part extra` for part a only, which is re-run when the extra test changes), then `.venv\Scripts\python scripts\error_analysis.py sample` (cuts each tag sheet to 60 rows, seed 42, shuffled; the group of each row is kept apart in `tags_sample_key.csv` so the tagging is blind) and `.venv\Scripts\python scripts\error_analysis.py sheets` (one numbered contact sheet per sample, `tags_sample_sheet.jpg`), fill in the two `tags_sample.csv` (we had the tags proposed blind by a vision-language model that saw only the numbered images in the git-ignored `tag_images\`, and checked 10 rows per sample by eye) and run `.venv\Scripts\python scripts\error_analysis.py count` | `results\error_analysis\` (pictures of real extra-test photos in `extra_test\Real_private\`, not in git), then `make_report.py` writes `results\tables\T8_error_analysis`; write-up `docs\experiments\E_error_analysis.md` |
| 15. Robustness to image changes for Models A, B and C (Experiment 3, no training) | `.venv\Scripts\python scripts\robustness.py --timing 16` for a timing test (saves nothing), then `.venv\Scripts\python scripts\robustness.py` (about 75 minutes on a 4 GB laptop GPU; saves every 250 images and skips finished parts when run again); then `.venv\Scripts\python scripts\robustness_size_check.py` (1 minute, checks whether Model C's scores follow image size); then the size test `.venv\Scripts\python scripts\size_test.py` (25 minutes; real photos resized to each generator's fake size and fakes resized to 375 px, Models B and C; skips finished files) | `runs\E3_robustness\` and `runs\E3_robustness\size_test\` (the `parts\` folder is not in git), then `make_report.py` writes `results\tables\T9_robustness` and `results\figures_report\E3_robustness.png`; write-up `docs\experiments\E_robustness.md` |
| Rebuild the report | `.venv\Scripts\python scripts\make_report.py` | `results\RESULTS.md`, `results\tables\`, `results\figures_report\` |

Model C adds small LoRA matrices (rank 8) to the attention of every block of the CLIP image
encoder and trains them together with a linear head (`src\lora.py`). It uses the same image
preprocessing as the saved features, so it differs from Model B only by LoRA. About 25 minutes
per epoch on an RTX 3060 Laptop, about 2 hours for the 5 epochs. The holdout is checked 4 times
per epoch, and `last.pt` is saved at every check. After every epoch the model is also tested on
the 8 generators (`test_per_epoch.csv`): this is for analysis only and is never used to choose
the checkpoint.

The threshold analysis (step 10) asks whether another decision threshold than 0.5 helps. The
threshold is set from the 2,000 real holdout images only (`src\thresholds.py`): `t_95` is the
value that 95% of them stay below, so 5% of real holdout images would be called fake. Fake
images of the test generators are never used to choose a threshold. The script first saves the
logits of the main-table run of every model (once; a few minutes for models A and C, which
read the images again), then rebuilds the report.

The heatmaps (step 11) ask which part of an image made a model say "fake". Three methods draw
a map of 16 x 16 cells (`src\heatmaps.py`): Grad-CAM, occlusion (a gray patch is moved over the
image) and attention rollout (CLIP models only). A deletion test then checks every map: the 10%,
20% and 30% of the cells it ranks highest are replaced by a blurred copy (and, as a second test,
by gray), and the drop of the fake logit is compared with two controls that never look at the
model, a random map and a center map. The images are a fixed sample of 50 fake + 50 real test
images per generator (800 images, seed 42, `results\heatmap_sample.csv`). About 80 minutes on an
RTX 3060 Laptop for Models A, B and C; occlusion is the slow part and is saved every 40 images,
so a stopped run continues where it was. For Model C the maps are also made again with a
re-initialised linear head (the sanity check of Adebayo et al., 2018).

Model A does not use the saved CLIP features. It reads the images directly: the `jpeg` step,
shorter side resized to 256 px, a random 224 x 224 crop and a left-right flip in training, the
central 224 x 224 crop for the holdout and the test images. About 2 minutes per epoch on an
RTX 3060 Laptop. The ImageNet weights (about 100 MB) are downloaded the first time.

Feature variants (each one ends with the standard CLIP preprocess):
- `jpeg` (**main protocol**): every image, real and fake, is re-encoded to JPEG quality 95
  in memory first. Real GenImage images are JPEG files and fake ones are PNG, so this stops
  a detector from learning only the file format. Every model trains and tests on this variant.
- `orig`: nothing extra. Kept only as the shortcut comparison.
- `jpeg_res`: every image is resized so its shorter side is 256 px, center-cropped to
  256 x 256, then re-encoded to JPEG quality 95. Separates the file format from the image
  resolution (BigGAN is 128 px, ADM / GLIDE / VQDM are 256 px, the others 512 px or more).
- `res_only`: the same resize and crop as `jpeg_res`, but without the JPEG step.

Training augmentation (`+ aug` rows in the results): `jpeg_aug` is one augmented copy of the
40,000 SD v1.4 training images, made after the `jpeg` step: Gaussian blur with probability 0.5
(sigma 0 to 3), then JPEG compression with probability 0.5 (quality 30 to 100), seed 42.
This is the recipe of Wang et al. (CVPR 2020). It is our choice; the CausalCLIP paper does not
say which augmentation it uses. `--aug` trains on the original and the augmented features
together. The holdout and the test images are never augmented.

Data split:
- train: SD v1.4 train minus the holdout (18,000 real + 18,000 fake)
- holdout: 2,000 real + 2,000 fake from SD v1.4 train, used to pick the best epoch and for early stopping
- test: the val images of all 8 generators (1,000 real + 1,000 fake each), never used for any decision

## Two rules every script follows

**Nothing heavy runs twice.**
- Feature extraction saves a part every 2,000 images. After a crash, run the same command
  again and it continues from the first missing part.
- Training saves `checkpoints\last.pt` after every epoch and `checkpoints\best.pt` at the best epoch.
  Ctrl+C saves `last.pt` before exiting.
- Running a training script again with the same settings skips training and loads `best.pt`.
  A stopped run is continued with `--resume`. If any setting changed, a new run starts.
  `--force` always starts a new run.
- Evaluation only loads saved checkpoints and features.
- The seed is 42 everywhere.

**Every number is documented automatically.** Each run has its own folder:
```
runs\<YYYYMMDD-HHMM>_<model>_<variant>\
    config.yaml         every setting, the config hash and the git commit (see the note below)
    train_log.csv       loss and holdout metrics per epoch
    metrics.json        accuracy and average precision per generator, and the mean
    per_generator.csv   the same table as CSV
    checkpoints\        last.pt, best.pt (not in git)
    figures\            accuracy_per_generator.png, loss_curve.png
```
Models A and C also have `predictions\<generator>.csv` (the score of every test image).
The main-table run of every model also has `logits\<part>.csv` (the model output before the
sigmoid, for the holdout and for every generator), written by `scripts\threshold_analysis.py`.
The main-table runs of Models A, B and C also have `heatmaps\` (the maps of the 800 sample
images as `.npy`, `deletion.csv`, and `sanity.csv` for Model C), written by `scripts\heatmaps.py`.

What is in `results\`:
- `RESULTS.md`: every table, rebuilt from the run folders by `scripts\make_report.py`.
- `tables\`: the tables of the written report, each as `.md` and `.csv`: `T1_format_shortcut`,
  `T2_main` (accuracy), `T3_main_ap` (average precision), `T4_d_settings`, `T5_threshold`
  (threshold set from real holdout images only), `T6_faithfulness` (deletion test of the
  heatmaps). The first line of
  every file is its caption; read a `.csv` with `pd.read_csv(file, comment="#")`. Rebuilt too.
- `figures_report\`: copies of the key figures under clear names; `INDEX.md` says which run
  each one comes from. Rebuilt too.
- `EXPERIMENTS_LOG.md`: written by hand, one entry per experiment (what, why, key number, what we learned).
- `FINDINGS.md`: written by hand, updated after every experiment. Each finding is set next to
  what the papers claim, with the evidence, a verdict and the caveats.
- `commit_hash_map.csv`: old hash, new hash and subject of the first 30 commits. On 2026-12-11 we
  rewrote the commit history once (the author details of the commits and a few lines of text in the
  README and the two notebooks; no code and no result changed), so every commit got a new hash. The
  `git_commit` values in the runs' `config.yaml` files are the first 7 characters of an **old** hash;
  look them up in the `old_hash` column to find the commit as it is in this repository.
- `EXTRA_TEST_GUIDE.md`: how we planned to collect the extra test set (our own phone photos and images from newer
  tools; the phone photos were later replaced by object-centred COCO photos, see `docs\experiments\E_extra_test.md`): the 50 prompts, how to save the files, the folder structure. The images themselves are in
  `extra_test\`, which is not in git.
- `REPORT_NOTES.md`: written by hand, updated after every experiment. The key messages for the
  final report, in the order of the report's sections; every point names its table, figure
  and finding.

## Folders

```
src\        shared code: config.py, data.py, runs.py, trainer.py, lora.py, metrics.py, thresholds.py, heatmaps.py, plots.py, results.py, report.py
scripts\    the commands in the table above
dataset\    the images (read-only, not in git)
features\   CLIP embeddings (not in git)
runs\       one folder per training run
results\    index, split, result tables
notebooks\  the two Colab notebooks that built the dataset
```

`notebooks\GenImage_subset_builder_fixed.ipynb` is the Colab notebook that built `dataset\` from GenImage.
`notebooks\GenImage_subset_builder.ipynb` is its first version, kept for reference.

## Run the app

The web app has two parts: the backend in `app\backend\` (Python; it loads the models) and the frontend
in `app\frontend\` (the pages in the browser). `run_app.bat` starts both under one address,
`http://localhost:8000`. The steps are the same with and without a GPU.

**Once per computer**

1. Do "Setup" above (Python 3.12, `.venv`, `requirements.txt`). The dataset (step 4 there) is optional
   for the app, see the table below.
2. Install the packages of the server:
   `.venv\Scripts\python -m pip install -r app\backend\requirements.txt`
3. Install Node.js 20.19 or newer (https://nodejs.org). It is only needed to build the pages.
4. Get the files that are not in git:

| Not in git | Where it goes | Without it |
|---|---|---|
| The checkpoints of Models A, B and C: `best.pt` (270 MB, under 1 MB, 9 MB). Copy them from the other student. | `runs\20261211-0616_resnet50_jpeg\checkpoints\`, `runs\20261210-2114_linearprobe_jpeg\checkpoints\`, `runs\20261211-0714_cliplora_jpeg\checkpoints\` | That model is not loaded. The badge in the top right of the page shows which of A, B and C are there. |
| The CLIP ViT-L/14 weights (about 0.9 GB) | the Hugging Face cache of the user; it was filled when `scripts\extract_clip.py` first ran | The server stops at the start with "Failed to download weights": it never downloads by itself. To download them once, run `set HF_HUB_OFFLINE=0` and then `run_app.bat` in the same terminal (this one line is not tested here, our computer already has the weights). |
| `dataset\` | the project folder | The gallery shows only the 100 ChatGPT and Gemini images (they are in git). Uploads work as usual. |

**Every time**

Double-click `run_app.bat`, or run it in a terminal. It does three things:

1. If `app\frontend\dist` is missing, it builds the pages (`npm install` the first time, which needs the
   internet, then `npm run build`, about one second).
2. It starts the server from `.venv` and loads the models (about 20 seconds).
3. It opens `http://localhost:8000` in the browser when the server is ready.

Close the window (or press Ctrl+C) to stop. Two options, typed before `run_app.bat` in the same terminal:
`set REBUILD=1` builds the pages again (do this after a `git pull` that changed `app\frontend`), and
`set NO_BROWSER=1` does not open the browser.

**With an NVIDIA GPU.** The badge in the top right says "GPU". The server holds about 3 GB of GPU memory,
so close other programs that use the GPU (a training run, for example).

**Without a GPU.** Nothing changes in the steps: `requirements.txt` installs the CUDA build of PyTorch,
which also runs on a computer without an NVIDIA GPU. The badge says "CPU" and the answers are the same
(the logits differ by less than 0.1). Only the times change: a prediction takes about a second, and a
heatmap of Model C about two minutes. The progress bar stays near its end during that time; wait for it.

Measured on 2026-12-19 through `run_app.bat`, on one laptop (Ryzen 7 5800H, RTX 3060 Laptop 6 GB); for
the right column the GPU was hidden from the server (`CUDA_VISIBLE_DEVICES=-1`):

| What | With the GPU | CPU only |
|---|---|---|
| Start, from `run_app.bat` until the server answers | 19.3 s | 16.5 s |
| Predict, Model C, a 1024 x 1024 PNG of 1.8 MB (upload included), one request right after another | 0.09 s | 0.7 s |
| The same, after a pause of 3 seconds or more (the laptop GPU has to wake up; this is the usual case in a demo) | about 0.4 s | 0.7 s |
| Predict, Models A, B and C together, same image (after a pause: about 0.4 s) | 0.16 s | 1.4 s |
| Predict, Model C, a small image (256 x 256) / a large one (1752 x 2336 JPEG, 3.2 MB) | 0.04 s / 0.16 s | not measured |
| Heatmap, Model B or C (225 runs of the model) | 2.4 s to 2.5 s | 129 s |
| Heatmap, Model A | 0.36 s | 9.3 s |
| GPU memory held by the server, all models loaded, after the first heatmap | 2,860 MB (the weights alone: 1,290 MB); about 3.1 of 6 GB in use on the card | none |

**Working on the frontend.** For pages that reload while you edit them, start the server
(`set NO_BROWSER=1`, then `run_app.bat`) and, in a second terminal, `npm run dev` in `app\frontend`
(http://localhost:5173). `app\frontend\.env` has `VITE_USE_MOCK=false`, so these pages talk to the real
server; with `true` they answer with made-up data and need no server. More in `app\frontend\README.md`.

**If something goes wrong**

| What you see | What to do |
|---|---|
| "The frontend is not built yet and Node.js is not installed" | Install Node.js, run `run_app.bat` again. |
| A red badge "Backend offline", or "Can't reach the backend" | The server window was closed or is still loading. Start `run_app.bat`; the badge turns green by itself, then click "Try again". |
| The pages look old after a `git pull` | `set REBUILD=1`, then `run_app.bat`. |
| The server stops at once with an error about port 8000 ("only one usage of each socket address") | Another copy is still running. Close its window. |
| The badge shows only some of A, B, C | The checkpoint of the missing model is not on this computer (table above). |

Screenshots of the four pages (1920 x 1080) are in `results\figures_report\app\`.

## Web app (backend)

`app\backend\` is the server of the project's web app (FastAPI). It loads Models A, B and C once and
answers the frontend (`app\frontend\`) under `/api`. The routes, with one example answer each, are in
`docs\API.md`. How to start it: "Run the app" above.

```
.venv\Scripts\python -m pytest app\backend\tests                        (the tests, about half a minute)
```

The server alone, without `run_app.bat`: `.venv\Scripts\python -m uvicorn app.backend.main:app --port 8000`.
The page at `/` is the built frontend (`app\frontend\dist`); without it the page says so and the API
still works. The server listens on this computer only (127.0.0.1).

What the server does:

- **Same answers as the experiments.** An image goes through the `jpeg` protocol of the experiments
  (plus one step for phone photos: a photo that is stored rotated is turned upright first). Models B
  and C share one CLIP in memory; for Model B the LoRA weights are switched off.
- **Thresholds.** t_95 and t_99 of each model are computed from the saved holdout logits with
  `src\thresholds.py` and checked against table T5 when the server starts.
- **Heatmap.** The occlusion map in the setting that passed our deletion test (16 x 16 grid, gray
  patch of 28 x 28 pixels, 225 positions).
- **Uploads stay in memory.** The last 16 uploaded images are kept in memory for the heatmap; nothing
  is written to disk. JPEG, PNG, WebP and BMP up to 20 MB; HEIC is refused.
- **Results pages.** `/api/results` and `/api/about` read `results\` when a request comes in, so they
  follow `scripts\make_report.py`.
- **No GPU:** the server runs on the CPU (reported by `/api/health`); a heatmap of Model B or C then
  takes minutes.

The tests check that the app gives the same logits as the saved runs (at most 0.1 logit apart on 48
test images; the largest difference is 0.055), the same occlusion maps as the heatmap experiment, that
the shared CLIP with LoRA off is exactly Model B, and that an upload is never written to disk. The
tests that need the models are skipped on a computer without `dataset\` or the checkpoints.

Times and memory, measured through `run_app.bat`: the table in "Run the app" above.

## Web app (frontend)

`app\frontend\` is the demo web app (React + Vite): Detect, Compare, Results and How it works. It talks to
the backend in `app\backend\` through `/api`. How to run the dev server and how to build it:
[`app/frontend/README.md`](app/frontend/README.md).

## Papers

The PDFs are kept locally in `docs_imp\` and are not in git.

- CausalCLIP: https://arxiv.org/abs/2512.13285
- Explaining AI-Image Detection: https://arxiv.org/abs/2607.29581
- DeeCLIP: https://arxiv.org/abs/2504.19876

Not in `docs_imp\`, read on arXiv (full references are at the end of `results\FINDINGS.md`):
- UnivFD (Ojha et al.): https://arxiv.org/abs/2302.10174
- Wang et al., CNN-generated images: https://arxiv.org/abs/1912.11035
- GenImage: https://arxiv.org/abs/2306.08571
