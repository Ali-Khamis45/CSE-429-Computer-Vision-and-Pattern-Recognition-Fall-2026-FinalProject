<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/banner.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/banner-light.svg">
    <img src="assets/readme/banner.svg" width="100%" alt="Real or imagined? Detecting AI-generated images from generators the model never saw. Below the title, 90 real photos and 90 AI-generated images sit on a line by the score Model C gives them, and the decision threshold moves from 0.5 to t95.">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-5BC0BE?style=flat&labelColor=1C2541&logo=python&logoColor=E6ECF3" alt="Python 3.12"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5.1-5BC0BE?style=flat&labelColor=1C2541&logo=pytorch&logoColor=E6ECF3" alt="PyTorch 2.5.1"></a>
  <a href="https://github.com/mlfoundations/open_clip"><img src="https://img.shields.io/badge/open__clip-3.3.0-5BC0BE?style=flat&labelColor=1C2541" alt="open_clip 3.3.0"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.140-5BC0BE?style=flat&labelColor=1C2541&logo=fastapi&logoColor=E6ECF3" alt="FastAPI 0.140"></a>
  <a href="app/frontend/"><img src="https://img.shields.io/badge/React_19-Vite_8-5BC0BE?style=flat&labelColor=1C2541&logo=react&logoColor=E6ECF3" alt="React 19 and Vite 8"></a>
  <a href="report/CSE429_Final_Report.pdf"><img src="https://img.shields.io/badge/Report-PDF-FF8A5B?style=flat&labelColor=1C2541" alt="Report PDF"></a>
</p>

<p align="center">
  <a href="assets/readme/demo.mp4"><img src="assets/readme/demo.gif" width="100%" alt="The demo app in 38 seconds: a Midjourney image from the sample library is called AI-generated and gets an occlusion map, the three models are compared at 0.5 and at t95, a real photo is called real, and the Results page is scrolled."></a>
</p>

<p align="center"><sub>The app, recorded against the real models. <a href="assets/readme/demo.mp4">Watch the full-size video (mp4, 38 s)</a>.</sub></p>

<!-- VIDEO: replace this whole comment with the GitHub video URL (https://github.com/user-attachments/assets/...) on a line of its own. GitHub turns it into a player. -->

<p align="center">
  <a href="#results">Results</a>&nbsp;&nbsp;&nbsp;
  <a href="#how-it-works">How it works</a>&nbsp;&nbsp;&nbsp;
  <a href="#what-we-found">What we found</a>&nbsp;&nbsp;&nbsp;
  <a href="#limits">Limits</a>&nbsp;&nbsp;&nbsp;
  <a href="#run-it-yourself">Run it yourself</a>&nbsp;&nbsp;&nbsp;
  <a href="#team">Team</a>
</p>

## In one minute

A detector of AI-generated images usually works on the generator it was trained on and fails on new ones. We train five detectors on Stable Diffusion v1.4 only and test them on eight generators, 56,000 images in total.

First we removed a shortcut. In GenImage the real images are JPEG files and the fake ones are PNG, and a detector can learn the file format instead of the image. Giving every image the same JPEG encoding cost our CLIP probe 4.4 points of accuracy, so every later number is measured without that shortcut.

The main result needs no retraining. With a decision threshold set from 2,000 real photos, in place of the usual 0.5, CLIP + LoRA goes from 66.6% to 81.2% accuracy on the seven generators it never saw.

The limits are just as real. ADM and VQDM stay near chance, blur and resizing move the scores, each model was trained once, and we did not test phone photos.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/glance.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/glance-light.svg">
  <img src="assets/readme/glance.svg" width="100%" alt="Results at a glance. Model C on 7 unseen generators: 66.6% accuracy at the 0.5 threshold, 81.2% with a threshold set from real photos (Table T5). File-format shortcut: 4.4 points of accuracy lost once real and fake images get the same JPEG encoding (Table T1). 1 of 3 heatmap methods passed the deletion test: occlusion (Table T6). 56,000 images.">
</picture>

All five models are trained on SD v1.4 and tested on 1,000 real and 1,000 fake images from each of eight generators. "Unseen" is the mean over the seven generators that are not SD v1.4. Numbers are in %.

| Model | What it is | Accuracy, 8 generators, at 0.5 | Unseen, at 0.5 | Unseen, at t<sub>95</sub> | Average precision |
|---|---|---:|---:|---:|---:|
| A | ResNet-50, fine-tuned on pixels | 70.0 | 65.8 | 66.8 | 73.4 |
| B | Linear probe on frozen CLIP ViT-L/14 | 77.9 | 75.1 | 77.3 | 88.4 |
| **C** | **CLIP ViT-L/14 + LoRA** | 70.7 | 66.6 | **81.2** | **92.0** |
| D v1 | CausalCLIP-style mask, simplified | 77.5 | 74.7 | 76.4 | 87.4 |
| D v2 | CausalCLIP as in the paper | 77.6 | 74.7 | 76.8 | 86.9 |

Sources: accuracy at 0.5 from [T2](results/tables/T2_main.md), the two unseen columns from [T5](results/tables/T5_threshold.md), average precision from [T3](results/tables/T3_main_ap.md). Every table is rebuilt from the run folders by `scripts/make_report.py`.

Model C has the best ranking of all five (average precision 92.0) and almost the worst accuracy at 0.5. The figure shows why. Real photos sit in a narrow group near a logit of −9. Many fakes land just above that group but below 0, so the usual threshold calls them real.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/threshold.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/threshold-light.svg">
  <img src="assets/readme/threshold.svg" width="100%" alt="Histogram of Model C's scores for 7,000 real photos and 7,000 AI-generated images from 7 unseen generators. Real photos form a narrow group near a logit of minus 9. With the threshold at 0.5 (logit 0) accuracy is 66.6%. With the threshold t95 at minus 7.59 accuracy is 81.2%.">
</picture>

## How it works

```mermaid
flowchart LR
    I["Image"] --> J["Re-encode as<br/>JPEG quality 95"]
    J --> E["CLIP ViT-L/14 and a linear head<br/>(+ LoRA in Model C)"]
    E --> L["Logit"]
    R["2,000 real photos<br/>held out from training"] --> T["Threshold t95<br/>95% of them score below it"]
    L --> V{"Logit above t95?"}
    T --> V
    V -- "yes" --> F["AI-generated"]
    V -- "no" --> N["Real"]
    V -- "within 1 logit" --> U["Not sure"]
    L -.-> O["Occlusion map:<br/>cover 225 patches,<br/>read the score again"]
```

1. **Same file format for everyone.** Every image, real or fake, is re-encoded to JPEG quality 95 in memory before any model sees it.
2. **A score.** CLIP ViT-L/14 turns the image into features and a linear head turns them into one number, the logit. Model C also trains small LoRA matrices (rank 8) inside CLIP.
3. **A threshold that never saw a fake.** t<sub>95</sub> is the value that 95% of 2,000 held-out real photos stay below. No image of a test generator is used to set it.
4. **A verdict, and a map.** Above the threshold the image is called AI-generated. For the map we cover 225 patches one at a time and read the score again, the one method that passed our deletion test.

| Model | Backbone | What is trained | Input |
|---|---|---|---|
| A | ResNet-50 (ImageNet weights) | the whole network | pixels, 224 x 224 crop |
| B | CLIP ViT-L/14, frozen | a linear layer | saved CLIP features |
| C | CLIP ViT-L/14 | LoRA (rank 8) in every attention block, and a linear head | pixels, CLIP preprocess |
| D v1 | CLIP ViT-L/14, frozen | a learned mask over the 768 features, and a linear layer | saved CLIP features |
| D v2 | CLIP ViT-L/14, frozen | CausalCLIP as described in its paper | saved CLIP features |

The demo app shows Models A, B and C. Its pages read the tables and figures from `results/`, so the app and the report cannot disagree.

<table>
  <tr>
    <td width="50%"><img src="assets/readme/app-detect.png" alt="Detect page: a Midjourney image is called likely AI-generated, with the occlusion map next to the original."></td>
    <td width="50%"><img src="assets/readme/app-detect-real.png" alt="Detect page: a real photo is called likely real."></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/readme/app-compare.png" alt="Compare page: the three models score one image, each on its own axis with its threshold."></td>
    <td width="50%"><img src="assets/readme/app-how-it-works.png" alt="How it works page of the app."></td>
  </tr>
</table>

## What we found

Each finding names its table. The longer write-up, with what the papers claim next to what we measured, is in [results/FINDINGS.md](results/FINDINGS.md).

### 1. The file format was a shortcut

Model B trained and tested on the files as they are reaches 82.3% mean accuracy. With the same JPEG encoding for real and fake images it reaches 77.9%. The drop is largest on the generators that were hard anyway: BigGAN falls from 71.9% to 56.5% and VQDM from 67.7% to 56.5%. Table: [T1](results/tables/T1_format_shortcut.md).

<table>
  <tr>
    <td width="50%"><img src="assets/readme/fig-format-orig.png" alt="Accuracy per generator of the linear probe on the original files."></td>
    <td width="50%"><img src="assets/readme/fig-format-jpeg.png" alt="Accuracy per generator of the linear probe after the JPEG step."></td>
  </tr>
  <tr>
    <td align="center"><sub>Files as they are (real = JPEG, fake = PNG)</sub></td>
    <td align="center"><sub>Every image re-encoded to JPEG 95</sub></td>
  </tr>
</table>

### 2. A CNN learns one generator, CLIP features carry further

ResNet-50 scores 99.1% on SD v1.4 and about 50% on ADM, GLIDE, VQDM and BigGAN: it is a coin flip on four of eight generators. The frozen CLIP probe reaches 77.9% mean accuracy and 88.4% average precision with one linear layer. Fine-tuning CLIP with LoRA gives the best ranking (92.0% average precision) but, at 0.5, barely better accuracy than the CNN (70.7% against 70.0%). Tables: [T2](results/tables/T2_main.md), [T3](results/tables/T3_main_ap.md).

<table>
  <tr>
    <td width="50%"><img src="assets/readme/fig-accuracy-resnet50.png" alt="Accuracy per generator of Model A, ResNet-50."></td>
    <td width="50%"><img src="assets/readme/fig-accuracy-clip-lora.png" alt="Accuracy per generator of Model C, CLIP with LoRA, at the 0.5 threshold."></td>
  </tr>
  <tr>
    <td align="center"><sub>Model A, ResNet-50</sub></td>
    <td align="center"><sub>Model C, CLIP + LoRA, both at 0.5</sub></td>
  </tr>
</table>

### 3. We could not reproduce CausalCLIP

The CausalCLIP paper reports 91.0% mean accuracy on seven of these generators (all but BigGAN). On the same seven, our version built from the paper reaches 80.3%, our simplified mask 80.8% and the plain linear probe 80.9%. Across all the settings we tried, the best mean accuracy over eight generators is 78.2%, against 77.9% for the probe. We do not know the paper's augmentation or its code, so this is "not reproduced by us", not "wrong". Tables: [T2](results/tables/T2_main.md), [T4](results/tables/T4_d_settings.md).

### 4. A threshold set from real photos only

Moving the threshold from 0.5 to t<sub>95</sub> lifts Model C from 66.6% to 81.2% on the unseen generators, Model B from 75.1% to 77.3% and Model A from 65.8% to 66.8%. The threshold keeps its promise on photos it has not seen: it calls 4.6% of the real test photos fake, against a target of 5%. ADM (54.2%) and VQDM (62.4%) stay hard for Model C even so. Table: [T5](results/tables/T5_threshold.md).

### 5. Only one of three heatmap methods found what the model uses

We tested Grad-CAM, attention rollout and occlusion with a deletion test: delete the cells a map ranks highest and see how far the score drops, compared with a random map and a centre map. Occlusion beat both controls for Model A (+1.50 logits, 95% interval 1.19 to 1.83) and Model C (+0.86, 0.70 to 1.02). Grad-CAM and attention rollout did not beat them for any model, and for Model B no method did. So the app shows occlusion maps only. Table: [T6](results/tables/T6_faithfulness.md).

<img src="assets/readme/fig-deletion-test.png" width="70%" alt="Deletion test for Model C: the occlusion line is far above Grad-CAM, attention rollout and the two controls.">

<img src="assets/readme/fig-heatmap-examples.jpg" width="100%" alt="Example heatmaps of Model C for the three methods.">

### 6. Newer generators are caught, photos from outside ImageNet raise false alarms

We made 50 images with ChatGPT and 50 with Gemini. At t<sub>95</sub> Model C caught all 100, Model B missed 2 and Model A missed 23. Real photos are the weak side: t<sub>95</sub> calls 8% to 14% of 200 random COCO photos fake, depending on the model, and 4% to 8% of 200 object-centred COCO photos. The target was 5%. Tables: [T7](results/tables/T7_extra_test.md), [T8](results/tables/T8_error_analysis.md). Write-up: [E_extra_test.md](docs/experiments/E_extra_test.md).

<img src="assets/readme/fig-extra-test.png" width="100%" alt="Extra test: false alarms on COCO and ImageNet photos and the share of ChatGPT and Gemini images caught, per model, with 95% intervals.">

### 7. Everyday image changes, and a size cue in Model C

JPEG quality 50 takes Model B from 77.3% to 69.5% on the unseen generators, and a blur of sigma 2 takes it to 62.6%. Blur also breaks the threshold: at sigma 2, t<sub>95</sub> calls 35.0% of real photos fake for Model B and 32.5% for Model C.

Model C looked better under compression (81.2% to 91.9% at JPEG 50). That made us suspicious, so we ran a size test. Real photos resized to the size of the fakes are called AI-generated 24.1% of the time, against 4.6% at their own size. Fakes resized to 375 px are caught 31.4% of the time, down from 67.0%. Part of what Model C reads is image size, not content. Table: [T9](results/tables/T9_robustness.md). Write-up: [E_robustness.md](docs/experiments/E_robustness.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/size-test.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/readme/size-test-light.svg">
  <img src="assets/readme/size-test.svg" width="100%" alt="Size test of Model C at t95. Real photos called AI-generated: 4.6% at their own size, 24.1% when resized to the size of the fakes. AI-generated images caught: 67.0% at their own size, 31.4% when resized to 375 px. Means of the 7 unseen generators.">
</picture>

<img src="assets/readme/fig-robustness.png" width="80%" alt="Accuracy of Models A, B and C at t95 on the 7 unseen generators under JPEG compression, downscaling, blur and a WhatsApp-like change.">

### 8. What the errors have in common

All three models miss the same 1,689 of 8,000 fakes, and almost all of them come from four generators: ADM (631), VQDM (581), BigGAN (301) and GLIDE (137). Shared false alarms are rare: 27 of 8,000 real photos. On the COCO photos, 15 of Model C's 23 false alarms are black-and-white or visibly edited, against 1 of the 37 other photos we tagged. Table: [T8](results/tables/T8_error_analysis.md). Write-up: [E_error_analysis.md](docs/experiments/E_error_analysis.md).

### 9. More training data helps a little

Model B trained on 1,000 images per class already reaches 95.2% on the SD v1.4 holdout and 71.9% on the unseen generators at t<sub>95</sub>. With 18,000 per class it reaches 97.7% and 77.0%. Eighteen times the data buys about five points on new generators. Table: [T10](results/tables/T10_data_size.md). Write-up: [E_data_size.md](docs/experiments/E_data_size.md).

<img src="assets/readme/fig-data-size.png" width="100%" alt="Accuracy and average precision of Model B for 1,000 to 18,000 training images per class, three seeds each.">

## Limits

- **Some generators stay hard.** With the new threshold Model C still reaches only 54.2% on ADM and 62.4% on VQDM.
- **Scenes.** The threshold is set on ImageNet photos. On everyday COCO scenes it raises 8% to 14% false alarms, not 5%.
- **Blur.** A light blur pushes real photos over the threshold. At sigma 2 the two CLIP models call about a third of them fake.
- **Image size.** Model C reacts to the size of an image. Resizing alone can flip its verdict.
- **Edited photos.** Black-and-white and visibly edited photos set off most of Model C's false alarms on COCO.
- **One training run.** Each model was trained once with seed 42. Only the training-size experiment used three seeds.
- **Phone photos.** We planned to test our own phone photos and replaced them with COCO photos. Photos straight from a phone are not tested.
- **Small extra test.** The ChatGPT and Gemini sets have 50 images each.

The app says so too. It answers "Not sure" when a score is within 1 logit of the threshold, and it adds a note to small uploads.

## Run it yourself

Windows with an NVIDIA GPU is what we used. The app also runs on the CPU.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\check_env.py
```

**Setup**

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

**The experiments, in order**

Fifteen steps take the project from the raw images to every table. Each script continues where it stopped, and none of them needs to run twice.

<details>
<summary>All 15 steps, with the exact command and what each one writes</summary>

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

</details>

<details>
<summary>Notes on the models, the feature variants, the augmentation and the data split</summary>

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

</details>

<details>
<summary>The two rules every script follows, and what is in <code>results/</code></summary>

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

</details>

**The app**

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

<details>
<summary>Working on the frontend, and what to do if something goes wrong</summary>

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

</details>

<details>
<summary>What the backend does, and its tests</summary>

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

</details>

More on the pages: [app/frontend/README.md](app/frontend/README.md). The API, with one example answer per route: [docs/API.md](docs/API.md).

## Repository map

```
src/                  shared code: data, training loop, LoRA, metrics, thresholds, heatmaps, plots, report
scripts/              one script per step of the table above
scripts/readme/       builds the pictures and the demo video of this README
app/backend/          FastAPI server: loads Models A, B and C, answers /api
app/frontend/         React + Vite pages: Detect, Compare, Results, How it works, Sample library
runs/                 one folder per training run: config, logs, metrics, logits, figures (checkpoints not in git)
results/              RESULTS.md, FINDINGS.md, REPORT_NOTES.md, EXPERIMENTS_LOG.md, the index and the split
results/tables/       tables T1 to T10, each as .md and .csv
results/figures_report/   the figures of the report
docs/                 API.md and one write-up per experiment
extra_test/           the ChatGPT and Gemini images of the extra test (our real photos are not in git)
notebooks/            the two Colab notebooks that built the dataset
assets/readme/        the pictures and the demo video of this README
dataset/, features/   the images and the CLIP features (not in git)
```

## Tech stack

| What | Used for |
|---|---|
| Python 3.12, PyTorch 2.5.1 (CUDA 12.1) | training and evaluation of all models |
| open_clip 3.3.0 | CLIP ViT-L/14 weights and preprocessing |
| LoRA, written in `src/lora.py` | Model C: rank 8 matrices in every attention block |
| torchvision | ResNet-50 with ImageNet weights (Model A) |
| scikit-learn, NumPy, pandas | average precision, thresholds, tables |
| Matplotlib | the figures of the report |
| FastAPI, Uvicorn | the backend of the demo app |
| React 19, Vite 8 | the pages of the demo app |
| pytest | 38 backend tests: the app gives the same logits and maps as the experiments |
| Playwright, ffmpeg | the demo video of this README |

## Team

CSE 429, Computer Vision and Pattern Recognition, Fall 2026. Egypt-Japan University of Science and Technology (E-JUST). Instructor: Dr. Ahmed Gomaa.

| | Student ID | Worked on |
|---|---|---|
| **Ali Mohammed Abdelmgeed Khamis** | 120230129 | Data index and split, the JPEG protocol and feature extraction, Models A, B, C, D v1 and D v2, the threshold analysis, the heatmaps and their deletion test, the backend, the redesign of the frontend |
| **Nadeen Hany Mohammed Ahmed** | 120230139 | The first version of the frontend (Detect, Compare, Results, How it works), the ChatGPT and Gemini image sets, the extra test, the error analysis, the robustness and size tests, the training-size experiment |

## References

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B. "Sanity Checks for Saliency Maps." Advances in Neural Information Processing Systems 31 (NeurIPS 2018). arXiv:1810.03292. <https://arxiv.org/abs/1810.03292>
- Kuturin, L., Sotnikov, I., Khusnutdinov, M., Potemkin, M., Baranas, P., Korepanova, A., Kalashnikov, A. "Explaining AI-Image Detection: What the Heatmap Actually Shows." arXiv preprint arXiv:2607.29581, 2026. <https://arxiv.org/abs/2607.29581>
- Liu, B., Qin, Q., He, Q. "CausalCLIP: Causally-Informed Feature Disentanglement and Filtering for Generalizable Detection of Generated Images." AAAI 2026. arXiv:2512.13285. <https://arxiv.org/abs/2512.13285>
- Keita, M., Hamidouche, W., Bougueffa Eutamene, H., Taleb-Ahmed, A., Hadid, A. "DeeCLIP: A Robust and Generalizable Transformer-Based Framework for Detecting AI-Generated Images." arXiv preprint arXiv:2504.19876, 2025. <https://arxiv.org/abs/2504.19876>
- Ojha, U., Li, Y., Lee, Y. J. "Towards Universal Fake Image Detectors that Generalize Across Generative Models." CVPR 2023, pp. 24480-24489. arXiv:2302.10174. <https://arxiv.org/abs/2302.10174>
- Wang, S.-Y., Wang, O., Zhang, R., Owens, A., Efros, A. A. "CNN-generated images are surprisingly easy to spot... for now." CVPR 2020, pp. 8695-8704. arXiv:1912.11035. <https://arxiv.org/abs/1912.11035>
- Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., Wang, Y. "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image." Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pp. 77771-77782. arXiv:2306.08571. <https://arxiv.org/abs/2306.08571>

Notes on each reference (where the venue and page numbers come from) are at the end of [results/FINDINGS.md](results/FINDINGS.md).
