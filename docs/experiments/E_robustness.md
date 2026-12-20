# Experiment 3: robustness to everyday image changes

Table: [`results/tables/T9_robustness.md`](../../results/tables/T9_robustness.md). Figure: [`results/figures_report/E3_robustness.png`](../../results/figures_report/E3_robustness.png). Finding: F10 in [`results/FINDINGS.md`](../../results/FINDINGS.md). Run folder: `runs/E3_robustness/` (size test: `runs/E3_robustness/size_test/`). Scripts: [`scripts/robustness.py`](../../scripts/robustness.py), [`scripts/size_test.py`](../../scripts/size_test.py).

## 1. Purpose

All our test numbers so far come from images that went through one fixed step: JPEG at quality 95. Images found online have usually been through much more: stronger compression, resizing, sometimes blur, or a messenger app that does several of these at once. This experiment asks how models A, B and C behave when every test image is changed in one of these ways first, with the decision threshold kept exactly as it was set on clean images.

A second part, the size test, was added after the main run. It asks whether Model C's scores depend on image size, because in GenImage the real photos and each generator's fakes have different sizes.

## 2. Hypotheses

Copied from `results/EXPERIMENTS_LOG.md`, entry "2026-12-20: Robustness to everyday image changes (Experiment 3), plan and hypotheses, written before the run". Written on 2026-12-20, before the run (commit `130e10b`). Clean values at `t_95` (T5): A 66.8, B 77.3, C 81.2.

1. The clean condition reproduces the saved logits of the main runs: largest difference under 0.05, same decision at 0.5 for at least 99.9% of the images.
2. JPEG 90 moves the unseen-7 mean accuracy at `t_95` by less than 2 points for all three models (every image already goes through JPEG 95).
3. Model A loses the most: at JPEG 50 or blur 2 its accuracy on SD v1.4 (the training generator) falls by more than 20 points.
4. Model B (frozen CLIP, linear head) loses the least: its unseen-7 mean at `t_95` stays within 5 points of clean under every condition.
5. Model C loses more than B under JPEG 50 and blur 2 (LoRA can learn low-level traces that these changes remove), but stays above A.
6. With `t_95` fixed, the loss comes mainly from fakes being called real (TPR at `t_95` falls), not from more false alarms: FPR at `t_95` stays at or below 10% for every model and condition.
7. whatsapp gives the same result as JPEG 75 within 2 points, because few GenImage images are larger than 1600 px.
8. TPR at 5% FPR falls less than accuracy at `t_95`, so part of the loss is a shift of the logits that a new threshold could fix. This is for understanding only; we keep `t_95`.

**Size test** (added after the main run, when Model C's gain showed up). Copied from the entry "2026-12-20: Size test for Model C (part of Experiment 3), plan and hypotheses, written before the run" (commit `8689716`), written on 2026-12-20 before the size test ran. Numbered S1 to S7 here; in the log they are 1 to 7.

- S1. Arm R, clean, C: real photos resized to 256 px (ADM, GLIDE, VQDM) and 128 px (BigGAN) are called fake more often: FPR at `t_95` at least 10% on each of the four.
- S2. Arm R, clean, C: the mean accuracy at `t_95` on ADM, GLIDE, VQDM and BigGAN falls by at least 5 points when the real photos have the fakes' size.
- S3. Arm R, JPEG 50, C: with real photos at the fakes' size, the JPEG 50 gain on ADM, GLIDE and VQDM (native mean +21.6) shrinks to less than half.
- S4. Arm F, C: with the fakes of ADM, GLIDE and VQDM at 375 px, the JPEG 50 gain in TPR at `t_95` shrinks to less than half of the gain at their own size.
- S5. Arm R, clean, C: real photos resized to 512 px (SD v1.4, SD v1.5, Wukong; the size of the training fakes) reach an FPR at `t_95` above 10%. Least sure of the five.
- S6. Model B depends less on size: its mean change in FPR at `t_95` in arm R (clean, 8 generators, in absolute points) is less than half of Model C's.
- S7. If S1 to S3 hold, Model C's gain from `t_95` on ADM, GLIDE, VQDM and BigGAN (F11, K7) partly rests on the size gap; a note goes into F11 and K7.

## 3. Data

- The GenImage val images of all 8 generators: 1,000 real (ImageNet photos) and 1,000 fake each, 16,000 images in total. The same images as T2 and T5.
- Image sizes, measured for this write-up (median shorter side): real photos 375 px in every folder; fakes 1024 px (Midjourney), 512 px (SD v1.4, SD v1.5, Wukong), 256 px (ADM, GLIDE, VQDM), 128 px (BigGAN). 42 of the 16,000 images have a longest side above 1600 px.
- Size test: the same 16,000 images; in arm R the 8,000 real photos are resized, in arm F the 8,000 fakes.
- Models: the main runs `20261211-0616_resnet50_jpeg` (A), `20261210-2114_linearprobe_jpeg` (B), `20261211-0714_cliplora_jpeg` (C). Their checkpoints match `MANIFEST.csv` (checked before Experiment 1).

## 4. Method

- Eight conditions, each applied to the original file: clean (no change); JPEG quality 90, 75, 50; down50 (width and height halved, bicubic); Gaussian blur with sigma 1 and 2 pixels (the same blur function as the training augmentation in `src/data.py`); whatsapp (longest side reduced to 1600 px if longer, then JPEG quality 75).
- After the change, the normal `jpeg` protocol (JPEG quality 95) and each model's own preprocess follow, as in every other test. So "JPEG 50" means quality 50 and then quality 95.
- Threshold: `t_95` of each model, from its clean real holdout logits (`runs/<run>/logits/holdout.csv`): A −4.097, B −0.871, C −7.589. It is the same for every condition. Nothing is chosen on the changed images.
- Measures per model, condition and generator: accuracy at `t_95` and at 0.5, FPR and TPR at `t_95`, AP, and TPR at 5% FPR. The last one sets its own threshold on each generator's real test images under the same change, so it is for comparison only and chooses nothing. The main summary is the mean over the 7 generators other than SD v1.4.
- Each image is read once and all 8 versions are made from it; the three models run together on the GPU in the same precision as in their main runs. Logits are saved in parts of 250 images, and a part on disk is not computed again.
- Check: the clean logits are compared with the saved logits of the main runs (`check_clean.csv`).
- Extra check, added after the run when Model C's gain showed up (`scripts/robustness_size_check.py`, output `runs/E3_robustness/size_check.txt`; uses only the saved logits and the image sizes, chooses nothing): median logits of Model C per generator, class and condition, and the false-alarm rate of Model C on real photos grouped by their shorter side.
- **Size test** (`scripts/size_test.py`, output `runs/E3_robustness/size_test/`), a direct test of the size explanation, Models B and C only:
  - Arm R: the 1,000 real test photos of each generator, resized (bicubic, aspect ratio kept) so that their shorter side equals the median shorter side of that generator's fakes (1024, 512, 256 or 128 px), scored against that generator's fakes at their own size.
  - Arm F: the 1,000 fakes of each generator, resized so that their shorter side is 375 px (the median of the real photos), scored against the real photos at their own size.
  - Two conditions, clean and JPEG 50, applied after the resize; then the `jpeg` protocol and the model's preprocess, as above. The images at their own size are not scored again: their logits come from the main run of this experiment.
  - Same `t_95` as above (B −0.871, C −7.589). Measures: accuracy, FPR and TPR at `t_95`, AP, median logit of the changed images.
  - All 1,000 images per generator and arm (Nadeen's choice after the timing test, before any result; the plan had said 500 if the run took over 15 minutes).
  - Check: 16 real and 16 fake images per generator are scored without the resize and compared with the saved logits (`check_native.csv`).

## 5. How to reproduce

```
.venv\Scripts\python scripts\robustness.py --timing 16      # timing test, saves nothing
.venv\Scripts\python scripts\robustness.py                  # full run, about 75 minutes on an RTX 3050 Ti Laptop (4 GB)
.venv\Scripts\python scripts\robustness_size_check.py       # extra check of Section 6, about 1 minute
.venv\Scripts\python scripts\size_test.py --timing 32       # size test, timing only, saves nothing
.venv\Scripts\python scripts\size_test.py                   # size test, 25 minutes (needs the logits of robustness.py)
.venv\Scripts\python scripts\make_report.py                 # writes T9 (with the size-test parts) and copies the figure
```

- The full run took 72.7 minutes (batch 8, 4 workers, at most 2.7 GB of GPU memory). If it stops, run the same command again: finished parts are skipped.
- `git_commit` in `runs/E3_robustness/experiment.yaml` was filled in by hand (`130e10b`): git was not on the PATH of the shell that ran the script, so it wrote "unknown". `src/` and `scripts/` had no uncommitted changes at that commit. After the run, only the figure layout and one printed timing message in `scripts/robustness.py` were changed; the figure was redrawn from the saved `metrics.csv`.
- The size test took 25.0 minutes (batch 16, 4 workers, at most 2.4 GB of GPU memory); one file per arm and generator, and a file on disk is skipped. Its `experiment.yaml` says `git_commit: 4b289b3-dirty`. The uncommitted changes were the line endings of T1 to T6 and `src/report_experiments.py` (the new T9 parts, not used by the run); `scripts/size_test.py` is unchanged since `8689716`.

## 6. Results

Mean over the 7 unseen generators, in %:

| Model | Measure | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | accuracy at `t_95` | 66.8 | 66.2 | 66.3 | 65.5 | 66.7 | 63.9 | 63.7 | 66.3 |
| B | accuracy at `t_95` | 77.3 | 75.1 | 76.3 | 69.5 | 73.5 | 65.4 | 62.6 | 76.3 |
| C | accuracy at `t_95` | 81.2 | 82.8 | 85.9 | 91.9 | 83.8 | 85.6 | 82.7 | 85.9 |
| A | AP | 69.7 | 66.9 | 66.7 | 66.9 | 70.7 | 66.1 | 66.0 | 66.7 |
| B | AP | 86.8 | 86.4 | 89.3 | 87.1 | 86.0 | 72.1 | 68.6 | 89.3 |
| C | AP | 90.9 | 94.2 | 94.5 | 97.1 | 93.8 | 88.1 | 86.8 | 94.6 |
| A | FPR at `t_95` | 4.5 | 4.7 | 2.8 | 1.5 | 3.9 | 13.2 | 11.3 | 2.8 |
| B | FPR at `t_95` | 6.9 | 4.4 | 4.1 | 1.4 | 5.2 | 34.0 | 35.0 | 4.2 |
| C | FPR at `t_95` | 4.6 | 2.9 | 5.0 | 5.2 | 5.4 | 16.4 | 32.5 | 4.8 |
| A | TPR at `t_95` | 38.1 | 37.0 | 35.5 | 32.6 | 37.3 | 41.0 | 38.7 | 35.5 |
| B | TPR at `t_95` | 61.4 | 54.6 | 56.7 | 40.3 | 52.2 | 64.8 | 60.3 | 56.7 |
| C | TPR at `t_95` | 67.0 | 68.4 | 76.7 | 88.9 | 73.1 | 87.7 | 97.8 | 76.7 |

Accuracy at 0.5, TPR at 5% FPR and the per-generator tables are in T9.

- **Check of the clean condition:** largest difference to the saved logits A 0.016, B 0.003, C 0.000; the decision at 0.5 is the same for 100% of the images for all three models.
- **Model A** hardly moves: at most 3.1 points (blur 2) on the unseen mean, at most 4.3 points on SD v1.4 (98.1 to 93.8 at blur 2). It is close to chance on ADM, GLIDE, VQDM and BigGAN under every condition, so there is little left to lose there.
- **Model B** loses the most. JPEG 50: −7.8 points, almost all from fakes called real (TPR 61.4 to 40.3, FPR 1.4). Blur: −11.9 (sigma 1) and −14.7 (sigma 2), now from false alarms: a third of the real photos are called fake (FPR 34 to 35%), and AP falls from 86.8 to 68.6, so the two classes overlap more and no threshold would fix it. On GLIDE accuracy at `t_95` falls from 83.6 to 60.5 (JPEG 50) and 55.6 (blur 2).
- **Model C goes up**, not down, under most changes, and most under JPEG 50 (81.2 to 91.9), and it goes up on exactly the generators where it was weak: ADM 54.2 to 75.5, VQDM 62.4 to 93.0, GLIDE 81.7 to 94.6. FPR stays at 5.2% and AP rises from 90.9 to 97.1, so this is not just a threshold effect. Under blur the gain at `t_95` is not real: FPR goes to 16.4% (sigma 1) and 32.5% (sigma 2), TPR at 5% FPR falls from 68.2 to 49.7, and AP falls.
- **Model C at 0.5** falls instead: down50 66.6 to 58.0, JPEG 50 66.6 to 60.1. On SD v1.4, its training generator, accuracy at 0.5 falls from 100.0 to 59.3 under down50 and to 77.5 under JPEG 50, while accuracy at `t_95` stays at 95.4 and 97.5.
- **What moves Model C** (extra check, median logits): the real photos hardly move under any change (−9.0 clean, −8.9 JPEG 50, −8.8 down50, −8.1 blur 2). The fakes move a lot, and in a way that follows image size:
  - JPEG 50 pushes the small fakes towards "fake" (ADM −8.4 to −7.5, VQDM −8.1 to −6.3, GLIDE −7.1 to −6.1) and pulls the 512 px fakes towards "real" (SD v1.4 8.0 to 0.6, Wukong 7.7 to −2.3).
  - down50 turns 1024 px Midjourney fakes, which become 512 px, the size of the training fakes, from −3.1 to 5.5, and turns 512 px SD v1.4 fakes, which become 256 px, from 8.0 to −4.2.
  - Among the real photos, JPEG 50 raises C's false-alarm rate only for the small ones: shorter side under 300 px (372 photos) 4.3% to 17.2%; 300 to 374 px (1,814) 3.6% to 5.0%; 375 px and more (5,814) 4.9% to 4.4%.
- **whatsapp** equals JPEG 75 within 0.1 points for all three models: only 42 of the 16,000 images are resized by it.
- **Hypotheses:**

| # | Hypothesis | Verdict |
|---|---|---|
| 1 | Clean reproduces the saved logits | Holds (largest difference 0.016, 100% same decisions) |
| 2 | JPEG 90 moves the unseen mean by under 2 points | Holds for A (−0.6) and C (+1.6); B moves −2.2, just over the line and within noise |
| 3 | A loses more than 20 points on SD v1.4 at JPEG 50 or blur 2 | Wrong: −1.2 and −4.3 |
| 4 | B stays within 5 points of clean under every condition | Wrong: JPEG 50 −7.8, blur 1 −11.9, blur 2 −14.7; B loses the most |
| 5 | C loses more than B under JPEG 50 and blur 2, but stays above A | Wrong: at `t_95` C gains (+10.7, +1.5); by AP and TPR at 5% FPR, C loses less than B under blur 2 |
| 6 | The loss comes from fakes called real; FPR at `t_95` stays at or below 10% | Wrong for blur: FPR 11 to 35% for all three models. Holds for JPEG and down50 (at most 5.4%) |
| 7 | whatsapp = JPEG 75 within 2 points | Holds (within 0.1) |
| 8 | TPR at 5% FPR falls less than accuracy at `t_95` | Mixed: holds for B under JPEG 50 (TPR at 5% FPR unchanged at 55.9, accuracy −7.8), so there the logits shift; wrong under blur (B: TPR at 5% FPR −21.8, accuracy −14.7), where the classes truly overlap |

### Size test

Check: scored at their own size, the 32 check images per generator give the saved logits within 0.0044 (B) and 0.0078 (C).

Mean over the 7 unseen generators, own size → resized, in %:

| Model | Arm | Condition | accuracy at `t_95` | FPR at `t_95` | TPR at `t_95` | AP |
|---|---|---|---:|---:|---:|---:|
| C | R (real photos at the fakes' size) | clean | 81.2 → 71.4 | 4.6 → 24.1 | 67.0 (same) | 90.9 → 82.6 |
| C | R | JPEG 50 | 91.9 → 76.5 | 5.2 → 35.9 | 88.9 (same) | 97.1 → 84.7 |
| C | F (fakes at 375 px) | clean | 81.2 → 63.4 | 4.6 (same) | 67.0 → 31.4 | 90.9 → 77.6 |
| C | F | JPEG 50 | 91.9 → 57.0 | 5.2 (same) | 88.9 → 19.2 | 97.1 → 68.9 |
| B | R | clean | 77.3 → 74.7 | 6.9 → 12.0 | 61.4 (same) | 86.8 → 84.8 |
| B | R | JPEG 50 | 69.5 → 67.2 | 1.4 → 5.9 | 40.3 (same) | 87.1 → 86.2 |
| B | F | clean | 77.3 → 81.1 | 6.9 (same) | 61.4 → 69.1 | 86.8 → 91.1 |
| B | F | JPEG 50 | 69.5 → 57.7 | 1.4 (same) | 40.3 → 16.8 | 87.1 → 77.3 |

Per generator, Model C, clean (T9 has every cell):

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fake size (px) | 1024 | 512 | 512 | 256 | 256 | 512 | 256 | 128 |
| arm R: FPR, own → resized | 3.8 → 26.9 | 4.3 → 44.2 | 4.2 → 43.7 | 5.0 → 11.8 | 4.4 → 10.3 | 5.1 → 44.4 | 4.9 → 10.7 | 4.7 → 20.8 |
| arm R: accuracy | 93.8 → 82.2 | 97.9 → 77.9 | 97.9 → 78.1 | 54.2 → 50.8 | 81.7 → 78.8 | 97.5 → 77.8 | 62.4 → 59.5 | 81.0 → 72.9 |
| arm F: TPR, own → 375 px | 91.3 → 30.1 | 100.0 → 56.6 | 100.0 → 53.5 | 13.4 → 8.2 | 67.8 → 15.5 | 100.0 → 40.8 | 29.7 → 9.1 | 66.6 → 62.5 |
| arm F: accuracy | 93.8 → 63.1 | 97.9 → 76.1 | 97.9 → 74.7 | 54.2 → 51.6 | 81.7 → 55.5 | 97.5 → 67.8 | 62.4 → 52.1 | 81.0 → 78.9 |

- **Model C follows size most at 512 px, the size of its training fakes.** Real photos enlarged from about 375 to 512 px are called fake 44% of the time. SD v1.4 fakes reduced from 512 to 375 px are caught 56.6% of the time (from 100.0); their median logit goes from 8.0 to −7.4, inside the band of real photos (−9.0). Real photos enlarged to 1024 px, a much bigger resize, are called fake less often (26.9%).
- **ADM, GLIDE, VQDM, BigGAN (the generators where `t_95` helped C most, F11):** with the real photos at the fakes' size, C's accuracy there falls from 69.8 to 65.5 (BigGAN −8.1, the other three about −3). Its FPR rises from 4.8% to 13.4% and its AP from 84.5 to 71.7. At 0.5 the four were at 50.2, so about a fifth of the gain from `t_95` (4.3 of 19.6 points) is lost. With the fakes at 375 px, GLIDE falls further (81.7 to 55.5), BigGAN hardly moves (81.0 to 78.9).
- **JPEG 50:** with the fakes of ADM, GLIDE and VQDM at 375 px, JPEG 50 no longer helps C: TPR at `t_95` changes by −5.0 points on average, against +43.5 at their own size (ADM 56.9 → 2.9, GLIDE 94.2 → 9.6, VQDM 90.4 → 5.2). With the real photos at 256 px instead, JPEG 50 still raises C's accuracy on these three (63.0 to 78.1), but now a quarter of the real photos are called fake (FPR 24.3%). So under JPEG 50, Model C calls small images fake, whether they are real or not.
- **Model B also reacts to size, less than C.** Real photos at 512 px: FPR 19 to 20% (C: 44%). Over the 8 generators, B's FPR changes by 6.7 points on average in arm R, C's by 22.1. In arm F, enlarging the small fakes to 375 px helps B: BigGAN 59.8 → 80.8, ADM 62.2 → 70.2, VQDM 59.8 → 69.9. Under JPEG 50, B misses most of the 512 px fakes once they are at 375 px (TPR on SD v1.4, SD v1.5, Wukong 83.7 → 37.9).
- **Hypotheses of the size test:**

| # | Hypothesis | Verdict |
|---|---|---|
| S1 | Arm R clean, C: FPR at least 10% on ADM, GLIDE, VQDM, BigGAN | Holds: 11.8, 10.3, 10.7, 20.8 (three of them only just over the line) |
| S2 | Arm R clean, C: mean accuracy on the four falls by at least 5 points | Wrong as written: −4.3 (69.8 → 65.5); AP falls 12.8 points |
| S3 | Arm R, C: the JPEG 50 gain on ADM, GLIDE, VQDM shrinks to less than half | Wrong: +15.1 (native +21.6), but with FPR 24.3% instead of 5% |
| S4 | Arm F, C: the JPEG 50 gain in TPR on ADM, GLIDE, VQDM shrinks to less than half | Holds: −5.0 against +43.5 |
| S5 | Arm R clean, C: real photos at 512 px reach FPR above 10% | Holds: 44% |
| S6 | B's mean FPR change in arm R is less than half of C's | Holds: 6.7 against 22.1 points; but B is not free of size (FPR 20% at 512 px) |
| S7 | If S1 to S3 hold, a note goes into F11 and K7 | Condition met only partly (S1 yes, S2 just missed, S3 no). The note was added because Nadeen asked for it if the size cue is confirmed, and S1, S4 and S5 confirm it for C. The note gives the measured share: about a fifth of the gain |

## 7. What it means

**What the papers say** (only what we found in the papers in `D:\FinalProject\docs_imp`):

- DeeCLIP (Keita et al. 2025, arXiv:2504.19876), Table 3 on p. 10 and Figure 5 on p. 11: for DeeCLIP and C2P-CLIP, under Gaussian blur "performance decreases as severity increases", and under JPEG compression "both methods degrade with lower quality"; DeeCLIP's mean accuracy falls from 86.38% at blur sigma 1 to 69.82% at sigma 3, and from 68.33% at JPEG 80 to 61.52% at JPEG 60. The Abstract says DeeCLIP is built for "robustness against degradations such as compression and blurring".
- CausalCLIP (arXiv:2512.13285v3), "Robustness" on p. 7 and Figure 4: under JPEG compression and Gaussian blur, "Conventional approaches degrade significantly as perturbations increase", with UnivFD among the methods shown.
- Kuturin et al. (arXiv:2607.29581), p. 11, related work: a study of preprocessing finds "per-generator conclusions moving by up to 0.38 AUROC when the resize policy changes"; p. 13: "any transform that changes the codec (JPEG, resize, blur)" is applied to both classes, and a JPEG applied to both classes could create a new shortcut ("aligned double JPEG = fake"). The Abstract: "compression history, not synthesis, drives naive evaluation".
- Wang et al. 2020 and Zhu et al. 2023 (GenImage) are quoted in F6 and the old F10, but they are not in `docs_imp`, so their claims were not checked again for this experiment.

**What our results mean:**

- Model B behaves as the papers describe for UnivFD-style models: it loses accuracy under strong JPEG and under blur. Blur is the worst change for it, and it hurts in the way that matters most in use: real photos get called fake (a third of them at sigma 2). This fits F6, where blur augmentation cost Model B 11 points on GLIDE: blur seems to remove whatever B uses to separate GLIDE images.
- Model A is "robust" only in a weak sense: it hardly changes, but on four of the seven unseen generators it was at chance already.
- Model C's gains should not be read as robustness. Its scores move with image size: changes that make small fakes look more processed push them towards "fake", and halving the size of the 1024 px Midjourney fakes to the 512 px of the training fakes turns most of them to "fake", while halving the 512 px SD fakes turns most of them to "real" at 0.5 (median logit −4.2). The size check on real photos points the same way: JPEG 50 raises C's false alarms only on small real photos. The size test confirms this directly. Real photos brought to 512 px look fake to C (44%), and SD v1.4 fakes brought to 375 px look real to it in about half of the cases. C has learned, in large part, what an image of the size of its training fakes looks like after CLIP's resize to 224 px. The JPEG 50 gain on ADM, GLIDE and VQDM exists only while those fakes are small (256 px). At 375 px it is gone, and with real photos at 256 px it comes with a quarter of them called fake. In real use, fakes and photos come in all sizes, so this gain would not carry over.
- The size test also touches the headline result (F11, K7). On ADM, GLIDE, VQDM and BigGAN, where `t_95` lifted C from chance, about a fifth of the gain (4.3 of 19.6 points) goes away when the real photos have the fakes' size. False alarms there rise from 5% to 13%. The rest of the gain stays. GLIDE in particular keeps 78.8% with size-matched real photos. So the threshold result is not only a size effect, but part of it is.
- Model B is not free of the size cue either: it calls a fifth of the real photos fake at 512 px, and it detects small fakes better once they are enlarged. Its dependence is about a third of C's (FPR change 6.7 against 22.1 points).
- This is the same kind of problem the Kuturin paper describes for file format: a cue in how the dataset was built, not in how the image was generated. Here the cue is image size combined with compression.
- For the report: under everyday changes, B is the least reliable of the three, C keeps the highest numbers but for a reason we do not trust (now shown by the size test), and A is stable but weak. The threshold `t_95` set on clean images does not stay valid under blur for any model.

## 8. Limits

- Only models A, B and C. The augmented models (B + aug, D v2 + aug), which were trained with blur and JPEG, were not tested; they are the natural next test of Wang et al.'s claim that augmentation buys robustness.
- One strength per change, and each change alone (plus whatsapp). No combinations, no other resizing methods, no crops, no screenshots.
- The real photos and the fakes differ in size by generator (Section 3), so any change that acts differently on small and large images is mixed with this size gap. The size test addresses this for Models B and C only (not A).
- The size test cannot fully separate size from resizing: a resized image also carries the traces of the resize (interpolation when enlarged, averaging when reduced). Two results point to size and not to resizing alone. First, resizing moves real photos towards "fake" but SD fakes towards "real", so it is not one trace that always means "fake". Second, real photos enlarged to 1024 px, the biggest resize, are called fake less often than those enlarged to 512 px. Even so, part of the effect may come from resizing itself.
- One resize method (bicubic) and one target size per generator (the median); fakes of one generator all have nearly the same size, real photos vary (S1's FPR values of 10.3 to 11.8% are within a point or two of the line).
- The own-size numbers and the resized numbers use the same `t_95`, set on real holdout photos at their own size. That is the point of the test, but it means the resized numbers show how C behaves on sizes its threshold was not set for; they do not show what a size-matched dataset would give.
- After JPEG 50 every image is compressed again at quality 95. That is our protocol, but it means "JPEG 50" here is two compressions, not one.
- With 2,000 images per generator, differences under about 2 points are noise (B at JPEG 90: −2.2).

## 9. Surprises

- Model C becomes more accurate under strong compression, and on its three weakest generators at once. We expected the opposite. The extra check points to image size, not to better detection, and the size test confirms it.
- A small resize is enough: SD v1.4 fakes reduced from 512 to 375 px, a factor of 0.73, drop from 100% to 57% caught by Model C, the model trained on them.
- Size alone did not undo most of the threshold result on ADM, GLIDE, VQDM and BigGAN (−4.3 points, we expected at least −5). We had expected the size gap to explain more of it.
- Blur makes real photos look fake to all three models, most of all to B (35% false alarms at sigma 2). We expected blur to make fakes look real.
- Model C, at the usual threshold 0.5, misses most SD v1.4 fakes once they are halved in size (100.0 to 59.3), the generator it was trained on. At `t_95` it still catches them, because `t_95` sits far below 0 (−7.59).
- B is fooled more by JPEG 90 than by JPEG 75 on its unseen mean (75.1 against 76.3), and AP rises at JPEG 75 (86.8 to 89.3). The accuracy difference is within noise; the AP rise of 2.5 points is just above it.
