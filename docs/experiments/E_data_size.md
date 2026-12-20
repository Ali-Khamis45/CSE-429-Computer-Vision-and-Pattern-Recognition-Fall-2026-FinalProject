# Experiment 4: how much training data does Model B need?

Table: [`results/tables/T10_data_size.md`](../../results/tables/T10_data_size.md). Figure: [`results/figures_report/E4_data_size.png`](../../results/figures_report/E4_data_size.png). Finding: F14 in [`results/FINDINGS.md`](../../results/FINDINGS.md). Run folder: `runs/E4_data_size/`. Script: [`scripts/data_size.py`](../../scripts/data_size.py).

## 1. Purpose

Our detectors are trained on 18,000 real and 18,000 fake SD v1.4 images. This experiment asks how much of that data Model B (one linear layer on the frozen CLIP ViT-L/14 features) actually needs, and whether more data of the training generator helps on the generators it has never seen. Model B is the only model cheap enough to train 15 times: it works on the saved CLIP features, so one run takes seconds.

## 2. Hypotheses

Copied from `results/EXPERIMENTS_LOG.md`, entry "2026-12-19: Training data size for Model B, plan and hypotheses written before the run". Written on 2026-12-19, before the run.

- Holdout: frozen CLIP features separate SD v1.4 fakes from real photos with little data. We expect a holdout accuracy above 95% already at 1,000 images per class, and less than 3 points between 1,000 and 18,000.
- Unseen generators: more SD v1.4 data teaches the probe more about SD v1.4, not about other generators. We expect the mean accuracy on the 7 unseen generators to change less than the holdout accuracy between 1,000 and 18,000 (it may even go down a little). We do not predict the direction.
- Spread: the 3 seeds differ most at 1,000 images per class (about 1 to 2 points on the unseen mean) and least at 18,000, where only the initialisation and batch order differ.
- Hard generators: ADM, VQDM and BigGAN stay within about 10 points of random guess at every size; more data of the training generator does not fix them.

## 3. Data

- Training: subsets of the 36,000-image SD v1.4 training split (`results/split_sdv14.csv`, subset `train`): 1,000, 2,500, 5,000, 10,000 and 18,000 images per class, always as many real as fake.
- Holdout (best epoch, early stopping, thresholds): the full SD v1.4 holdout, 2,000 real + 2,000 fake images, the same in every run.
- Test: the val images of the 8 GenImage generators, 1,000 real + 1,000 fake each. Never used for any decision.
- Every image went through the `jpeg` protocol (re-encoded to JPEG quality 95) before its CLIP features were saved (`features/jpeg/`). No image is read in this experiment; only the saved features are used.

## 4. Method

- Model: Model B's recipe, unchanged. One linear layer on the L2-normalised CLIP ViT-L/14 image embedding; Adam, learning rate 1e-2, no weight decay, cosine schedule over at most 100 epochs, batch size 256. After every epoch the holdout accuracy is measured; the best epoch is kept and training stops after 10 epochs without a better holdout accuracy. The training loop is the function `train` of `scripts/linear_probe.py`, imported and not copied.
- Subsets: for each seed (42, 43, 44), one random order of the 18,000 training images of each class is drawn with that seed. A run with n images per class takes the first n of that order and keeps the rows in their original file order. So for one seed the smaller sets are inside the larger ones. The seed also sets the weight initialisation and the batch order.
- At 18,000 per class the three seeds train on the same images and differ only in initialisation and batch order. Seed 42 at 18,000 is exactly Model B's run; the script checks this against Model B's saved logits.
- Numbers per run: holdout accuracy at 0.5; accuracy at 0.5 and at `t_95` on each generator and their mean over the 7 unseen generators; average precision (AP); the false-positive rate that `t_95` gives on the real test images. `t_95` is the 95th percentile of the logits of the run's own 2,000 real holdout images (`src/thresholds.py`), so each run has its own threshold, set without any test image.
- Reported: mean over the 3 seeds, with the lowest and highest seed.

## 5. How to reproduce

```
.venv\Scripts\python scripts\data_size.py
.venv\Scripts\python scripts\make_report.py
```

The first command trains the 15 runs (about 2 minutes in total on an RTX 3050 Ti Laptop GPU; it also runs on the CPU and gives the same numbers) and writes `runs/E4_data_size/`; a run whose `metrics.json` exists with the same settings is skipped. `--sizes` and `--seeds` run a part of the grid. The second command writes table T10 and copies the figure to `results/figures_report/E4_data_size.png`. Needs the saved features `features/jpeg/sdv14/train/` and `features/jpeg/<generator>/val/` (from `scripts/extract_clip.py`).

Files in `runs/E4_data_size/`: `experiment.yaml` (the settings of the whole experiment), one folder per run `n<n>_seed<s>/` with `config.yaml`, `train_log.csv`, `metrics.json` and `per_generator.csv` (checkpoints are not in git), `per_run.csv`, `per_generator.csv`, `summary.csv`, `figures/accuracy_vs_size.png` and `run_log.txt`.

## 6. Results

Run on 2026-12-20 in `.venv` (Python 3.12.10, torch 2.5.1+cu121, RTX 3050 Ti Laptop GPU), commit `cc7f7ea`. The 15 runs took 2 to 10 seconds each. Check: seed 42 at 18,000 per class gives back the logits of Model B (`20261210-2114_linearprobe_jpeg`) exactly (largest difference 0.0), and its unseen accuracy is 75.1% at 0.5 and 77.3% at `t_95`, as in T5.

The first start stopped after 4 runs with a Windows file error (`PermissionError` when a checkpoint file was renamed, most likely the virus scanner holding the new file). The script was started again; the 4 finished runs were skipped and the other 11 trained. Nothing else was changed.

Mean over the 3 seeds, lowest to highest seed in brackets, in %. Full table: T10.

| Images per class | Holdout accuracy | 7 unseen: accuracy at 0.5 | 7 unseen: accuracy at `t_95` | 7 unseen: AP | 7 unseen: TPR at 5% FPR | `t_95` (logit, mean) |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 | 95.2 (95.0-95.5) | 72.5 (72.4-72.6) | 71.9 (71.7-72.3) | 79.8 (79.6-80.2) | 46.6 (46.1-47.7) | +0.21 |
| 2,500 | 96.4 (96.1-96.5) | 73.8 (73.3-74.6) | 73.9 (73.2-74.7) | 82.7 (82.0-83.7) | 50.7 (49.9-51.8) | -0.04 |
| 5,000 | 97.1 (97.0-97.2) | 74.7 (74.0-75.1) | 75.3 (74.5-76.0) | 84.7 (83.9-85.3) | 53.3 (51.9-54.4) | -0.23 |
| 10,000 | 97.5 (97.5-97.5) | 74.9 (74.4-75.6) | 76.5 (76.2-77.0) | 85.9 (85.5-86.5) | 55.2 (54.4-56.7) | -0.61 |
| 18,000 | 97.7 (97.7-97.8) | 74.8 (74.5-75.1) | 77.0 (76.8-77.3) | 86.3 (86.1-86.8) | 55.4 (55.1-55.9) | -0.86 |

TPR at 5% FPR uses the real test images of each generator to set the threshold; it is only a yardstick (as in F11), not a result of our rule. The numbers are in `per_run.csv`.

From 1,000 to 18,000 images per class:
- Holdout accuracy: +2.5 points (95.2 -> 97.7).
- Unseen accuracy at 0.5: +2.3 points, and flat from 5,000 on (74.7, 74.9, 74.8).
- Unseen accuracy at `t_95`: +5.1 points (71.9 -> 77.0). It still rises from 5,000 to 18,000 (+1.7).
- Unseen AP: +6.5 points (79.8 -> 86.3). TPR at 5% FPR: +8.8 points (46.6 -> 55.4), flat from 10,000 on.
- The false-positive rate of `t_95` on the real test images is 6.6% to 7.1% at every size (target 5%).
- The best epoch comes earlier with more data: 69 on average at 1,000, 32 at 18,000.

Per generator, accuracy at `t_95`, 1,000 -> 18,000 (mean of 3 seeds): Midjourney 86.1 -> 87.5, SD v1.5 93.8 -> 96.1, ADM 58.1 -> 62.3, GLIDE 76.8 -> 83.1, Wukong 86.4 -> 92.0, VQDM 51.5 -> 58.9, BigGAN 50.7 -> 59.0. AP on VQDM 57.1 -> 71.4 and on BigGAN 57.2 -> 73.6 (+14.3 and +16.4), on ADM 68.4 -> 74.7. Midjourney is flat (AP 94.9 -> 95.7).

Seed spread (highest minus lowest seed) of the unseen accuracy at `t_95`: 0.6 points at 1,000, 1.5 at 2,500, 1.5 at 5,000, 0.8 at 10,000, 0.5 at 18,000. At 0.5: 0.2, 1.3, 1.1, 1.2 and 0.6.

Hypotheses, checked:
- Holdout above 95% at 1,000 and less than 3 points between 1,000 and 18,000: **holds** (95.2%, +2.5 points). The lowest seed at 1,000 is at 95.0%, just at the line.
- Unseen accuracy changes less than holdout accuracy: **not supported.** At 0.5 the change is about the same (+2.3 against +2.5); at `t_95` (+5.1) and in AP (+6.5) the unseen generators gain more than the holdout. It does not go down.
- Seed spread largest at 1,000 (1 to 2 points): **wrong.** At 1,000 the spread is the smallest but one (0.6 at `t_95`, 0.2 at 0.5); it is largest at 2,500 and 5,000 (1.5). All spreads are at most 1.5 points.
- ADM, VQDM and BigGAN within about 10 points of random guess at every size: **partly.** VQDM and BigGAN stay within 10 points (at most 59.0%), ADM goes above 60% from 2,500 on (60.1% to 62.3%). And more data does help these three: they gain the most AP of all generators.

## 7. What it means

- Model B needs little data to learn SD v1.4: 1,000 images per class already give 95.2% on the holdout, and 18 times more data adds 2.5 points.
- More SD v1.4 data does carry over to the unseen generators, mostly to the hard ones (VQDM, BigGAN, GLIDE, Wukong). The ranking of fakes (AP, TPR at 5% FPR) improves up to about 10,000 images per class and then levels off. So the training set we used is large enough for this model; more SD v1.4 images would add at most a point or so.
- Accuracy at 0.5 hides most of this gain: it is flat from 5,000 on, while accuracy at `t_95` keeps rising. The reason is in the last column of the table: with more data the logits of the real holdout images move down, and `t_95` moves with them (from +0.21 to -0.86). The fixed threshold 0.5 (logit 0) does not move, so it gets stricter as the data grows and misses more of the unseen fakes, which lie just above the real images. This is the same effect as in F11 (Model C), in a milder form, and one more reason to report AP or accuracy at a threshold set from real images.
- What the papers say. The four papers we have as PDFs (Kuturin et al. 2026, CausalCLIP, DeeCLIP, our proposal) were searched for a training-size study: not found. CausalCLIP (p. 2) cites Cozzolino et al. 2024 for the "strong zero- and few-shot generalization" of frozen CLIP features; we did not read that paper, so this is second hand. Ojha et al., Wang et al. and GenImage were not searched for this question (we only have their HTML versions, read for the earlier findings). So we make no claim about agreement with the papers.

## 8. Limits

- One model (Model B), one training generator (SD v1.4), one feature extractor (CLIP ViT-L/14). Models A and C are trained on the images and were not tested; a CNN trained from ImageNet weights may need much more data.
- 3 seeds per size. The spread is a lowest-to-highest range of 3 values, not a confidence interval.
- The sizes share data: for one seed the smaller sets are inside the larger ones, and at 18,000 per class all seeds use the same images. The test sets are the same for every run, so the differences between sizes are paired; differences under about 1 point on the unseen mean are within the seed spread and should not be read.
- The holdout picks the best epoch and early stopping in every run. With 1,000 images per class the holdout (4,000 images) is larger than the training set; that is a choice of the design (the holdout stays fixed) and not how one would train with little data in practice.
- `t_95` calls 6.6% to 7.1% of the real test images fake at every size, not 5%; a part of the accuracy at `t_95` comes from these extra false alarms (as in F11). TPR at 5% FPR, which does not have this problem, shows the same trend.

## 9. Surprises

- The unseen generators gained more from extra data than the holdout did. We expected more SD v1.4 data to make the probe more specific to SD v1.4; instead the AP on VQDM and BigGAN rose by 14 and 16 points.
- The seeds disagree least at 1,000 images per class, not most. A possible reason, not tested: with few images the probe trains for many epochs (69 on average) and ends near the same solution, while at 2,500 and 5,000 it stops earlier and the stopping point varies more.
- At 18,000 per class, where the seeds use the same images, they still differ by 0.5 points on the unseen mean only because of the initialisation and batch order. Seeds 43 and 44 also stopped at epoch 25, seed 42 (Model B) at epoch 46.
- `t_95` moves from above 0 to below 0 as the data grows, which explains why accuracy at 0.5 stops improving (section 7).
