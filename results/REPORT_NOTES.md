# Report notes: key messages for the final report

Written by hand and updated after every experiment, like `FINDINGS.md`. Last update: 2026-12-20, after Experiment 4 (training data size: T10, F14, K9) and Experiment 1 (extra test with random and object-centred COCO photos; the object-centred set replaces the phone photos: T7, F12, K10, and the limit in F11 and K7), Experiment 2 (error analysis: T8, F13, K11; tags proposed blind by a vision-language model and spot-checked) and Experiment 3 (robustness: T9, F10, K12; with the size test, which also adds a note to F11 and K7). Each later experiment has a write-up in `docs/experiments/`.

How to read this file:
- Every point names its sources: a table in [`tables/`](tables/), a figure in [`figures_report/`](figures_report/) and a finding in [`FINDINGS.md`](FINDINGS.md) (F-number). "Figure: none yet" means the figure still has to be made (list in section 5).
- No number stands here without a source. If a number changes in a table, change it here too.
- Unless a point says otherwise: `jpeg` protocol, trained on SD v1.4 only, tested on 8 generators with 1,000 real + 1,000 fake images each, accuracy at threshold 0.5. "Unseen (7)" is the mean over the 7 generators that were not trained on. About 2 points on one generator is noise (`FINDINGS.md`, header).
- Tables: [T1](tables/T1_format_shortcut.md) file format, [T2](tables/T2_main.md) accuracy, [T3](tables/T3_main_ap.md) average precision (AP), [T4](tables/T4_d_settings.md) Model D settings, [T5](tables/T5_threshold.md) thresholds, [T6](tables/T6_faithfulness.md) deletion test of the heatmaps, [T7](tables/T7_extra_test.md) extra test (ChatGPT, Gemini, COCO photos), [T8](tables/T8_error_analysis.md) error analysis, [T9](tables/T9_robustness.md) robustness to image changes, [T10](tables/T10_data_size.md) training data size.

---

## 1. Abstract (draft)

**Motivation.** A detector for AI-generated images that is trained on one generator often fails on generators it has not seen. In the GenImage data there is a second trap: real images are JPEG files and fake ones PNG files, so a detector can score well by reading the file format. (Sources: F2, F1.)

**Approach.** We train on Stable Diffusion v1.4 only and test on 8 generators, after passing every image, real and fake, through the same JPEG step. We compare a fine-tuned ResNet-50 (A), a linear probe on frozen CLIP ViT-L/14 (B), CLIP with LoRA (C) and two versions of the CausalCLIP feature mask (D v1, D v2). Every choice is made on a holdout of SD v1.4 images, never on the test generators. (Sources: section 3; T2.)

**Main result.** CLIP with LoRA ranks fake images best (AP 92.0% over 8 generators, T3) but at the usual threshold of 0.5 it is at 66.6% accuracy on the unseen generators (T5). A threshold set from real holdout images only, with 5% of them called fake, lifts it to 81.2%, the best of our models (T5, F11). At a fixed 5% false-alarm rate it catches 68.2% of the fakes of unseen generators, against 55.9% for the linear probe (T5, F11). The CausalCLIP gains were not reproduced under our protocol (T2, F5). Heatmaps: only occlusion maps pass a deletion test against a random map and a center map; Grad-CAM and attention rollout do not (T6, F9). Limits to state in the abstract: the threshold result holds for ImageNet photos and for object-centred COCO photos of our subjects (4.5% to 7.5% called fake), but on 200 random COCO photos, mostly scenes, it calls 8% to 14% fake instead of 5% (T7, F12); phone photos were not tested. Under blur it fails for every model, and Model C's scores follow image size, which also accounts for about a fifth of its threshold gain on the four hardest generators (T9, F10, F11).

---

## 2. Introduction

**The problem.** A detector trained on one generator does well on that generator and poorly on others.
- Our ResNet-50 has 99.1% on SD v1.4 and 49.4% to 50.3% on ADM, GLIDE, VQDM and BigGAN. Table: T2, row A. Figure: `modelA_resnet50_accuracy_per_generator.png`. Finding: F2.
- The GenImage paper reports the same for its ResNet-50 trained on SD V1.4: 99.9% on SD V1.4, 52.0% to 61.9% on those four. Table: T2, row "ResNet-50, GenImage Table 3 (published)". Finding: F2.
- Ojha et al. describe the reason as a "sink" class: everything that does not look like the training fakes is called real. Finding: F2 (quote and place there).

**Why the file-format control matters.**
- Real GenImage images are JPEG files, fake ones PNG. Kuturin et al. warn that a detector then partly solves "guess the format". Finding: F1 (quote and page there).
- In our data, bringing both classes to the same format costs the linear probe 4.4 points of mean accuracy (82.3% -> 77.9%) and 15.4 points on BigGAN (71.9% -> 56.5%). Table: T1. Figures: `modelB_linear_probe_orig_no_jpeg_step_accuracy_per_generator.png` against `modelB_linear_probe_accuracy_per_generator.png`. Finding: F1.
- So numbers measured without such a control can be too high. The published rows we compare with mention no format control. Findings: F1, F4, F5.

---

## 3. Approach

### 3.1 The `jpeg` protocol and why we use it
- Every image, real and fake, in training and in testing, is re-encoded to JPEG quality 95 in memory before any model sees it. Source: `README.md` (feature variants), `src/data.py` (`reencode_jpeg`).
- Why: the part of the score that survives this step cannot come from the PNG-against-JPEG difference. Table: T1. Finding: F1.
- What it does not do: it equalises only the last encode. Real images are then compressed twice and fake ones once, so a format cue may remain. Finding: F1, caveats.
- `orig`, `res_only` and `jpeg_res` exist only for the comparison in K1. Table: T1.

### 3.2 The models and what each one tests
| Model | What it is | What it tests | Sources |
|---|---|---|---|
| A | ResNet-50 with ImageNet weights, all layers trained on the images | the classic CNN baseline | T2, F2 |
| B | one linear layer on the frozen CLIP ViT-L/14 embedding (UnivFD-style) | do frozen CLIP features carry over to other generators? | T2, F3, F4 |
| C | the same CLIP with LoRA (rank 8) in every block, plus a linear head | does it help to let CLIP adapt a little? | T2, T3, F8, F11 |
| D v1 | one learnable mask over the 768 CLIP dimensions, sparsity + HSIC loss (simplified CausalCLIP) | does filtering the features help? | T2, T4, F5 |
| D v2 | CausalCLIP as the paper describes it: per-image mask, adversary, consistency loss | can we reproduce the paper's gain? | T2, T4, F5 |
| B + aug, D v2 + aug | B and D v2 trained with blur + JPEG augmentation | does augmentation help? | T2, F6 |

### 3.3 The split and the selection rule
- Training: 18,000 real + 18,000 fake SD v1.4 images. Holdout: 2,000 + 2,000 more SD v1.4 images. Test: the val images of 8 generators, 1,000 + 1,000 each. The same split file is used by every model. Source: `README.md` (data split), `results/split_sdv14.csv`; `FINDINGS.md`, header.
- Rule: every choice (best epoch, early stopping, learning rate, the Model D setting, the thresholds) is made on the holdout only. The test generators are never used to choose anything. Source: `README.md`; T4 caption; T5 caption.
- For Model D the rule was fixed before the runs: among the settings within 0.5 points of the best holdout accuracy, the sparsest mask. Table: T4. Finding: F5.

### 3.4 The real-only threshold (`t_95`, `t_99`)
- Instead of 0.5, the threshold is set from the 2,000 real holdout images alone: `t_95` is the value that 95% of their logits stay below, `t_99` the same for 99%. Then 5% (1%) of real holdout images are called fake. Source: `src/thresholds.py`; T5 caption. Finding: F11.
- Fake images of the test generators are never used for it. Both thresholds were fixed before the test numbers were looked at, and both are reported. Table: T5. Finding: F11, caveats.
- For comparison only, T5 also gives the share of fakes caught at exactly 5% and 1% false alarms on each test set ("TPR at 5% FPR"). This is the fair comparison across models. Table: T5. Finding: F11.

### 3.5 Obstacles and how we solved them
a) **Getting the data.**
- The GenImage dataset is shared on Google Drive as multi-part zip archives, about 620 GB in total for the 8 generators.
- Problem: reading the shared files from Colab failed with "Input/output error" (errno 5), even when reading only the first bytes of one part. This is Google Drive's download limit on popular shared files.
- Fix: we copied every file server-side into our own Drive with the Drive API (`files.copy`). Nothing was downloaded. Each 3 GB part took about 1 second, and all files copied with no failures.
- On Colab, 7-Zip listed each archive and extracted only a random sample (seed 42): 20,000 + 20,000 training images and 1,000 + 1,000 val images from SD v1.4, and 1,000 + 1,000 val images from each of the other 7 generators. Every count was checked before saving.
- The sample (about 14.5 GB as 8 zips) was downloaded to the laptop, the counts were checked again after unzipping, and the 620 GB copy was then deleted from Drive.
- Of the 20,000 + 20,000 training images, 18,000 + 18,000 are used for training and 2,000 + 2,000 are the holdout (section 3.3).

Source: the Colab notebook `notebooks/GenImage_subset_builder_fixed.ipynb` (in the repo; it holds the sampling step: 7-Zip listing, seed 42, the sample sizes and the count check) and our run notes (the read error, the `files.copy` step, the sizes and times). (No table, figure or finding: this is a data step.)

b) **QuickGELU mismatch.** `open_clip` built ViT-L/14 with the standard GELU, but the OpenAI CLIP weights were trained with QuickGELU. The model runs anyway, so all CLIP features would have been silently wrong. We caught it in the log of a 2,000-image test chunk before the full extraction, and fixed it with `force_quick_gelu=True`. No wrong features were used for any result. Source: `EXPERIMENTS_LOG.md`, entry "QuickGELU fix in feature extraction". Lesson: read the log of a short test run before a long one.

c) **Under-trained probe.** At learning rate 1e-3 our PyTorch linear probe was behind a scikit-learn logistic regression on the same features (holdout 96.5% against 97.9% on `jpeg`). The cross-check showed it was under-training, not a bug. With 1e-2 the probe reaches 97.8% on the holdout, and its mean test accuracy goes from 76.8% to 77.9%. Source: `EXPERIMENTS_LOG.md`, entries "Linear probe on frozen CLIP ViT-L/14, orig vs jpeg features" and "Linear probe with a higher learning rate (1e-2)"; the cross-check table is in `RESULTS.md`. Related: the paper's learning rate of 1e-4 also under-trains Model D v2 (holdout 94.8%), F5 caveats.

d) **Scores saved too coarsely.** The saved test scores were probabilities rounded to 6 digits. For Model C the real images have scores around 0.0001, so the rounding removed most of the information the threshold analysis needs. We computed the logits again from the saved checkpoints and saved those. At the usual threshold they reproduce the accuracy in every run's `metrics.json` exactly. Source: `EXPERIMENTS_LOG.md`, entry "Threshold analysis"; `scripts/threshold_analysis.py`. Table: T5. Finding: F11.

e) **6 GB of GPU memory.** Without gradient checkpointing only batch size 8 fits for Model C; with it, batch size 64 fits. Source: `scripts/clip_lora.py` (docstring); `EXPERIMENTS_LOG.md`, entry "Model C". (Optional for the report.)

### 3.6 Heatmaps, the deletion test and the choice for the demo
- Three heatmap methods, as in the proposal: Grad-CAM (our own code), occlusion (a gray patch of 28 x 28 pixels moved over 225 positions) and attention rollout (CLIP models only). Every map is a grid of 16 x 16 cells. Source: `src/heatmaps.py`; T6 caption; F9.
- We do not show a heatmap before testing it. Deletion test after Kuturin et al.: delete the 10%, 20% and 30% of cells a map ranks highest and measure the drop of the fake logit, against two controls that never look at the model (a random map and a center map), on 800 fixed test images. Two fills, blur (main) and gray, and the fill is always reported, because the result depends on it. Table: T6. Finding: F9.
- A small sanity check after Adebayo et al.: Model C's head is re-initialised and the maps are made again. Table: T6 (part "Sanity check"). Finding: F9.
- **Design decision: the demo shows occlusion maps, not Grad-CAM.** Occlusion is the only method that passed the deletion test (K8). The proposal promises a heatmap in the demo without naming the method (pp. 1, 2 and 4 of the proposal PDF); it lists Grad-CAM first and names the pytorch-grad-cam library for it. Say in the report that the Grad-CAM heatmap was dropped for the demo because of the deletion-test result. Table: T6. Finding: F9, point 4.
- **Time target for the demo: about 2.3 s per image on an RTX 3060 laptop.** Decision (2026-12-11): the demo keeps the tested occlusion map (225 positions), and the time target for the demo is changed from the proposal's "under 2 seconds" (p. 4) to about 2.3 s per image on an RTX 3060 laptop. The 2.3 s is the measured cost of the occlusion map for a CLIP model in the heatmap run (30.9 minutes for 800 images); it has not been measured in the demo itself, which is not built yet. A coarser, faster map is not used unless it passes the deletion test. Say in the report that the proposal's 2-second target was changed for this reason. Source: `EXPERIMENTS_LOG.md`, entry "Heatmaps and their deletion test"; F9, point 4.
- **The demo as built (measured on 2026-12-19).** The web app is built and shows the tested occlusion map (225 positions) for Model C. Measured in the app on the RTX 3060 laptop: a heatmap takes 2.4 s to 2.5 s per image, so the "about 2.3 s" target holds to within 0.2 s (the extra time is the request itself and reading the image). A prediction takes about 0.4 s when the app was idle before (0.09 s when requests follow each other). Without a GPU the same heatmap takes about 129 s. The app gives the same logits as the saved runs (at most 0.1 logit apart; test in `app/backend/tests/`). Figures: `results/figures_report/app/` (four screenshots, 1920 x 1080). Table: T6 (why occlusion). Finding: F9, point 4. Source of the times: `EXPERIMENTS_LOG.md`, entry "Web app: frontend and backend connected"; README, "Run the app".

---

## 4. Experiments and results

### K1. File format, not resolution, explains the drop on the low-resolution generators
- The JPEG step costs 4.4 points of mean accuracy at original sizes (`orig` 82.3% -> `jpeg` 77.9%) and 3.8 when all images are 256 px (`res_only` 81.3% -> `jpeg_res` 77.5%). Making the resolution equal costs 1.0 point or less.
- BigGAN (128 px): 71.9% -> 56.5% with the JPEG step; with the resize alone 71.9% -> 69.8%.
- What we cannot say: whether the lost part was the format cue or fine generator traces that JPEG removes. One operation removes both.
- Table: T1. Figures: `modelB_linear_probe_orig_no_jpeg_step_accuracy_per_generator.png`, `modelB_linear_probe_accuracy_per_generator.png`. Finding: F1 (verdict: partly confirmed).

### K2. A CNN trained on SD v1.4 fails on other generators; frozen CLIP carries over better
- Model A: mean accuracy 70.0%, unseen (7) 65.8%. It gets 98.6% to 98.9% of real images right everywhere and detects 0.0% to 1.7% of the fakes of ADM, GLIDE, VQDM and BigGAN. Table: T2 (accuracy), T5 (unseen mean). Figure: `modelA_resnet50_accuracy_per_generator.png`. Finding: F2 (confirmed).
- Model B: mean accuracy 77.9%, unseen (7) 75.1%; mean AP 88.4% against 73.4% for A. Table: T2, T3, T5. Figure: `modelB_linear_probe_accuracy_per_generator.png`. Finding: F3 (confirmed in direction).
- Our ResNet-50 (70.0%) is close to the published GenImage ResNet-50 (72.1%, GenImage Table 3, p. 6). This supports our pipeline. State the differences: we use the JPEG step, 36,000 training images and ImageNet weights; GenImage says it trains from scratch. Two generators differ by more than noise (Midjourney 66.2% against 54.9%, GLIDE 50.3% against 61.9%). Table: T2 (both rows). Finding: F2, caveats.
- "Better" is not "good": Model B is still at 56.5% on VQDM and BigGAN. Table: T2. Finding: F3, caveats.

### K3. Our UnivFD-style baseline against the published UnivFD numbers
- On the 7 generators both report: accuracy 80.9% (ours) against 71.0% (published); AP 90.2% against 87.0%. Table: T2, T3 (column "mean w/o biggan"). Figure: none yet. Finding: F4 (partly confirmed).
- Setup differences to state: the published row is a baseline inside the CausalCLIP paper, trained on 32,000 generated SD v1.4 images, with no JPEG step mentioned; how that baseline was trained is not in the paper. Finding: F4.
- The AP values are close, the accuracy values are not. Hypothesis in F4: the threshold or the training of the published linear layer. Not tested.

### K4. The gains of CausalCLIP were not reproduced under our protocol
- Mean accuracy: D v1 77.5%, D v2 77.6%, D v2 + aug 77.1%; the linear probe 77.9%. On the 7 generators of the published row we have 79.4% to 80.8%; the paper reports 91.0%. Table: T2. Finding: F5 (not reproduced).
- 18 settings for D v1, 15 for D v2, 6 for D v2 + aug; the main-table rows were chosen on the holdout only. Table: T4. Figures: `modelDv1_simplified_mask_accuracy_per_generator.png`, `modelDv2_causalclip_accuracy_per_generator.png`.
- Hypotheses (none tested on its own; say so): (1) our format control, which the paper does not mention; (2) in our runs the adversary still read the label from the "non-causal" part, with 72% to 99% holdout accuracy in all but one run; (3) the mask shrank to about 1% of the dimensions with holdout accuracy still at 98%, so SD v1.4 alone may be too easy; (4) parts of the method are not specified in the paper (loss weights, temperature, augmentation, the "Feature Add" block). Finding: F5; `EXPERIMENTS_LOG.md`, entry "Why we could not reproduce CausalCLIP".

### K5. Augmentation did not help and hurt GLIDE
- Blur + JPEG augmentation (the recipe of Wang et al.; our choice, not from the CausalCLIP paper) changes the mean accuracy by -1.4 points for B (77.9% -> 76.5%) and -0.5 for D v2 (77.6% -> 77.1%). Both are inside the noise.
- GLIDE loses about 11 points for both: B 79.9% -> 69.2%, D v2 75.6% -> 64.9%.
- Hypothesis, not tested: blur teaches the model to ignore fine detail that GLIDE's traces sit in. Wang et al. report an exception of this kind for a super-resolution model.
- Table: T2, T3. Figures: `modelB_linear_probe_aug_accuracy_per_generator.png`, `modelDv2_causalclip_aug_accuracy_per_generator.png`. Finding: F6 (partly confirmed).

### K6. Model C ranks fakes best but fails at the 0.5 threshold
- Best AP of all models: 92.0% over 8 generators (B 88.4%), 90.9% on the unseen 7 (B 86.8%). Table: T3. Finding: F8.
- Accuracy at 0.5: 70.7% over 8 generators, 66.6% on the unseen 7 (B 77.9% and 75.1%). It is at 50.0% to 50.6% on ADM, GLIDE, VQDM and BigGAN. Table: T2, T5. Figure: `modelC_clip_lora_accuracy_per_generator.png`. Finding: F8 (partly confirmed).
- Reason: the scores are extreme. Real images and fakes of unseen generators all sit far below 0.5, but the fakes still a little above the real ones. Finding: F8, F11 (explanation).
- Longer training did not hurt the other generators in the two epochs we measured (analysis only, never used to choose). Figures: `modelC_clip_lora_test_per_epoch.png`, `modelC_clip_lora_test_per_epoch_ap.png`. Finding: F8.

### K7. Headline result: a threshold set from real images only recovers Model C
- With `t_95` Model C goes from 66.6% to 81.2% accuracy on the 7 unseen generators, the best of all models (B: 75.1% -> 77.3%). Over all 8 generators: 70.7% -> 83.3%. Table: T5 (parts "Accuracy at the usual threshold 0.5" and "Accuracy at t_95"). Figure: none yet. Finding: F11 (partly confirmed).
- Per generator for Model C: Midjourney 65.5% -> 93.8%, GLIDE 50.3% -> 81.7%, BigGAN 50.0% -> 81.0%. Not recovered: ADM 54.2%, VQDM 62.4%. Table: T5. Finding: F11.
- The gain is not just extra false alarms. At exactly 5% false alarms on every test set ("TPR at 5% FPR"), Model C catches 68.2% of the fakes of the unseen generators and Model B 55.9%. This is the fair comparison across models, because `t_95` does not carry over equally: it calls 3.8% to 5.1% of the real test images fake for Model C but 5.5% to 8.8% for the models on frozen features. Table: T5 (parts "FPR that t_95 gives" and "TPR at 5% FPR"). Finding: F11.
- Three points to state explicitly:
  1. The ResNet-50 does not recover with the same kind of threshold (65.8% -> 66.8%). This agrees with Ojha et al.: the failure of a trained CNN is not only a threshold problem. Table: T5. Finding: F11 (quote and page there), F2.
  2. The papers we read that discuss thresholds (Ojha et al., Wang et al.) calibrate with fake test images. A real-only threshold was **not found in the papers we read**. Do not write "novel". Finding: F11, point 2.
  3. Main limit: it works because all real images (holdout and test) are ImageNet photos through the same JPEG step. With real photos from another source the 5% false-alarm rate may not hold. Check (K10): on 200 random COCO photos, mostly scenes, it does not hold (8% to 14% called fake at `t_95`); on 200 object-centred COCO photos of our subjects, same source and size, it does (4.5% to 7.5%, intervals include 5%). So it carries over to another web source when the content is like the holdout's, not when the content changes. Phone photos were not tested (replaced for lack of time). Under blur of the test images, `t_95` calls 11% to 35% of the real photos fake (K12). Finding: F11, caveats; F12; F10.
- Size note (size test, K12): part of the gain rests on the GenImage size gap (real photos about 375 px, ADM, GLIDE and VQDM fakes 256 px, BigGAN 128 px). With the real photos resized to the fakes' size, Model C on these four falls from 69.8% to 65.5% at `t_95`, with 13% of real photos called fake instead of 5%. That is about a fifth of the gain over 0.5 (4.3 of 19.6 points); most of it stays (GLIDE 78.8%). State this next to the headline. Table: T9 (size-test parts). Finding: F11, point 4; F10.
- Other limits to keep: `t_95` costs about 2 points where Model C was already right (SD v1.4, SD v1.5, Wukong); at `t_99` the gain is much smaller (72.9%); one run, one seed. Table: T5. Finding: F11, caveats.

### K8. Heatmaps: only occlusion passes the deletion test, and even it explains little
Setup for every point here: 800 test images (50 fake + 50 real per generator, seed 42), maps of 16 x 16 cells, the 10%, 20% and 30% of cells a map ranks highest are deleted, and the drop of the fake logit is compared with a random map and a center map. Main test: deleted cells replaced by blur, on the fakes each model detects at `t_95`. Numbers are advantages over the best control in logits, with 95% intervals. Table: T6 (caption and part "Detected fakes, ... blurred copy"). Finding: F9 (partly confirmed).
- Occlusion beats the best control for Model A (+1.50 [+1.19, +1.83]) and Model C (+0.86 [+0.70, +1.02]). For Model B it does not on the detected fakes (+0.10 [-0.08, +0.28]); it does on all fakes (+0.33 [+0.17, +0.48]). Table: T6 (parts "Detected fakes" and "All fakes", blur). Figures: `modelA_resnet50_heatmap_deletion.png`, `modelB_linear_probe_heatmap_deletion.png`, `modelC_clip_lora_heatmap_deletion.png`. Finding: F9.
- Grad-CAM beats no control in the main test (A -0.77, B -0.09, C -0.05). Attention rollout is below the random map for both CLIP models (B -0.49, C -0.32) and beats the best control in none of the eight deletion parts of T6. Table: T6. Finding: F9.
- This agrees with Kuturin et al. 2026 on three points, with the blur fill that they also use: perturbation leads, Grad-CAM shows no advantage, and the center map is worse than the random map on generated images (Model A -2.52, Model B -1.40; not Model C, +0.17 [-0.02, +0.37]). It differs on one: their attention rollout has a positive advantage, ours has none. Table: T6. Finding: F9 (places in the paper there).
- The result depends on the fill, as Kuturin et al. warn. With gray instead of blur, Grad-CAM beats the best control for Model A (+1.19 [+0.95, +1.43]) and Model C (+0.18 [+0.09, +0.27]). Gray favours occlusion, because the occlusion maps are made with a gray patch. Table: T6 (part "Detected fakes, ... gray"). Finding: F9.
- Attention rollout does not explain the detector. Its maps are the same for Model B and Model C (rank correlation 1.00, lowest 0.99) and do not change when Model C's head is replaced by a random one (1.00; Grad-CAM -0.04, occlusion -0.28; sanity check after Adebayo et al. 2018, 50 images). Rollout never uses the head. Table: T6 (parts "Agreement between two maps" and "Sanity check"). Finding: F9.
- On the fakes of SD v1.4, SD v1.5 and Wukong no map of Model B or C beats the random map (C occlusion +0.11 [-0.06, +0.29]); on the other five generators occlusion beats the best control for every model (A +2.37, B +0.46, C +0.79). Hypothesis, not tested: the traces of the SD-like generators are spread over the whole image. Table: T6 (the two parts split by generator). Finding: F9.
- Even occlusion explains little. Deleting the 30% of cells it ranks highest flips 14.5% (A), 14.2% (B) and 9.8% (C) of the detected fakes to "real". The detected fakes lie far above the threshold (median distance 14.1, 4.9 and 12.8 logits). Table: T6 (parts "Detected fakes", blur, and "how far their logit is above t_95"). Finding: F9.
- Flat Grad-CAM maps, to state as expected behaviour: for Model A 311 of 800 Grad-CAM maps are zero everywhere (none of the 186 detected fakes). Grad-CAM keeps only positive evidence for "fake"; when the model is sure an image is real there usually is none. All flat maps have a logit below `t_95` (highest -5.78, `t_95` = -4.10). Table: T6 (part "Flat maps"). Finding: F9.
- Five points to state explicitly:
  1. Occlusion is the only map that passes the deletion test; it beats the best control for Models A and C. Table: T6 (part "Detected fakes", blur). Finding: F9.
  2. Grad-CAM and attention rollout fail the test. Rollout gives the same map for Models B and C (rank correlation 1.00) although the two models decide differently (in the sample B detects 19 BigGAN fakes and C 40). So rollout shows where CLIP's attention goes, not what the detector bases its decision on. The sanity check after Adebayo et al. confirms it: re-initialising Model C's head leaves the rollout map unchanged (correlation 1.00). Table: T6 (parts "Agreement between two maps", "Sanity check", "Detected fakes in the sample"). Finding: F9.
  3. Even occlusion explains only part of the decision: deleting the 30% of cells it ranks highest flips only about 10% to 15% of the detected fakes (14.5% A, 14.2% B, 9.8% C). On SD v1.4, SD v1.5 and Wukong no map of B or C beats the random map. Hypothesis, not tested: the traces are spread over the whole image, not in one region. Table: T6 (part "Detected fakes", blur, and the two parts split by generator). Finding: F9.
  4. Design decision for the demo: the demo shows occlusion maps, not Grad-CAM. State in the report that this choice comes from the deletion test, and that the Grad-CAM heatmap was dropped because of it (section 3.6). Table: T6. Finding: F9, point 4.
  5. The fill matters: with the gray fill Grad-CAM beats the controls for Models A and C, with blur it does not. Any heatmap evaluation must report which fill it used, as Kuturin et al. warn. Table: T6 (parts "Detected fakes", blur and gray). Finding: F9 (place in the paper there).
- Limits to keep: two artificial fills; the detected fakes are mostly from the three SD-like generators; one Grad-CAM variant for CLIP; the deletion test does not prove an explanation is right. Finding: F9, caveats.

### K9. Model B needs little SD v1.4 data, but more data still helps the unseen generators
Setup: Model B retrained on 1,000 to 18,000 images per class of the SD v1.4 training split, seeds 42, 43, 44, all else unchanged; `t_95` from each run's own real holdout images. Numbers are means of the 3 seeds. Table: T10. Figure: `E4_data_size.png`. Finding: F14. Write-up: `docs/experiments/E_data_size.md`.
- 1,000 images per class already give 95.2% on the holdout; 18,000 give 97.7%. Table: T10. Finding: F14.
- On the 7 unseen generators, more data helps: accuracy at `t_95` 71.9% -> 77.0%, AP 79.8% -> 86.3%, TPR at 5% FPR 46.6% -> 55.4%. Most of the gain is on VQDM, BigGAN and GLIDE (AP on VQDM +14.3, BigGAN +16.4 points). It levels off from about 10,000 images per class. Table: T10. Finding: F14.
- Accuracy at 0.5 hides the gain: flat at about 75% from 5,000 on. Reason: with more data the real holdout logits move down and `t_95` with them (+0.21 -> -0.86), while 0.5 stays fixed and becomes stricter. Same effect as K7, milder. Table: T10. Finding: F14 (explanation).
- Points to state explicitly:
  1. We expected more SD v1.4 data to make the probe more specific to SD v1.4. It did the opposite: the unseen generators gained at least as much as the holdout (hypothesis not supported, logged before the run). Finding: F14, verdict.
  2. A study of training size was not found in the papers we read; no claim of agreement or disagreement. Finding: F14, point 2.
  3. The seed spread is at most 1.5 points; differences under about 1 point between sizes should not be read. Finding: F14, caveats.
- Limits to keep: one model on frozen features, one training generator; 3 seeds; `t_95` calls 6.6% to 7.1% of real test images fake at every size. Finding: F14, caveats.

### K10. Extra test: ChatGPT and Gemini images against COCO photos; the real-only threshold carries over to object-centred photos, not to scenes
Setup: 50 ChatGPT and 50 Gemini images made by us. Real images: 200 random COCO val2017 photos (seed 42, mostly scenes) and 200 object-centred COCO val2017 photos of the subjects of our fakes (largest annotated object of a mapped category, at least 25% of the photo; `scripts/sample_coco_object.py`). The object-centred set replaces the planned phone photos, which there was no time to collect. Every image turned upright, then the `jpeg` protocol; the seven main-table checkpoints; thresholds from the real ImageNet holdout only. Rates with 95% Wilson intervals. Table: T7. Figure: `E1_extra_test.png`. Finding: F12. Write-up: `docs/experiments/E_extra_test.md`.
- `t_95` calls 8% (A) to 14% (D v2) of the COCO photos fake instead of 5%; for six of seven models the whole 95% interval is above 5%. On the ImageNet test photos it was 3.4% to 8.8%. Table: T7. Finding: F12.
- On the object-centred COCO photos `t_95` calls 4.5% (D v2 + aug) to 7.5% (C) fake, and every interval includes 5%. Both COCO sets have the same source and size (640 x 480), so the extra false alarms on random COCO come from the scenes. Table: T7. Finding: F12, F11 point 3.
- The CLIP models catch 92% to 100% of both tools at `t_95` and 78% to 98% at exactly 5% false alarms on random COCO (90% to 100% against object-centred COCO); Model A 76% to 78% and 62% to 64%. AP: CLIP models 86 to 96, Model A 75 to 82 (random: 20). Table: T7. Finding: F12.
- Model C again: 18% and 20% caught at 0.5, 100% at `t_95` (same pattern as K6 and K7). Table: T7. Finding: F12.
- Points to state explicitly:
  1. Say that the phone photos were replaced by object-centred COCO photos, and why (no time). COCO photos are web photos like ImageNet, so this is a milder test than phone photos would have been; phone photos were not tested. Finding: F12.
  2. The threshold result is now more specific: `t_95` fails on COCO scenes (8% to 14%) but not on object-centred COCO photos of the same kinds of subjects (4.5% to 7.5%, intervals include 5%). We expected it to fail on both (hypotheses O1, O2 wrong). With 200 photos, rates up to about 8% to 12% are not ruled out. Finding: F12, verdict.
  3. The fakes (one centred subject, often studio style) differ from COCO scenes in content and style. Against object-centred COCO photos and against 200 object-centred ImageNet photos the fakes are caught as often or more often (CLIP models), so scene content does not explain the result. Style is not controlled. Do not write "the models detect ChatGPT and Gemini images"; write "the models separate our 100 ChatGPT and Gemini images from 200 random COCO photos, 200 object-centred COCO photos and 200 ImageNet photos". Table: T7. Finding: F12, caveats.
  4. We expected these tools to be hard (at most 80% caught). They were not; the scene content of COCO does not explain it (content control), the style of the fakes may explain part of it. Finding: F12, verdict.
- Limits to keep: 50 images per tool, 200 photos per real set; only 32 of 50 subjects have a COCO category, and the largest object often shares the frame; size difference (COCO shorter side 428 px, fakes 1024 to 1752 px) not closed by the size-matched control; not all fakes follow the prompt list of the guide. Finding: F12, caveats.

### K11. Error analysis: the models miss the same fakes but raise different false alarms
Setup: Models A, B and C at their own `t_95`. 2a: the extra test (ChatGPT, Gemini, COCO photos). 2b: the GenImage test images that all three get wrong. Tags on two 60-row samples, proposed by a vision-language model in a separate session that saw only the images and their row numbers (blind to the group); 10 rows per sample checked by eye, none corrected. Contact sheets, occlusion maps of Model C. Table: T8. Finding: F13. Write-up: `docs/experiments/E_error_analysis.md`.
- 1,689 GenImage fakes are missed by all three, 73% of Model C's misses (BigGAN 90%, VQDM 83%, ADM 73%); 90% of them come from ADM, VQDM and BigGAN. Table: T8. Finding: F13.
- Only 27 of the 8,000 real test photos are called fake by all three (each model alone: 352 to 542). On COCO, 3 of Model C's 23 false alarms are shared. Table: T8. Finding: F13.
- Of Model C's 23 false alarms on random COCO, 15 are black-and-white or visibly edited photos, against 1 of 37 other tagged COCO photos (p = 1e-7). Re-weighted: 76% of such photos are called fake (95% CI 45-92), 4% of the others (1-16), 11.5% overall. Table: T8, part c. Finding: F13.
- Points to state explicitly:
  1. The hard generators are hard for every model, not for one: the failure is in where the fakes lie, not in one model's threshold (agrees with F7, F11). Finding: F13.
  2. False alarms depend on the model. Combining models might lower them; not tested, and such a rule would have to be chosen on the holdout. Finding: F13.
  3. Black-and-white and edited photos are a clear weak spot of Model C on COCO. The pattern was first seen by eye in the same photos, then confirmed with blind tags; it was not tested on new photos. Finding: F13, caveats.
  4. On GenImage the same direction shows among the real photos all three models call fake (8 of 15 black-and-white or edited, against 3 of 15 comparison photos, p = 0.13), but it is not significant. No tag separates the fakes all three miss (`smooth_or_low_detail` 9 of 15 against 6 of 15). Do not claim a pattern for 2b. Table: T8, part d. Finding: F13.
  5. The 2a hypothesis on text, screenshots and night photos is not shown: 17% for the 8 photos with these tags, 95% CI 3-58%. Finding: F13, verdict.
- Limits to keep: one tagger (a vision-language model; 20 of its 120 rows checked by eye, none corrected); in 2b the image size can hint at the generator and so at the group, and `smooth_or_low_detail` may partly describe low resolution; only 60 rows per part are tagged (seed-42 samples, re-weighted), shuffled so that the tagging is blind to the group (error or comparison); most tags were chosen after looking at the errors, so their rates are exploratory; 2a has no misses; its tagging sample holds only random COCO photos (the object-centred COCO false alarms are listed, not tagged). Finding: F13, caveats.

### K12. Robustness: blur breaks Model B and the threshold; Model C gains for the wrong reason
Setup: Models A, B and C on all 16,000 GenImage test images under 8 conditions (clean, JPEG 90/75/50, halved size, blur sigma 1 and 2, WhatsApp-like), the change made before the `jpeg` protocol, `t_95` from the clean holdout kept fixed. Numbers are means over the 7 unseen generators. Table: T9. Figure: `E3_robustness.png`. Finding: F10. Write-up: `docs/experiments/E_robustness.md`.
- Model B loses the most: JPEG 50 77.3% -> 69.5% at `t_95`, blur sigma 2 -> 62.6%. Under blur a third of the real photos cross `t_95` (FPR 34% to 35%) and AP falls from 86.8 to 68.6, so a new threshold would not fix it. Table: T9. Finding: F10.
- Model A hardly moves (at most 3.1 points), but it was at chance on ADM, GLIDE, VQDM and BigGAN to begin with. Table: T9. Finding: F10.
- Model C gains: JPEG 50 81.2% -> 91.9% (ADM 54.2% -> 75.5%, VQDM 62.4% -> 93.0%), with FPR still 5.2% and AP 90.9 -> 97.1. Under blur its gain at `t_95` comes with 16% to 33% false alarms. Table: T9. Finding: F10.
- Points to state explicitly:
  1. Model C's gain is not robustness. Its scores follow image size: halving the 1024 px Midjourney fakes to the 512 px of the training fakes turns most of them to "fake", halving the 512 px SD fakes turns most of them to "real" at 0.5, and JPEG 50 raises its false alarms only on small real photos (4.3% -> 17.2% for a shorter side under 300 px). The 256 px fakes of ADM, GLIDE and VQDM against 375 px real photos are a size gap in GenImage that JPEG 50 lets C use. Finding: F10, points 3 and 5.
  2. A direct size test confirms it (Models B and C; arm R: real photos resized to each generator's fake size; arm F: fakes resized to 375 px; hypotheses logged before the run):
     - Real photos at 512 px, the size of C's training fakes, are called fake 44% of the time (5% at their own size). SD v1.4 fakes reduced to 375 px are caught 57% of the time (100% at their own size). Unseen mean at `t_95`: arm R 81.2% -> 71.4%, arm F 81.2% -> 63.4%.
     - With the ADM, GLIDE and VQDM fakes at 375 px, the JPEG 50 gain is gone (TPR change −5.0 points instead of +43.5).
     - Model B reacts too, about a third as much (mean FPR change 6.7 against 22.1 points; 20% false alarms at 512 px).
     - Table: T9 (size-test parts). Finding: F10, point 3.
  3. The size test also touches K7: about a fifth of Model C's `t_95` gain on ADM, GLIDE, VQDM and BigGAN rests on size (see the size note in K7). Finding: F11, point 4.
  4. Blur makes real photos look fake to all three models (FPR at `t_95` 11% to 35%). A threshold set on clean images does not carry over to blurred ones, which adds to the COCO result of K10. Finding: F10.
  5. The papers (DeeCLIP p. 10 to 11, CausalCLIP p. 7) report that detectors lose accuracy under JPEG and blur. That holds for B, not for C. Finding: F10, point 2.
- Limits to keep: only A, B and C (the augmented models were not tested); one strength per change; every changed image is compressed again at JPEG 95; the size test cannot fully separate size from the traces of the resize itself (one method, bicubic). Finding: F10, caveats.

### Placeholders (not tested yet)
- **Phone photos** as the real images of the extra test: dropped on 2026-12-20 for lack of time and replaced by 200 object-centred COCO photos of the subjects of our fakes (K10, F12).

---

## 5. Qualitative results (figures to make)

List of figures for the report. Only the heatmap figures exist so far:
- Success and failure cases per generator: for each of the 8 generators, a few fake images that Model C catches at `t_95` and a few it misses, and real images it wrongly calls fake. Source data: `runs/20261211-0714_cliplora_jpeg/logits/`.
- The same for Model B, on the same images, to show where the two disagree.
- Made: heatmap examples, input image + the maps (Grad-CAM, occlusion, attention rollout), one detected fake per generator and two real photos, picked by a fixed rule: `modelA_resnet50_heatmap_examples.png`, `modelB_linear_probe_heatmap_examples.png`, `modelC_clip_lora_heatmap_examples.png`. Deletion curves: the three `*_heatmap_deletion.png`. Finding: F9. To say in the text: the rollout rows of B and C look alike (T6, rank correlation 1.00), and the examples illustrate, they are not the evidence.
- A figure for K7: accuracy at 0.5 against accuracy at `t_95` per generator for Models A, B and C (numbers from T5), and the logits of real and fake images for Model C with both thresholds drawn in.
- Already made: accuracy per generator for every model, loss curves for A and C, test accuracy and AP after every epoch for C (`figures_report/INDEX.md`).
- Made: `E4_data_size.png` (K9: accuracy and AP against training size, error bars over 3 seeds) and `E1_extra_test.png` (K10: false alarms on random COCO, object-centred COCO and ImageNet photos, and fakes caught per tool at `t_95`, with Wilson intervals).
- Made with Experiment 2 (K11): contact sheets of the GenImage images all three models get wrong, per generator and class, with comparison samples (`results/error_analysis/genimage/sheets/`), and occlusion maps of Model C for one shared miss and one shared false alarm per generator (`results/error_analysis/genimage/heatmaps_*.png`). For the report: pick one sheet of shared misses (for example BigGAN or VQDM) and the false-alarm maps, and say that the examples illustrate and the counts are in T8.
- Made with Experiment 3 (K12): `E3_robustness.png`, mean accuracy at `t_95` over the 7 unseen generators for each condition and model. For the report it needs a second panel or a sentence on FPR, because Model C's line rises for a reason that the figure does not show (K12, point 1).
- Extra test: Model C misses no fake, so there is no figure of misses. The 23 random-COCO and 15 object-centred-COCO false alarms of Model C, and the maps of the 10 farthest from `t_95`, are in `extra_test/Real_private/` (not committed). For the report, a figure of a few typical fakes next to typical COCO and ImageNet photos would show the content and style difference (K10, point 2); only COCO and ImageNet photos may go into it (the object-centred COCO set is a good source: same subjects as the fakes).

---

## 6. Conclusion and future work (draft points)

- A detector trained on one generator learns that generator. The fine-tuned CNN shows it most clearly (K2). Frozen CLIP features carry over better but are far from solved: ADM, VQDM and BigGAN stay near 50% to 60% for every model at 0.5 (T2, F7).
- Control the file format before believing a number. In our data it was worth 4.4 points on the mean and 15 on one generator (K1).
- We could not reproduce the CausalCLIP gain under our protocol, and we can only offer hypotheses for why (K4).
- Accuracy at 0.5 hid the best model. Model C ranks best, and a threshold from real images alone makes that usable: 81.2% on unseen generators (K6, K7). Report AP or TPR at a fixed FPR next to accuracy.
- Heatmaps should be tested before they are shown as explanations. In our test only occlusion beat a random map, and Grad-CAM and attention rollout did not (K8).
- Attention rollout shows where CLIP looks, not why the detector decides: its map is the same for Models B and C and for a random head (K8, point 2).
- Even the map that passes explains only part of the decision: deleting the top 30% flips about 10% to 15% of the detected fakes, and on the SD-like generators no map of B or C beats a random one (K8, point 3).
- Because of this result the demo shows occlusion maps and not Grad-CAM (section 3.6; K8, point 4).
- A heatmap evaluation must report its fill: with gray Grad-CAM passes for Models A and C, with blur it does not (K8, point 5).
- Even then two generators stay hard: with `t_95`, Model C is at 54.2% on ADM and 62.4% on VQDM (T5, F11).
- Under everyday image changes, the linear probe loses the most and blur breaks the real-only threshold for every model. Model C even gains under strong JPEG, but its scores follow image size, which we read as a dataset cue, not robustness. A direct size test confirms it, and shows that about a fifth of Model C's threshold gain on ADM, GLIDE, VQDM and BigGAN rests on the same cue (K12, K7).
- The real-only threshold carries over to photos of the same kind of content from another web source (object-centred COCO: 4.5% to 7.5% called fake), but not to everyday scenes (8% to 14%). The content of the real photos matters more than their source (K10).
- The three models miss the same fakes on the hard generators but raise different false alarms. On COCO, Model C's false alarms are mostly black-and-white or edited photos (15 of its 23), so such photos are a known weak spot of the threshold (K11).
- Future work:
  - build a test set where real photos and fakes have the same size distribution, and train with random resizing, to remove the size cue that the size test found (K12, F10);
  - test the augmented models (B + aug, D v2 + aug) under the same changes (F10, caveats);
  - test the real-only threshold on phone photos (dropped for lack of time; on COCO scenes it fails, on object-centred COCO photos it holds, K10), and control the studio style of the fakes (K10, point 3);
  - repeat the deletion test with other fills and patch sizes, and with a Grad-CAM variant made for vision transformers (F9, caveats);
  - a coarser, faster occlusion map for the demo, to be used only if it passes the same deletion test (section 3.6);
  - check the leftover format cue with a random pixel shift before the JPEG step, as Kuturin et al. suggest (F1, caveats);
  - more seeds, and tuning of Model C's learning rates (F8, caveats);
  - train with blur only and with JPEG only to explain the GLIDE drop (F6);
  - a longer Model C run to see whether more training hurts the other generators (F8, caveats).

---

## 7. Parameters and how we set them

Each value is in the `config.yaml` of the run named in T2's notes in `RESULTS.md`; the Model D values are also in T4.

| Parameter | Value | How it was set | Source |
|---|---|---|---|
| JPEG quality of the protocol | 95 | fixed at the start; not tuned | `src/config.py`; F1 |
| Seed | 42 everywhere; one run per model | fixed | `README.md` |
| Model A learning rate | 1e-4, AdamW, weight decay 0.01, cosine schedule | from the plan; not tuned | `EXPERIMENTS_LOG.md`, entry "Model A" |
| Model A epochs | at most 10, patience 3; best epoch 9 | early stopping on holdout accuracy | same entry; F2 |
| Model A batch size | 64 | 128 does not fit in 6 GB | same entry |
| Model B learning rate | 1e-2, Adam | 1e-3 under-trained (holdout 96.5% against 97.9% for scikit-learn); 1e-2 gives 97.8% | `EXPERIMENTS_LOG.md`, entry "Linear probe with a higher learning rate" |
| Model B epochs | at most 100, patience 10, batch size 256 | early stopping on holdout accuracy | `scripts/linear_probe.py` defaults |
| Model C LoRA | rank 8, alpha 16, query and value projections of all 24 blocks | from the plan; rank not tuned | `EXPERIMENTS_LOG.md`, entry "Model C"; F8 |
| Model C learning rates | 1e-4 for LoRA (weight decay 0.01), 1e-2 for the head | 1e-2 is Model B's value; neither was tuned | same entry; F8, caveats |
| Model C epochs | at most 5; holdout check 4 times per epoch; patience 4 checks; best at 1.25 epochs, stopped at 2.25 | early stopping on holdout accuracy | same entry; F8 |
| Model C batch size | 64, half precision, gradient checkpointing | to fit in 6 GB | `scripts/clip_lora.py` |
| Model D v1 | sparsity weight 0.1, HSIC weight 0, learning rate 1e-2 | 18 settings of the two weights; holdout-only rule (sparsest mask within 0.5 points of the best holdout accuracy); the learning rate is the script's default, not tuned | T4; `scripts/causal_mask.py`; F5 |
| Model D v2 | learning rate 1e-2, alpha 1, beta 1, sparsity weight 1, HSIC weight 1, temperature 0.5, drop probability 0.1 | the paper gives only lr 1e-4, which under-trains here (holdout 94.8%); 15 settings; the same holdout-only rule | T4; F5 |
| Model D v2 + aug | as D v2 but alpha 0.1 and sparsity weight 0.1 | the D v2 setting did not train with augmentation (holdout 79.6%); same rule over 6 settings | T4; F5, caveats |
| Augmentation | blur with probability 0.5 (sigma 0 to 3), then JPEG with probability 0.5 (quality 30 to 100); one augmented copy | recipe of Wang et al.; our choice | `README.md`; F6 |
| Usual threshold | score 0.5 (logit 0) | the default of every main table | T2 caption |
| `t_95`, `t_99` | 95th and 99th percentile of the logits of the 2,000 real holdout images. Model C: -7.59 and -6.37; Model B: -0.87 and 1.91; Model A: -4.10 and 0.52 | fixed before the test numbers were looked at; real holdout images only | T5 (part "Thresholds"); F11 |
| Heatmap sample | 50 fake + 50 real test images per generator, 800 in total, seed 42 | chosen in the plan to keep the run near 80 minutes; drawn once, not picked by hand | `results/heatmap_sample.csv`; T6 caption; F9 |
| Heatmap grid | 16 x 16 cells of 14 x 14 pixels | the patch grid of CLIP ViT-L/14; the ResNet's 7 x 7 Grad-CAM map is enlarged to it | `src/heatmaps.py`; T6 caption |
| Occlusion | gray patch of 28 x 28 pixels at 15 x 15 = 225 positions | chosen in the plan (cost: 225 forward passes per image); not tuned | `src/heatmaps.py`; F9 |
| Time target of the demo | about 2.3 s per image on an RTX 3060 laptop (proposal: under 2 seconds) | changed on 2026-12-11: the cost of the only map that passed the deletion test (225 forward passes, CLIP model); a coarser map is not used unless it passes the test | section 3.6; `EXPERIMENTS_LOG.md`, entry "Heatmaps and their deletion test"; F9, point 4 |
| Deletion test | 10%, 20%, 30% of the cells; fill = blur (Gaussian, kernel 31, sigma 8; main) and gray (second); controls = random map and center map | shares from the proposal; blur as the main fill and both controls after Kuturin et al.; blur strength our choice, not tuned | `src/heatmaps.py`; T6 caption; F9 |
| Intervals of the deletion test | 95% bootstrap over the images, 2,000 resamples, seed 42 | as in Kuturin et al. (2,000 resamples) | `src/heatmaps.py`; F9 |
| Sanity check | Model C, linear head re-initialised (seed 42), 50 images, Spearman rank correlation | a small form of the test of Adebayo et al.; size chosen to stay under 5 minutes | T6 (part "Sanity check"); F9 |
