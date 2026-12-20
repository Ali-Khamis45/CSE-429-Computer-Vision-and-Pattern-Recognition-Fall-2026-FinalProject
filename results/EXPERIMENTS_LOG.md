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

## 2026-12-10: Decision: `jpeg` is the main protocol

- **What:** from now on every model (ResNet-50, LoRA, CausalCLIP mask) trains and tests on the `jpeg` variant. `orig` is kept only as the shortcut comparison. `RESULTS.md` leads with the `jpeg` tables.
- **Why:** on `orig` features the probe scores much higher on the low-resolution generators than on `jpeg` features, and we cannot rule out that it reads the PNG-vs-JPEG file format. `jpeg` is the number we can defend.

## 2026-12-10: Linear probe with a higher learning rate (1e-2)

Runs: `20261210-2114_linearprobe_jpeg`, `20261210-2123_linearprobe_orig`.

- **What we ran:** the same linear probe with lr 1e-2 instead of 1e-3, first on `jpeg`, then on `orig` so every variant uses the same settings.
- **Why:** at lr 1e-3 the probe was behind the scikit-learn cross-check on the holdout (96.5% vs 97.9% on `jpeg`).
- **Key numbers (`jpeg`):** holdout accuracy 97.8% (scikit-learn 97.9%); mean accuracy over 8 generators 77.9% (scikit-learn 78.0%); mean AP 88.4% (scikit-learn 88.4%). At lr 1e-3 the mean accuracy was 76.8%.
- **What we learned:** the gap was under-training, not a bug. lr 1e-2 is now the default. The picture did not change: SD v1.4, SD v1.5, Wukong and Midjourney are high; ADM, VQDM and BigGAN are within 10 points of random guess.

## 2026-12-10: Third variant `jpeg_res` (same resolution for every image, then JPEG)

Run: `20261210-2124_linearprobe_jpeg_res` (lr 1e-2). Compared with `20261210-2114_linearprobe_jpeg`.

- **What we ran:** every image is resized so its shorter side is 256 px, center-cropped to 256 x 256, re-encoded to JPEG quality 95, then the CLIP preprocess. Features extracted for all 56,000 images, then the linear probe.
- **Why:** the generators that dropped under `jpeg` are the low-resolution ones (BigGAN 128 px; ADM, GLIDE, VQDM 256 px). This tests whether image resolution explains the drop.
- **Key numbers (accuracy, `jpeg` -> `jpeg_res`):** BigGAN 56.5% -> 55.9%, VQDM 56.5% -> 60.9%, ADM 59.6% -> 67.8%, GLIDE 79.9% -> 76.0%. The 512 px and larger generators lose 1.7 to 4.5 points (SD v1.4 97.2% -> 95.5%, SD v1.5 97.0% -> 95.0%, Wukong 90.8% -> 86.4%, Midjourney 85.5% -> 82.8%). Mean 77.9% -> 77.5%.
- **What we learned:** making the resolution equal does not bring the low-resolution generators back. BigGAN stays near random guess, VQDM gains 4 points, ADM gains 8, GLIDE loses 4, and the mean does not move. So resolution is not the main reason for the low numbers on these generators; the probe trained on SD v1.4 mostly does not transfer to them. The smaller input costs a few points on the high-resolution generators.
- **Limits:** with 2,000 test images per generator, differences of about 2 points are within noise. In `jpeg_res` the training images change as well as the test images, so a change for one generator can come from either. This experiment still does not tell us whether the `orig` -> `jpeg` drop is the file-format shortcut or real generator traces removed by JPEG.

## 2026-12-10: Sanity check against published UnivFD numbers

- **What:** copied the UnivFD row trained on GenImage SD v1.4 from the CausalCLIP paper (arXiv:2512.13285v3, Table 1 for AP and Table 2 for accuracy) into `results/published_baselines.csv`. `RESULTS.md` shows it next to our rows on the 7 generators both report.
- **Not copied:** their BigGAN column (it is the ForenSynths BigGAN test set, not GenImage BigGAN) and their average (it covers 15 test sets).
- **Key numbers (mean of the 7 shared generators):** accuracy 71.0% published vs 80.9% ours (`jpeg`); AP 87.0% published vs 90.2% ours.
- **What we learned:** the pattern agrees: SD v1.4 and SD v1.5 are easiest, ADM and VQDM are near random guess in both (published 53.4% and 55.1%, ours 59.6% and 56.5%). Our accuracy is higher on all 7 generators (SD v1.4: 83.5% published, 97.2% ours). Our AP is higher on 5 of 7; on GLIDE and VQDM it is 1 to 2 points lower. The setups differ (training set size, preprocessing, test subset) and the paper's experimental-setting section does not say how its UnivFD baseline was run, so we cannot say which difference causes the gap. Treat the published row as a rough reference, not a target.

## 2026-12-10: Model B frozen

- **What:** Model B (linear probe on frozen CLIP, UnivFD-style) is run `20261210-2114_linearprobe_jpeg`: `jpeg` protocol, lr 1e-2. It is pinned in `src/config.py` (`FROZEN_RUNS`), so later runs cannot replace it in the main table.
- **Key numbers:** mean accuracy 77.9%, mean AP 88.4% over 8 generators.

## 2026-12-10: Model D, CausalCLIP-style mask on the cached `jpeg` features

Main-table run: `20261210-2140_causalmask_jpeg-2` (sparsity weight 0.1, HSIC weight 0). 18 settings tried, each about 30 seconds; all are listed in `RESULTS.md`.

- **What we ran:** one learnable mask over the 768 CLIP dimensions (Gumbel-sigmoid noise in training), a linear classifier on the kept ("causal") part only, and two extra loss terms: mask sparsity and HSIC independence between the kept and the dropped part (Gaussian kernels, median heuristic).
- **Simplified compared with the paper:** one mask for all images instead of a mask predicted per image; no adversarial classifier on the dropped part; no counterfactual consistency loss. The paper gives no loss weights, so we tried sparsity weights 0 to 1 and HSIC weights 0 to 1000.
- **How the main-table run was chosen (no test results used):** among the runs whose holdout accuracy is within 0.5 points of the best (97.75%), the one that keeps the fewest dimensions. That is sparsity 0.1 without HSIC: 381 of 768 dimensions kept, holdout 97.7%.
- **Key numbers:** Model D mean accuracy 77.5%, mean AP 87.4%. Model B: 77.9% and 88.4%. No setting of the 18 is better than Model B on the test generators.
- **What we learned:**
  - Half of the CLIP dimensions can be dropped with almost no loss, in training or on the unseen generators. But dropping them does not help on the unseen generators either.
  - The two regularisers pull in opposite directions. The HSIC term is smallest when everything is on one side, so whenever it wins, the mask keeps all 768 dimensions and the model is the linear probe again. When sparsity wins, dimensions are dropped and accuracy falls on the holdout and on the test generators together (for example 124 dimensions: holdout 94.9%, mean accuracy 74.7%).
  - So in this simple form the mask does not separate "generator-specific" from "general" features. The holdout is SD v1.4 only, so nothing in training tells the mask which dimensions fail on other generators.
- **Not tried yet:** the parts of the paper we left out (per-image mask network, adversary, consistency loss). The published CausalCLIP numbers (mean of 7 generators: 91.0% accuracy) are far above ours, so the gap is in those parts or in details the paper does not give.
- **Caveat on the published CausalCLIP and UnivFD rows:** as far as the paper's experimental setting says, its setup does not control for the PNG/JPEG file-format difference between fake and real GenImage images. In our own `orig` vs `jpeg` experiment, the scores on the low-resolution generators were higher without that control (BigGAN 71.9% -> 56.5%, VQDM 67.7% -> 56.5%). This may be one factor in the gap between the published numbers and ours; we have not tested it and do not claim it.

## 2026-12-10: Fourth variant `res_only` (same resolution, no JPEG) and what the four variants say together

Run: `20261210-2203_linearprobe_res_only` (lr 1e-2). Compared with the `orig`, `jpeg` and `jpeg_res` runs of Model B.

- **What we ran:** every image is resized so its shorter side is 256 px and center-cropped to 256 x 256, with no JPEG step, then the CLIP preprocess. Features for all 56,000 images (9.5 minutes), then the linear probe.
- **Why:** `jpeg_res` changes resolution and format at once. With `res_only` the four variants form a 2 x 2 grid (JPEG step yes/no, same resolution yes/no), so each step can be read on its own.
- **Key numbers (accuracy, change in points):**

| Step | Compared | BigGAN | VQDM | GLIDE | ADM | mean of 8 |
|---|---|---:|---:|---:|---:|---:|
| JPEG step, original sizes | `orig` -> `jpeg` | -15.4 | -11.2 | -6.5 | -3.8 | -4.4 |
| JPEG step, all images 256 px | `res_only` -> `jpeg_res` | -13.9 | -2.7 | -7.8 | +3.8 | -3.8 |
| Same resolution, no JPEG | `orig` -> `res_only` | -2.1 | -4.1 | -2.5 | +0.5 | -1.0 |
| Same resolution, with JPEG | `jpeg` -> `jpeg_res` | -0.7 | +4.4 | -3.8 | +8.2 | -0.4 |

- **Format vs resolution:** the JPEG step is what takes the low-resolution generators down, not the resolution. On the mean it costs about 4 points at either resolution; making the resolution equal costs 1 point or less. BigGAN is the clear case: about -14 to -15 points from the JPEG step at either resolution, about -2 or less from the resize. GLIDE loses 6 to 8 points from the JPEG step and 2 to 4 from the resize. So the BigGAN score on `orig` (71.9%) does not come from BigGAN images being small.
- **Not consistent:** VQDM loses 11 points from the JPEG step at original sizes but only 3 when everything is 256 px. ADM moves between 59.6% and 67.8% with no pattern (the JPEG step gives -3.8 at one resolution and +3.8 at the other). We do not read anything into these two.
- **Generators of 512 px and larger** (Midjourney, SD v1.4, SD v1.5, Wukong): each step alone changes them by about 1 point or less. Only both steps together cost 1.4 to 3.4 points. This corrects the `jpeg_res` entry above: the loss there is not from the smaller input alone, it only appears when the JPEG step is applied to the smaller image.
- **Real generator traces:** what the four variants cannot tell us is what the JPEG step removes. It could be the file-format difference (real images have been JPEG-compressed before, fake ones never), or it could be fine generator traces that JPEG quality 95 wipes out. One operation removes both, so no combination of these variants separates them. What we can say: the part of the score that survives the JPEG step does not depend on file format, and that is why `jpeg` stays the main protocol. With it, BigGAN and VQDM are at 56.5%, close to random guess.
- **Limits:** 2,000 test images per generator, so about 2 points is noise. On these `res_only` features the scikit-learn cross-check and the probe differ by up to 3.5 points on one generator (ADM 60.5% vs 64.0%), so for single generators only the large changes above (BigGAN, GLIDE, VQDM at original sizes) are safe. Every variant also changes the training images, so a change for one generator can come from the training side or the test side.
## 2026-12-10: Model D v2, CausalCLIP as in the paper (stage 1: cached `jpeg` features, no augmentation)

Main-table run: `20261210-2225_causalclip_jpeg`. 15 settings tried, 40 to 90 seconds each; all are listed in `RESULTS.md`. Script: `scripts/causal_clip.py`.

- **What we ran:** every part the paper's text describes: a mask predicted per image by a small network (Gumbel noise in training), a classifier on the kept ("causal") part, an adversary that tries to read the label from the dropped part, the sparsity + HSIC mask loss, the counterfactual consistency loss, and alternating updates. Input is the final CLIP embedding, as in the paper's text.
- **Our choices, because the paper does not give them:** all loss weights, the temperature and the drop probability; the network sizes (mask MLP 768-768-768, linear classifier, adversary MLP 768-256-1); max 100 epochs with early stopping. "The adversary maximizes L_adv" is read the usual way: the adversary learns to predict the label, the mask is trained to make it fail. The augmented inputs and the correlation matrix that only appear in the paper's Figure 2 are not built.
- **Learning rate:** the paper's 1e-4 under-trains on our L2-normalised features (holdout 94.8%; 1e-3: 96.6%; 1e-2: 98.4%). Chosen on the holdout: 1e-2, then 12 settings that change one value at a time (alpha, beta, sparsity, HSIC, temperature, drop probability).
- **How the main-table run was chosen (no test results used):** the same rule as for v1, fixed before the runs: among the runs within 0.5 points of the best holdout accuracy (98.90%), the sparsest mask. That is sparsity weight 1: mean mask value 0.01, holdout 98.40%. It sits exactly on the 0.5-point line; we count it as inside. The next candidate (alpha 0.1) has almost the same test result (77.5%).
- **Key numbers:** D v2 mean accuracy 77.6%, mean AP 86.9%. Model B: 77.9% and 88.4%. D v1: 77.5% and 87.4%. Over all 15 settings the mean accuracy is between 76.6% and 78.2%. On the 7 generators of the published row: 80.3% ours, 91.0% published.
- **What we learned:**
  - The faithful version does not beat the linear probe on unseen generators. The largest per-generator changes against Model B are GLIDE -4.3 and Midjourney -2.6; the rest is within about 2 points (noise).
  - It fits SD v1.4 better: holdout accuracy 98.4% to 98.9% in the best runs, Model B 97.8%. The mask network sees the whole embedding and is a non-linear model of its own, so it adds capacity for the training generator. None of that carries over to the other generators.
  - With a strong sparsity weight the mask keeps about 4 of 768 dimensions per image and the holdout accuracy is still 98.4%. The mask network is doing the classification by choosing which dimensions to switch on, so the "causal part" is not a fixed set of general features.
  - The adversarial term does not do its job here. In every run but one, the adversary still reads the label from the dropped part (72% to 99% on the holdout). A larger alpha (10) lowers the holdout accuracy (97.1%) and the adversary is still at 96%.
  - HSIC weight 100 gives the same result as in v1: the mask keeps everything (mean 1.00), the dropped part is empty, the adversary is at 50%, and the model is close to the linear probe again.
- **Limits:** the loss weights are our guesses and we tried 15 settings, one value at a time. Cached features only: no augmentation (stage 2 is next) and no crop-without-resize. So we can say that our closest reading of the paper does not reproduce its numbers on our protocol; we cannot say why. The earlier caveat on the published rows (no control for PNG/JPEG) still applies.
## 2026-12-10: Stage 2, blur + JPEG training augmentation for Model B and Model D v2

Main-table runs: `20261210-2242_linearprobe-aug_jpeg` (B + aug), `20261210-2245_causalclip-aug_jpeg` (D v2 + aug).

- **What we ran:** one augmented copy of the 40,000 SD v1.4 training images, made after the `jpeg` step: Gaussian blur with probability 0.5 (sigma 0 to 3), then JPEG compression with probability 0.5 (quality 30 to 100), seed 42. Features in `features/jpeg_aug` (6.5 minutes, 237 MB). Both models are trained on the original + augmented features of the 36,000 training images (72,000 rows). The holdout and the test images are not augmented.
- **The recipe is our choice** (Wang et al., CVPR 2020). It is not from the CausalCLIP paper: the paper shows augmented inputs in its Figure 2 and never says which augmentation it uses.
- **Why:** to see whether a gain, if any, comes from augmentation or from the CausalCLIP losses. B vs B + aug shows the augmentation alone; B + aug vs D v2 + aug shows the losses on top of it.
- **D v2 + aug, what happened with the chosen setting:** the setting chosen for D v2 (sparsity weight 1) did not train with augmentation: holdout 79.6%. Its log shows a plateau where the mask keeps the same 6 to 7 dimensions for every image. Without augmentation the run left this plateau at epoch 14; with augmentation, early stopping (patience 10) came first. So we also ran, with augmentation, the default setting and the other four settings that had passed the holdout rule in stage 1 (6 runs in total), and applied the same holdout-only rule to them: alpha 0.1, holdout 98.7%, mean mask value 0.039. The failed run stays in the settings table.
- **Key numbers (mean accuracy / mean AP over 8 generators):** B 77.9 / 88.4; B + aug 76.5 / 87.9; D v2 77.6 / 86.9; D v2 + aug 77.1 / 88.6. The five augmented D v2 runs that trained are between 76.8% and 77.6% accuracy.
- **What we learned:**
  - The augmentation does not help either model on unseen generators. For both it costs about 11 points on GLIDE (B 79.9% -> 69.2%, D v2 75.6% -> 64.9%); every other generator moves by 2 points or less for B. We do not know why GLIDE reacts this way.
  - The CausalCLIP losses on top of augmentation change the mean by +0.6 points of accuracy and +0.7 of AP (D v2 + aug against B + aug). That is inside the noise. Per generator the differences are between -4.3 (GLIDE) and +2.8 (Wukong).
  - So on our protocol neither the losses, nor the augmentation, nor both together move the result away from the linear probe. All rows are between 76.5% and 77.9%; the published CausalCLIP row is at 91.0% on 7 generators (ours: 79.1% to 80.9%).
  - The chosen D v2 setting is fragile: whether it trains depends on leaving a plateau before early stopping. Worth knowing when reading the D v2 row.
- **Limits:** one augmented copy with one seed; one augmentation recipe, guessed. Features come from a frozen CLIP, so the augmentation can only act through the embedding. The 2-point noise limit applies to every per-generator number.
## 2026-12-11: Why we could not reproduce CausalCLIP (hypotheses), and Model D is closed

No new runs. Model D is closed here: no more settings will be tried. Our rows (D v1, D v2, D v2 + aug) are at 77.1% to 77.6% mean accuracy, the linear probe at 77.9%. On the 7 generators of the published row we have 79.4% to 80.8%; the paper reports 91.0%.

We do not know why. The points below are possible reasons. They are hypotheses, not claims: none of them was tested on its own.

- **Format control.** We pass every image, real and fake, through the same JPEG step (`jpeg` protocol). The paper does not mention any such step. In GenImage the real images are JPEG files and the fake ones PNG files, so without this step a detector can use the file format. What we measured: for Model B the step costs 4.4 points on the mean of 8 generators (about 3 points on the 7 generators of the published row: 83.8% without the step, 80.9% with it). We never ran D v2 without the step, so we do not know how much it would gain.
- **The adversary never did its job.** The method needs a non-causal part that holds no label information. In our runs the adversary still read the label from that part with 72% to 99% holdout accuracy, in all but one run (the exception is HSIC weight 100, where the mask keeps everything and the non-causal part is empty). So the split into "causal" and "non-causal" features that the method is built on did not happen in our version.
- **SD v1.4 alone may be too easy.** The mask shrank to about 1% of the 768 dimensions and the holdout accuracy was still 98%. If so few dimensions are enough to separate SD v1.4 fakes from real images, nothing in the training pushes the model towards features that also work for other generators. This cannot be the whole story, because the published row is also trained on SD v1.4 only.
- **Details the paper does not give.** The "Feature Add" block in its Figure 2 is never explained and we did not build it. The augmentation is not named (our blur + JPEG recipe is a guess). The exact training data is not described (we train on 36,000 SD v1.4 images, a part of the full GenImage training set). The loss weights, the temperature and the network sizes are also our guesses. Any of these could matter.

**GLIDE with augmentation.** The blur + JPEG augmentation costs about 11 points on GLIDE for both models (B 79.9% -> 69.2%, D v2 75.6% -> 64.9%); no other generator moves like this. One possible reason, also a hypothesis: the blur teaches the model to ignore fine high-frequency detail, and that detail may be the trace GLIDE leaves. We did not test this (for example by training with JPEG only, or blur only).
## 2026-12-11: Model A, ResNet-50 fine-tuned on the images (`jpeg` protocol)

Main-table run: `20261211-0616_resnet50_jpeg` (one run, frozen). Script: `scripts/resnet50.py`.

- **What we ran:** a ResNet-50 with ImageNet weights and a new one-output last layer, all layers trained on the 36,000 SD v1.4 training images. JPEG step, shorter side to 256 px, random 224 crop + flip in training, center crop for holdout and test. AdamW, lr 1e-4, fp16, max 10 epochs, early stopping on the holdout accuracy.
- **Why:** the baseline without CLIP: what does a network reach that learns its own features from the SD v1.4 images?
- **Our choices** (not fixed in the plan): batch size 64 (128 does not fit in 6 GB), cosine schedule, weight decay 0.01, patience 3, torchvision `IMAGENET1K_V1` weights.
- **Time:** 25 minutes for everything (timing test before the run: 2.1 minutes per epoch, 25 minutes in total). All 10 epochs ran; early stopping never triggered. Best epoch 9.
- **Key numbers:** holdout accuracy 98.95% (Model B: 97.8%). Test: mean accuracy 70.0%, mean AP 73.4% (Model B: 77.9% and 88.4%). Mean over the 7 unseen generators: 65.8% (Model B: 75.1%).

| Test images classified correctly | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| real images | 98.6 | 98.9 | 98.8 | 98.6 | 98.9 | 98.9 | 98.9 | 98.8 |
| fake images | 33.8 | 99.2 | 98.6 | 0.4 | 1.7 | 95.2 | 0.2 | 0.0 |

- **What we learned:**
  - Model A is the best model on SD v1.4 and on the two generators closest to it (SD v1.5 98.7%, Wukong 97.0%; Model B: 97.0% and 90.8%). Everywhere else it is the worst.
  - On ADM, GLIDE, VQDM and BigGAN it is at 50%, and the table above shows why: it calls almost every fake image of these generators "real" (0% to 2% detected), while it keeps 99% of the real images right. It has learned what an SD v1.4 image looks like, not what a fake image looks like.
  - This is not a threshold problem for ADM, VQDM and BigGAN: their AP is below 50% (46% to 48%), so their fake images get even lower fake scores than real images. For Midjourney a better threshold would help (AP 86.9%, accuracy 66.2%).
  - So the frozen CLIP features of Model B carry over to other generators better than features learned from SD v1.4 alone: +8 points on the mean, +9 on the unseen generators, with a lower holdout accuracy. A higher holdout accuracy again did not mean a better test result (as for D v2).
- **Limits:** one run, one seed. The holdout accuracy was still rising slowly at epoch 9, so more epochs might change the SD numbers a little; they would not fix the generators at 50%. The 2-point noise limit applies to every per-generator number. The real images of GenImage are ImageNet images and the ResNet-50 was pretrained on ImageNet; we did not test whether that matters.
## 2026-12-11: Model C, CLIP ViT-L/14 + LoRA (rank 8) + linear head (`jpeg` protocol)

Main-table run: `20261211-0714_cliplora_jpeg` (one run, frozen). Scripts: `scripts/clip_lora.py`, `src/lora.py`.

- **What we ran:** the CLIP image encoder of Model B with LoRA (rank 8, alpha 16) on the query and value projections of all 24 blocks, plus a linear head on the L2-normalised embedding. 787,201 trained weights (0.26% of the encoder). Same image preprocessing as the saved features, no augmentation. AdamW, learning rate 1e-4 for LoRA and 1e-2 for the head, cosine schedule, batch size 64, fp16, gradient checkpointing, at most 5 epochs. Holdout check and checkpoint 4 times per epoch, early stopping after 4 checks without a better holdout accuracy.
- **Why:** Model B keeps CLIP frozen. Does it help to let CLIP adapt a little to the task?
- **Time:** the timing test said 24.9 minutes per epoch and 2 h 9 min for 5 epochs. The run took 60 minutes, because early stopping ended it after 2.25 epochs. GPU memory 3.1 GB.
- **Selection (holdout only):** best check is number 5 (1.25 epochs) with holdout accuracy 100.0%, all 4,000 images right. Three of the next four checks also reached 100.0%, but a tie is not "better", so training stopped at check 9. From here on the holdout accuracy cannot tell checkpoints apart.
- **Key numbers:** mean accuracy 70.7% (A 70.0%, B 77.9%). Mean AP 92.0% (A 73.4%, B 88.4%). On the 7 unseen generators: accuracy 66.6% (B 75.1%), AP 90.9% (B 86.8%).

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| accuracy | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 |
| AP | 98.4 | 100.0 | 100.0 | 71.9 | 93.5 | 100.0 | 82.5 | 90.0 |
| real images right | 99.9 | 100.0 | 99.7 | 100.0 | 99.8 | 100.0 | 100.0 | 99.9 |
| fake images right | 31.2 | 100.0 | 99.8 | 0.0 | 0.9 | 99.5 | 1.2 | 0.0 |

- **What we learned:**
  - In accuracy, Model C behaves like the ResNet-50 (Model A), not like Model B: perfect on SD v1.4, SD v1.5 and Wukong, and at 50% on ADM, GLIDE, VQDM and BigGAN, where it calls almost every fake image "real". It is 7 points below Model B on the mean.
  - In AP it is the best model we have. On GLIDE, VQDM, BigGAN and Midjourney the fake images still get higher scores than the real ones more often than with Model B (BigGAN 90.0% against 75.1%, VQDM 82.5% against 72.5%). Only ADM is lower (71.9% against 75.0%).
  - Both are true at once because the scores are extreme. The median score of a fake image from ADM, GLIDE, VQDM or BigGAN is 0.000 to 0.001 (Midjourney 0.043), far below the threshold of 0.5. So for Model C the 50% is a threshold problem: the ranking is there, the fixed threshold is in the wrong place. For Model A it was not a threshold problem (AP below 50% on three generators).
  - Test numbers after every epoch (`test_per_epoch.csv`, analysis only, never used to choose): two epochs were completed. From epoch 1 to epoch 2 nothing got worse on the other generators. AP rose on all of them (ADM 61.3 -> 69.3, GLIDE 86.3 -> 90.7, VQDM 71.9 -> 78.9, Midjourney 95.6 -> 97.9, BigGAN 89.5 -> 90.5); accuracy stayed at 50% on four of them and rose on Midjourney (52.4 -> 63.8) and Wukong (94.7 -> 99.9). The fall from Model B's accuracy to 50% had already happened by the end of the first epoch.
- **Figures:** `figures/test_per_epoch.png` (accuracy) and `figures/test_per_epoch_ap.png` (AP), each with the holdout curve and Model B as a level line. Model A is not in them: only its checkpoints of epoch 9 and 10 exist.
- **Limits:** one run, one seed, learning rates not tuned. Only two points per generator in the per-epoch figure, so it says little about much longer training. We cannot fix the threshold with the holdout: every holdout image is already on the right side by a wide margin. The 2-point noise limit applies to every per-generator number.
## 2026-12-11: Threshold analysis, threshold set from real holdout images only (no training)

Scripts: `scripts/threshold_analysis.py`, `src/thresholds.py`. Table: `results/tables/T5_threshold`. Runs used: the seven main-table runs (A, B, C, D v1, D v2, D v2 + aug, B + aug).

- **What we ran:** nothing was trained. For the main-table run of every model we computed the logit (the output before the sigmoid) of the 4,000 holdout images and of the 16,000 test images with the saved `best.pt`, and saved them in `runs/<run>/logits/`. Models A and C read the images again (about 2 and 5 minutes); the other models use the saved CLIP features (seconds). Check: at the usual threshold the saved logits give exactly the accuracy in `metrics.json`, for every generator and the holdout, for all seven runs. Then two thresholds were set from the 2,000 REAL holdout images only: `t_95` and `t_99`, the 95th and 99th percentile of their logits. With them 5% and 1% of the real holdout images are called fake.
- **Why:** Model C has the best AP but 50% accuracy on four generators, so its threshold of 0.5 is in the wrong place. The holdout accuracy cannot place a better one (it is 100%). Real images can: every real image we have is an ImageNet photo, so the real holdout images tell us where real images lie without touching a test generator.
- **Why logits:** the saved prediction files hold scores rounded to 6 digits. For Model C the real images have scores around 0.0001, so most of the information is lost in rounding.
- **Rule kept:** fake images of the test generators are never used to choose a threshold. `t_95` and `t_99` were fixed before the test numbers were looked at, and both are reported. The two "TPR at a fixed FPR" parts of T5 set the threshold on each generator's own real test images; they are the usual threshold-free comparison and are marked "comparison only".
- **Key numbers** (accuracy in %, mean over the 7 unseen generators, at 0.5 -> at `t_95`): A 65.8 -> 66.8, B 75.1 -> 77.3, **C 66.6 -> 81.2**, D v1 74.7 -> 76.4, D v2 74.7 -> 76.8, D v2 + aug 74.1 -> 79.1, B + aug 73.6 -> 76.4. Mean over all 8: C 70.7 -> 83.3, B 77.9 -> 79.7.

| Model C | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| accuracy at 0.5 | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 |
| accuracy at t_95 | 93.8 | 97.9 | 97.9 | 54.2 | 81.7 | 97.5 | 62.4 | 81.0 |
| accuracy at t_99 | 88.6 | 99.7 | 99.6 | 50.3 | 64.1 | 99.5 | 54.2 | 54.1 |
| FPR of t_95 on the real test images | 3.8 | 4.3 | 4.2 | 5.0 | 4.4 | 5.1 | 4.9 | 4.7 |
| TPR at 5% FPR (comparison only) | 93.0 | 100.0 | 100.0 | 13.4 | 70.5 | 100.0 | 30.3 | 70.1 |

- **What we learned:**
  - A real-only threshold recovers most of Model C's accuracy. With `t_95` it is the most accurate model we have on the unseen generators (81.2%; Model B 77.3% with its own `t_95`, 75.1% at 0.5). Midjourney, GLIDE and BigGAN go from 50-66% to 81-94%.
  - ADM (54.2%) and VQDM (62.4%) are not recovered. Their fakes lie inside the band of the real images: with 5% of real images called fake, only 13% and 30% of them are caught.
  - The threshold carries over for Model C: `t_95` calls 3.8% to 5.1% of the real test images fake (target 5%). Real images get a median logit of about -9.0 on the holdout and on all 8 test sets.
  - Model A is not helped (65.8 -> 66.8). Only Midjourney moves (66.2 -> 75.9). On ADM, VQDM and BigGAN its fakes have the same logits as real photos, so no threshold can separate them. This is what Ojha et al. say about a trained CNN (the issue "is not just the improper threshold at test time").
  - The models on frozen features gain 1.7 to 5.0 points. For them `t_95` calls 5.5% to 8.8% of the real test images fake, so a part of this gain comes from extra false alarms. At exactly 5% FPR on each test set, Model C still leads (TPR 68.2% on the unseen generators; D v2 + aug 61.4, D v2 57.9, B 55.9, D v1 54.8, B + aug 52.9, A 38.4).
  - `t_99` is too strict for every model but C (C 72.9%; B falls to 69.7%).
- **Fair comparison across models:** "TPR at 5% FPR", not accuracy at `t_95`. `t_95` does not carry over equally (5.5% to 8.8% false alarms for the frozen-feature models, 3.4% to 5.4% for A and C), and more false alarms mean more caught fakes. At exactly 5% false alarms on every test set, Model C catches 68.2% of the fakes of the unseen generators and Model B 55.9%, so the gain of C is not just extra false alarms.
- **Three points to state with this result** (also in F11 and in `REPORT_NOTES.md`, K7):
  1. The ResNet-50 does not recover with the same kind of threshold. This agrees with Ojha et al.: the failure of a trained CNN is not only a threshold problem.
  2. The papers we read that discuss thresholds (Ojha et al., Wang et al.) calibrate with fake test images. A real-only threshold was not found in the papers we read; we do not call it new.
  3. Main limit: it works because all real images (holdout and test) are ImageNet photos through the same JPEG step. With real photos from another source the 5% false-alarm rate may not hold. Not tested yet.
- **Also done:** the ResNet-50 row of GenImage Table 3 (p. 6 of the arXiv PDF) is now a published row in `T2_main` (accuracy only; the paper reports no AP). Its mean over 8 generators is 72.1% (Model A: 70.0%).
- **Limits:** the rule works because the real test images are the same kind of image as the real holdout images (ImageNet, same JPEG step); with other real photos the 5% would not hold, and we did not test that. `t_95` costs up to 2.5 points where the model was already right (SD v1.4, SD v1.5, Wukong). The 1% FPR numbers rest on 10 real images per test set. Model C's logits are fp16 (338 different values among the 2,000 real holdout images). One run per model, one seed; 2-point noise per generator.

## 2026-12-11: Heatmaps and their deletion test, Models A, B and C (no training)

Scripts: `scripts/heatmaps.py`, `src/heatmaps.py`. Table: `results/tables/T6_faithfulness`. Figures: `*_heatmap_examples.png` and `*_heatmap_deletion.png` in `results/figures_report/`. Runs used: the main-table runs of A (`20261211-0616_resnet50_jpeg`), B (`20261210-2114_linearprobe_jpeg`) and C (`20261211-0714_cliplora_jpeg`); the maps and the deletion test are in their `heatmaps/` folders.

- **What we ran:** nothing was trained. For 800 test images (50 fake + 50 real per generator, drawn once with seed 42, `results/heatmap_sample.csv`) we made three kinds of maps of 16 x 16 cells: Grad-CAM (our own code), occlusion (gray 28 x 28 patch at 225 positions) and attention rollout (CLIP models only). Then the deletion test: the 10%, 20% and 30% of cells a map ranks highest are replaced by a blurred copy (main test) or by gray (second test), and the drop of the fake logit is compared with two controls that never look at the model, a random map and a center map. For Model C the maps were also made again on 50 images with a re-initialised linear head (sanity check after Adebayo et al. 2018).
- **Why:** experiment E4 of the proposal. Kuturin et al. 2026 show that a heatmap must be tested before it is used as an explanation, and that Grad-CAM variants fail such a test on their detector.
- **Checks before the run:** a 16-image timing test predicted 80 minutes; the run took 79 (62 of them for the occlusion maps of the two CLIP models). The logits of the 800 images match the saved logits of the main-table runs (largest difference 0.000 for A, 0.042 for B, 0.036 for C), so the models are the main-table models.
- **Key numbers** (main test: blur fill, fakes the model detects at `t_95`; advantage over the best control in logits, 95% bootstrap interval):

| Model | Detected fakes | Occlusion | Grad-CAM | Attention rollout | Center map against random map |
|---|---:|---:|---:|---:|---:|
| A | 186 | +1.50 [+1.19, +1.83] | -0.77 [-1.17, -0.39] | (none) | -2.52 [-2.91, -2.13] |
| B | 274 | +0.10 [-0.08, +0.28] | -0.09 [-0.23, +0.06] | -0.49 [-0.65, -0.32] | -1.40 [-1.59, -1.21] |
| C | 296 | +0.86 [+0.70, +1.02] | -0.05 [-0.23, +0.13] | -0.32 [-0.50, -0.15] | +0.17 [-0.02, +0.37] |

- **What we learned:**
  - Only occlusion passes: it beats the best control for Models A and C, and for Model B on all fakes (+0.33 [+0.17, +0.48]) and on the five harder generators (+0.46 [+0.19, +0.74]).
  - Grad-CAM beats no control in the main test. Attention rollout is below the random map for both CLIP models and beats the best control in none of the eight deletion parts of T6.
  - This agrees with Kuturin et al. on three points (perturbation leads, Grad-CAM shows no advantage, the center map is worse than random on generated images for Models A and B). It differs on attention rollout, which has a positive advantage in their Table 2 and none here.
  - The fill changes the result. With gray, Grad-CAM beats the best control for Model A (+1.19) and Model C (+0.18). Kuturin et al. warn about this (their only fill is blur).
  - Attention rollout does not explain the detector: the maps of Models B and C are the same (rank correlation 1.00, lowest 0.99), and a random head does not change them (1.00), because rollout never uses the head. Grad-CAM (-0.04) and occlusion (-0.28) do change with a random head.
  - On the fakes of SD v1.4, SD v1.5 and Wukong no map of Model B or C beats the random map; a random deletion already lowers the logit (mean drop 2.62 for B, 1.89 for C). Hypothesis, not tested: the traces of these generators are spread over the whole image.
  - Even occlusion explains little: deleting 30% of the image by its ranking flips 14.5% (A), 14.2% (B) and 9.8% (C) of the detected fakes. The detected fakes lie far above `t_95` (median distance 14.1, 4.9 and 12.8 logits).
  - Grad-CAM and occlusion maps of the same image are unrelated for the CLIP models (rank correlation 0.01 for B and C; 0.20 for A).
- **Flat Grad-CAM maps (expected, not a bug):** for Model A 311 of the 800 Grad-CAM maps are zero in every cell (190 real images, 121 fakes, none of the 186 detected fakes). Grad-CAM keeps only positive evidence for "fake" (ReLU on the weighted activations); when the model is sure an image is real, usually no cell has any. All flat maps have a logit below `t_95` (highest -5.78, median -17.28; `t_95` = -4.10). The deletion test deletes random cells for a flat map, so the detected fakes are the main group.
- **Five points to state with this result** (also in F9 and in `REPORT_NOTES.md`, K8):
  1. Occlusion is the only map that passes the deletion test; it beats the best control for Models A and C (T6).
  2. Grad-CAM and attention rollout fail the test. Rollout gives the same map for Models B and C (rank correlation 1.00), although the two models decide differently. So rollout shows where CLIP's attention goes, not what the detector bases its decision on. The sanity check after Adebayo et al. confirms it: re-initialising Model C's head leaves rollout unchanged (correlation 1.00).
  3. Even occlusion explains only part of the decision: deleting the 30% of cells it ranks highest flips only about 10% to 15% of the detected fakes (14.5% A, 14.2% B, 9.8% C). On SD v1.4, SD v1.5 and Wukong no map of B or C beats the random map. Hypothesis, not tested: the traces are spread over the whole image, not in one region.
  4. **Design decision for the demo:** the demo will show occlusion maps, not Grad-CAM. The choice comes from the deletion test (T6, F9). The proposal promises a heatmap in the demo without naming the method; it lists Grad-CAM first and names the pytorch-grad-cam library for it. Open point: 225 forward passes are about 2.3 seconds per image for a CLIP model here, above the proposal's 2-second target; a coarser map is not tested.
  5. The fill matters: with the gray fill Grad-CAM beats the controls for Models A and C, with blur it does not. Any heatmap evaluation must report which fill it used (as Kuturin et al. warn).
- **Decision on the demo (2026-12-11, after the run):** Decision (2026-12-11): the demo keeps the tested occlusion map (225 positions), and the time target for the demo is changed from the proposal's "under 2 seconds" (p. 4) to about 2.3 s per image on an RTX 3060 laptop. The 2.3 s is the measured cost of the occlusion map for a CLIP model in the heatmap run (30.9 minutes for 800 images); it has not been measured in the demo itself, which is not built yet. A coarser, faster map is not used unless it passes the deletion test.
- **Also done:** obstacle (a) in `REPORT_NOTES.md` now has the facts of the data download (Drive read error, server-side copy, sampling on Colab). `src/lora.py` can return the attention weights (needed for rollout; training is unchanged). README step 11.
- **Limits:** two artificial fills (blur adds its own trace: on real photos a random blur deletion raises the fake logit; gray favours occlusion). More than half of the detected fakes are from the three SD-like generators. One Grad-CAM variant for CLIP. The sanity check uses one random head, 50 images, and randomises only the head. The deletion test does not prove that a map is a correct explanation. One sample of 800 images, one run per model.

## 2026-12-11: Extra test set, plan and hypotheses written before any image exists (nothing run yet)
- **What:** the plan for the test on our own images, approved on 2026-12-11. No image is collected yet and nothing has run. How we collect the images is in `results/EXTRA_TEST_GUIDE.md` (50 prompts, saving rules, `sources.csv`).
- **Why now:** the hypotheses are written down today, before we see any of the data, so that they cannot be adjusted to the results.
- **Inputs:** `extra_test/Real` (200 phone photos) and `extra_test/FakeChatgpt` and `extra_test/FakeGemini` (50 images each). The generator name is the part after "Fake". The two `Fake` folders are in git; the photos are not.
- **Changed on 2026-12-19:** the plan of 2026-12-11 had four tools. Microsoft Designer and Ideogram were dropped, so there are about 100 fake images instead of 200. This entry was edited to say so. The hypotheses below were not touched.
- **Models:** all seven (A, B, B + aug, C, D v1, D v2, D v2 + aug), saved checkpoints only, no training. Protocol: `jpeg`, the same as every other test.
- **Thresholds:** 0.5, t_95 and t_99, all taken from the real holdout images as before. Nothing is chosen on the new images.
- **Numbers per model:** the false-alarm rate on the phone photos at each threshold (targets 5% and 1%); the share of fakes caught per tool at each threshold, with a 95% interval; AP per tool against the 200 phone photos.
- **Control:** a second, size-matched pass in which every image is first reduced to 1024 pixels on the shorter side, reported as a control row.
- **Outputs planned:** table T7, one figure, finding F12, key message K9, a log entry and a README step. Predictions are saved per run, so nothing runs twice. Expected time: under 10 minutes for about 300 images.
- **Hypotheses (written before seeing the data, kept word for word):**
  - False alarms: the thresholds were set on ImageNet-style photos, so the 5% rate may not hold on phone photos. This is the first test of it on a different kind of real image.
  - Newer tools: we expect fewer fakes caught than on the SD-like generators, as with the other unseen generators in the main table.
  - Sample size: with 50 images per tool the intervals are wide (about ±14 points near 50%), so only large differences between tools or models will count.
- **Confounds the write-up will state:** size (phone photos are much larger than the roughly 1024-pixel fakes, so they are downscaled far more; the size-matched pass is the control for this); shape (landscape photos against mostly square fakes); watermarks (some tools add a visible mark); HEIC files need an extra small package unless the iPhone is set to "Most Compatible", as the guide says.

## 2026-12-19: Note for the extra-test experiment: turn phone photos upright first (nothing run)
- **What:** a rule for the extra-test experiment, written down before it is coded. A phone often stores a photo rotated and adds a note (the EXIF orientation) that says how to turn it. Our experiment code so far ignores that note; the GenImage files do not have one, so nothing changes for the results we have.
- **Decision (2026-12-19):** the web app turns every uploaded image upright before a model sees it (`PIL.ImageOps.exif_transpose`), so the heatmap matches the picture the user sees. The extra-test experiment must apply the same step to the phone photos in `extra_test/Real*`, before the `jpeg` protocol step, so that the app and the experiment give the same answer for the same photo.
- **To do when the experiment is written:** apply the step, say so in the table caption (T7), and count how many of the photos carried a rotation note.

## 2026-12-19: Web app: frontend and backend connected, end-to-end checks and measurements (no training, no new result)
- **What:** the backend (branch `backend`) and the frontend (branch `frontend`, by Nadeen) were merged into `main` with merge commits, the frontend was switched from its mock data to the real server (`VITE_USE_MOCK=false`), and the whole app was tested through `run_app.bat`. Nothing was trained and no table changed; the app only loads the saved checkpoints of the frozen runs A, B and C.
- **Mismatches between the frontend and `docs/API.md`, and which side changed:**
  - A model that is not loaded on the server: the backend answered 503, and the frontend shows 502/503/504 as "the backend is down". Changed the backend: it now answers 400 with a sentence that names the model. Reason: the server is up in that case, and 503 is also what a proxy sends when nothing listens.
  - `threshold.fpr_on_real_test_mean_unseen7`, `models[].short_name` and `data.real_source` ("ImageNet photos"): the frontend was changed, by Nadeen on the frontend branch (commits 843f888 and 88d44b4). The backend already had these.
  - Content types of the built pages: the backend now sends fixed types for `.js`, `.css` and `.woff2` instead of asking Windows (on some computers Windows says "text/plain" for `.js`, and the browser then refuses the script).
- **Checks (all passed):**
  - `/api/health`: device `cuda`, models A, B, C; the badge shows "GPU A B C" and no MOCK tag.
  - Four test images uploaded (one real and one fake of ADM and of Midjourney): Model C's logit differs from `runs/20261211-0714_cliplora_jpeg/logits/` by 0.004, 0.001, 0.0002 and 0.015 (limit 0.1), same verdicts.
  - Gallery: 132 images (32 from the GenImage test set, 50 ChatGPT, 50 Gemini); all 132 thumbnails load.
  - Heatmap: progress bar while it runs, the map is drawn inside `crop_box` (checked on a 500 x 375 image: 0.8 pixel off at most), the opacity slider changes it.
  - Compare page: A, B and C side by side with the short names; for `midjourney_fake_1` the logits are -2.21, +6.54 and -2.87 (saved: -2.207, 6.548, -2.857).
  - Results and How it works pages: every row of T1, T2, T5 and T6 sent by `/api/results` (216 rows) has the same numbers as `results/RESULTS.md`; the 20 numbers of `/api/about` that were checked are in `RESULTS.md` too.
  - A `.heic` file: the page shows the HEIC message; the server answers 415 "HEIC not supported, export as JPEG".
  - Server stopped: red badge "Backend offline" and "Can't reach the backend. Start it on port 8000, then try again."; after a restart the badge turns green by itself.
  - Backend tests: 38 passed.
- **Measured (RTX 3060 Laptop 6 GB, Ryzen 7 5800H, through `run_app.bat`):** start 19.3 s (three starts); predict Model C on a 1024 x 1024 PNG of 1.8 MB: median 88 ms when requests follow each other, 345 ms to 396 ms after a pause of 3 s or 8 s; A, B and C together: 162 ms, about 395 ms after a pause; small image (256 x 256): 35 ms; 1752 x 2336 JPEG: 160 ms; heatmap Model C 2.44 s (2.52 s after a pause), Model B 2.44 s, Model A 0.36 s; GPU memory held by the server 2,860 MB, about 3.1 of 6 GB in use on the card.
- **Measured without the GPU (same laptop, GPU hidden with `CUDA_VISIBLE_DEVICES=-1`):** start 16.5 s; predict Model C 0.69 s, Model A 0.11 s, A + B + C 1.41 s; heatmap Model A 9.3 s, Model C 128.8 s (one run). Logits 0.011 and 0.032 from the saved ones on two images. `/api/health` kept answering during the long heatmap (slowest 0.03 s), so the page does not show "offline" while it waits.
- **Something we did not expect:** after a few idle seconds a prediction on the GPU takes about 0.4 s, not 0.09 s. The laptop GPU slows down when idle and needs the first request to wake up. In a demo every click comes after a pause, so 0.4 s is the honest number for one prediction.
- **Outputs:** `results/figures_report/app/` (four screenshots, 1920 x 1080, with a README that says how they were made); README section "Run the app"; `REPORT_NOTES.md`, section 3.6.
- **Limits:** times are from one laptop and from short series (5 to 20 requests each; the CPU heatmap of Model C once). The download of the CLIP weights on a new computer was not tested (ours has them). The extra-test images (ChatGPT, Gemini) can be opened in the app, but no number about them is reported before the planned experiment runs.

## 2026-12-19: Training data size for Model B, plan and hypotheses written before the run (nothing run yet)
- **What:** Model B (one linear layer on the frozen CLIP ViT-L/14 features, `jpeg` protocol) is trained again on 1,000, 2,500, 5,000, 10,000 and 18,000 images per class, taken from the 36,000-image SD v1.4 training split, with seeds 42, 43 and 44 (15 runs). Everything else is Model B's setting: Adam, lr 1e-2, cosine schedule, at most 100 epochs, batch 256, best epoch and early stopping (patience 10) on the holdout accuracy. The holdout (2,000 real + 2,000 fake SD v1.4 images) is the same in every run and is never subsampled.
- **How the subsets are drawn:** for each seed, one random order of the 18,000 training images of each class; a run with n images per class takes the first n of that order (so the smaller sets are inside the larger ones for the same seed), then keeps the rows in their original file order. The seed also sets the weight initialisation and the batch order. At 18,000 per class the three seeds train on the same images and differ only in initialisation and batch order, and seed 42 at 18,000 must give back Model B itself (a check).
- **Numbers per run:** holdout accuracy; accuracy at 0.5 and at `t_95` on each generator and their mean over the 7 unseen generators; AP. `t_95` is set from each run's own 2,000 real holdout logits. Reported as mean and spread (lowest, highest) over the 3 seeds. Figure: accuracy against training size with the spread as error bars.
- **Why:** the proposal asks how much data the detector needs. Model B is the only model cheap enough to train 15 times (seconds per run on the saved features).
- **Expected time:** under 5 minutes in total. No image is read.
- **Hypotheses (written before the run):**
  - Holdout: frozen CLIP features separate SD v1.4 fakes from real photos with little data. We expect a holdout accuracy above 95% already at 1,000 images per class, and less than 3 points between 1,000 and 18,000.
  - Unseen generators: more SD v1.4 data teaches the probe more about SD v1.4, not about other generators. We expect the mean accuracy on the 7 unseen generators to change less than the holdout accuracy between 1,000 and 18,000 (it may even go down a little). We do not predict the direction.
  - Spread: the 3 seeds differ most at 1,000 images per class (about 1 to 2 points on the unseen mean) and least at 18,000, where only the initialisation and batch order differ.
  - Hard generators: ADM, VQDM and BigGAN stay within about 10 points of random guess at every size; more data of the training generator does not fix them.

## 2026-12-20: Training data size for Model B, results
- **Run:** `scripts/data_size.py`, commit `cc7f7ea`, `.venv` (Python 3.12.10, torch 2.5.1+cu121), RTX 3050 Ti Laptop GPU. 15 runs, 2 to 10 seconds each. The first start stopped after 4 runs with a Windows `PermissionError` when a checkpoint file was renamed (most likely the virus scanner); started again, the 4 finished runs were skipped. Check passed: seed 42 at 18,000 per class gives back Model B's logits exactly (largest difference 0.0).
- **Results (mean of 3 seeds, 1,000 -> 18,000 images per class):** holdout 95.2% -> 97.7%; 7 unseen accuracy at 0.5 72.5% -> 74.8% (flat from 5,000 on); at `t_95` 71.9% -> 77.0%; AP 79.8% -> 86.3%; TPR at 5% FPR 46.6% -> 55.4%. VQDM and BigGAN gain most (AP +14.3 and +16.4 points). Seed spread at most 1.5 points.
- **Hypotheses:** holdout above 95% at 1,000 and less than 3 points gain: holds. Unseen changes less than holdout: not supported (as much at 0.5, more at `t_95` and in AP). Seed spread largest at 1,000: wrong (largest at 2,500 and 5,000). ADM, VQDM, BigGAN within 10 points of random: partly (VQDM and BigGAN yes, ADM 60.1% to 62.3% from 2,500 on), and more data helps them most.
- **Something we did not expect:** `t_95` moves from logit +0.21 (1,000) to -0.86 (18,000), so the fixed threshold 0.5 gets stricter as the data grows; this is why accuracy at 0.5 stops improving while AP and accuracy at `t_95` keep rising.
- **Outputs:** `runs/E4_data_size/`, `results/tables/T10_data_size.{md,csv}`, `results/figures_report/E4_data_size.png`, `docs/experiments/E_data_size.md`, F14 in `FINDINGS.md`, K9 in `REPORT_NOTES.md`.
- **Limits:** one model on frozen features, one training generator, 3 seeds; `t_95` calls 6.6% to 7.1% of real test images fake at every size.

## 2026-12-20: Extra test with COCO photos as the real images, hypotheses written before the run (nothing run yet)
- **What changed from the plan of 2026-12-11:** the phone photos are not collected yet. For now the real images are 200 COCO val2017 photos drawn with seed 42 from `Real.zip` (`scripts/sample_coco.py`, list with SHA-256 in `results/extra_test/realcoco_files.csv`) into `extra_test/RealCOCO` (not in git). The phone photos will go into `extra_test/Real` later; `scripts/extra_test.py` takes the real folders as a list and only scores new images, so adding them is a cheap re-run. Fakes: `extra_test/fakeChatgpt` (50 PNG) and `extra_test/fakeGemini` (50 JPEG). Models, thresholds (0.5, `t_95`, `t_99` from the real holdout logits only), numbers, size-matched control and the upright step (`exif_transpose`) are as planned on 2026-12-11 and 2026-12-19. The hypotheses of 2026-12-11 still stand; the points below are added for the COCO photos.
- **Important for reading the result:** COCO photos are web photos from Flickr, like the ImageNet photos of our holdout and test sets. So they are a milder test of the false-alarm rate than phone photos: a 5% rate that holds on COCO does not show that it holds on phone photos.
- **Expected time:** a few minutes (300 images, 7 models, 2 conditions).
- **Hypotheses (written before the run):**
  - False alarms on COCO at `t_95`: close to what `t_95` gives on the GenImage real test images, so about 4% to 6% for Models A and C and about 6% to 9% for the five models on frozen features; every model between 3% and 12%.
  - Fakes caught: the two tools are far from SD v1.4, so we expect them to be caught less often than SD v1.4, SD v1.5 and Wukong. At `t_95` no model catches more than 80% of either tool, and Model A (the ResNet-50) catches the fewest.
  - Model C against Model B: at `t_95`, Model C catches more fakes than Model B, as on the unseen GenImage generators (F11), but with 50 images per tool the difference only counts if the Wilson intervals do not overlap.
  - Size-matched control: CLIP and the ResNet-50 both shrink every image to 224 pixels anyway, so reducing the shorter side to 1024 first changes the share of fakes caught by less than 10 points for every model and tool. The COCO photos (about 640 x 480) are not changed by this step.

## 2026-12-20: Extra test with COCO photos as the real images, results
- **Run:** `scripts/extra_test.py`, `.venv` (Python 3.12.10, torch 2.5.1+cu121), RTX 3050 Ti Laptop GPU, about 1 minute 45 seconds. Checkpoints checked first: the SHA-256 of all 7 `best.pt` files match `MANIFEST.csv`. Logits computed at commit `3aeced3`; the script then stopped while drawing the figure (a Wilson bound of about 1e-17 instead of 0 made an error bar negative). Fixed in `b910fff`; figure layout, the correct AP baseline (20, not 50) and a comparison table "fakes caught at 5% false alarms on each real set" added in `df25be2`; run again from the saved logits.
- **Images:** 50 ChatGPT, 50 Gemini, 200 COCO photos; no HEIC file, no EXIF rotation note. `extra_test/Real` (phone photos) not present yet.
- **Results (in %, at `t_95`):** COCO photos called fake: A 8, B 11, C 12, D v1 11, D v2 14, D v2 + aug 14, B + aug 12 (target 5; for six models the whole Wilson interval is above 5). Fakes caught: CLIP models 92 to 100 for both tools, Model A 78 (ChatGPT) and 76 (Gemini). At 5% false alarms on COCO (comparison only): CLIP models 78 to 98, Model A 62 to 64. AP: CLIP models 86 to 96, Model A 75 to 82 (random 20). Model C at 0.5: 18 and 20. Size-matched control: one image changes at `t_95`.
- **Hypotheses:** false alarms on COCO 4% to 9% at `t_95`: wrong (8% to 14%). At most 80% of fakes caught: wrong. Model A catches the fewest: holds. Model C above Model B: not shown (intervals overlap). Size-matched change under 10 points: holds at `t_95` and `t_99`, not at 0.5 for Model C on Gemini (20 -> 34). Newer tools caught less often than the SD-like generators (2026-12-11): not supported for the CLIP models.
- **Something we did not expect:** the threshold fails already on COCO, which are web photos like ImageNet. And the contact sheet of the 100 fakes shows that all of them are single centred subjects (the same 50 subjects for both tools, not exactly the guide's list), many ChatGPT images in studio style, while COCO photos are everyday scenes. So content and style differ between the fake and the real images; the high catch rates cannot be credited to traces of generation alone.
- **Outputs:** `runs/E1_extra_test/`, `results/tables/T7_extra_test.{md,csv}`, `results/figures_report/E1_extra_test.png`, `docs/experiments/E_extra_test.md`, F12 in `FINDINGS.md`, K10 in `REPORT_NOTES.md`.
- **Limits:** content and style confound; size (COCO shorter side 428 px, fakes 1024 to 1752 px) not closed by the 1024 px control; 50 images per tool; one draw of COCO photos; phone photos still to come.

## 2026-12-20: Extra test, content control with ImageNet photos, hypotheses written before the run (nothing run yet)
- **What:** a second set of real photos for Experiment 1, as a comparison only: 200 real ImageNet photos, 25 drawn with seed 42 from the real ("nature") val images of each of the 8 GenImage test folders (`scripts/sample_imagenet.py`, into `extra_test/RealImageNet`, not in git; list with SHA-256 in `results/extra_test/realimagenet_files.csv`). Same steps, models and thresholds as the COCO run. Reported per model: false alarms at `t_95` on these photos and the share of fakes caught at exactly 5% false alarms against them, next to the COCO numbers.
- **Why:** the fakes show one centred subject; COCO photos are scenes. ImageNet photos are mostly centred on one object too, so if content explains part of the separation from COCO, the fakes should be harder to separate from ImageNet photos.
- **Caveat known before the run:** these photos come from the same source as the real holdout photos that set `t_95` (and they are part of the GenImage test sets of T5), so their false-alarm rate is expected near the T5 values and tests nothing about the threshold. The control chooses nothing.
- **Expected time:** about 1 minute (200 new images, 2 conditions).
- **Hypotheses (written before the run):**
  - False alarms at `t_95` on these photos: near the T5 values for the full test sets (Model C 3.8% to 5.1%, Model A 3.4% to 5.4%, frozen-feature models 5.5% to 8.8%), so clearly below the 8% to 14% on COCO for Models A and C.
  - Fakes caught at 5% false alarms: lower against the ImageNet photos than against COCO for most of the 14 model-and-tool pairs; for the CLIP models by about 10 points or more on average. If the two are within their Wilson intervals for every pair, content is unlikely to explain much of the separation from COCO.

## 2026-12-20: Error analysis (Experiments 2a and 2b), plan and hypotheses written before the export (nothing run yet)
- **What:** `scripts/error_analysis.py export`. Part a (2a): Model C's errors at its `t_95` on the extra test (ChatGPT, Gemini, COCO photos; not the ImageNet control), with the decisions of A, B and C, a tag sheet for every image, contact sheets and occlusion maps of Model C for up to 10 errors of each type. Part b (2b): the GenImage test images that A, B and C all get wrong at their own `t_95`, per generator; a tag sheet with a random sample (seed 42) of 20 errors and 20 other images per generator and class; contact sheets; occlusion maps of Model C for at most one error per generator and type. Tags are filled in by hand later; `error_analysis.py count` then gives the error rate per tag.
- **Known before the export (from Experiment 1):** Model C misses none of the 100 extra-test fakes and calls 23 of the 200 COCO photos fake at `t_95`. So part a has no misses and 23 false alarms. Phone photos are not ready: when they arrive, re-run Experiment 1 and part a only.
- **Pictures of real photos of the extra test** go to `extra_test/Real_private/` (not in git). GenImage pictures are treated like the heatmap figures of the report.
- **Expected time:** a few minutes (no training; about 2 seconds per occlusion map).
- **Hypotheses (written before the export):**
  - 2a: the 23 false alarms of Model C overlap little with those of A and B: fewer than half of them are also called fake by both A and B at their own `t_95`.
  - 2a, after tagging: Model C's false-alarm rate is higher than its overall 12% among COCO photos tagged `text_or_document`, `screenshot` or `night_or_low_light`.
  - 2b: at least 80% of the fakes that all three models miss come from ADM, VQDM and BigGAN (the generators where all three are weakest in T5).
  - 2b: real photos that all three call fake are rare: fewer than 1% of the 8,000 real test images, because each model calls only about 4% to 8% fake at `t_95` and the three models are different.

## 2026-12-20: Extra test, content control with ImageNet photos, results
- **Run:** `scripts/sample_imagenet.py` (200 photos, 25 per GenImage test folder, seed 42), then `scripts/extra_test.py` at commit `ad078b9` (hypotheses committed first); only the 200 new photos were scored, the 300 images of the first run were read from the saved logits.
- **Results (in %):** false alarms at `t_95` on the ImageNet photos: A 6, B 8, C 3, D v1 8, D v2 7, D v2 + aug 8, B + aug 10 (on COCO: 8 to 14). Fakes caught at 5% FPR against them, ChatGPT / Gemini: A 74 / 70, B 98 / 90, C 100 / 100, D v1 100 / 90, D v2 96 / 90, D v2 + aug 96 / 92, B + aug 96 / 96; the same or higher than against COCO for all 14 pairs (0 to 6 more of 50), all within the Wilson intervals. AP higher against ImageNet for all 14 pairs.
- **Hypotheses:** false alarms near T5: holds (B + aug 10% a little above its T5 range). Fewer fakes caught against ImageNet than against COCO: wrong.
- **What it means:** the separation of our fakes from COCO photos does not come from COCO's scene content. It does not settle the question: the ImageNet photos share the holdout's source (Model C's median logit -8.97, the lowest of all sets), and the studio style of many fakes is not controlled. Phone photos of the same 50 subjects remain the planned test.
- **Also corrected:** the write-up said `Real.zip` is in `dataset\`; `sample_coco.py` reads `extra_test\Real.zip`. The wrong run name for B + aug was only in a chat message; Experiment 1 loaded `20261210-2242_linearprobe-aug_jpeg` (`runs/E1_extra_test/experiment.yaml`).
- **Outputs:** T7 (last part), F12, K10, `docs/experiments/E_extra_test.md` updated.

## 2026-12-20: Error analysis (Experiments 2a and 2b), export results (tags not filled in yet)
- **Run:** `scripts/error_analysis.py export` at commit `4d774e8`, about 2 minutes 13 seconds with the occlusion maps; then the contact sheets were changed from PNG to JPEG (38 MB -> 8 MB in git) and the figure titles fixed (file names were cut to "...", and the title of a two-row figure ran into its note); exported again, no number changed. Occlusion maps reproduce the saved logits of Model C (largest difference 0.008).
- **2a (extra test, Model C at `t_95`):** no miss; 23 false alarms on 200 COCO photos; A also calls 7 of them fake, B 10, all three 3.
- **2b (GenImage, wrong for A, B and C):** 1,689 shared misses (73% of Model C's 2,312): Midjourney 39, ADM 631, GLIDE 137, VQDM 581, BigGAN 301, none on SD v1.4, SD v1.5 and Wukong. 27 shared false alarms of 8,000 real photos (each model alone 352 to 542).
- **Hypotheses:** fewer than half of C's false alarms shared, holds (3 of 23); 80% of shared misses from ADM, VQDM and BigGAN, holds (90%); shared false alarms under 1%, holds (0.34%); false-alarm rate per tag, open until the tags are filled in.
- **Something we did not expect:** by eye, many of the false alarms (on COCO and on GenImage) are black-and-white or edited photos, or studio and macro shots. Not counted yet; the tags will test it. If it holds, studio style may be a cue of the models, which matters for the ChatGPT fakes of Experiment 1.
- **Outputs:** `results/error_analysis/`, T8, F13, K11, `docs/experiments/E_error_analysis.md`, README step 14.
- **To do:** fill in `results/error_analysis/extra/tags.csv` (300 rows; the 200 COCO photos matter most) and `results/error_analysis/genimage/tags.csv` (447 rows), then `error_analysis.py count` and `make_report.py`. When the phone photos arrive: re-run Experiment 1 and part a.

## 2026-12-20: Robustness to everyday image changes (Experiment 3), plan and hypotheses, written before the run
- **Plan:** `scripts/robustness.py`. Models A, B and C (main runs `20261211-0616_resnet50_jpeg`, `20261210-2114_linearprobe_jpeg`, `20261211-0714_cliplora_jpeg`), the val images of all 8 generators (2,000 each), 8 conditions: clean, JPEG 90/75/50, down50, blur sigma 1 and 2, whatsapp (longest side to 1600 px if longer, then JPEG 75). The change is made to the original file, then the normal `jpeg` protocol (quality 95) follows. `t_95` of each model comes from its clean real holdout logits and stays the same for every condition; nothing is chosen on changed images. Reported: accuracy at `t_95` and at 0.5, TPR at 5% FPR (comparison only), AP, FPR and TPR at `t_95`; mean over the 7 unseen generators. Clean values at `t_95` (T5): A 66.8, B 77.3, C 81.2. Timing test first; full run only after Nadeen's OK.
- **Hypotheses:**
  1. The clean condition reproduces the saved logits of the main runs: largest difference under 0.05, same decision at 0.5 for at least 99.9% of the images.
  2. JPEG 90 moves the unseen-7 mean accuracy at `t_95` by less than 2 points for all three models (every image already goes through JPEG 95).
  3. Model A loses the most: at JPEG 50 or blur 2 its accuracy on SD v1.4 (the training generator) falls by more than 20 points.
  4. Model B (frozen CLIP, linear head) loses the least: its unseen-7 mean at `t_95` stays within 5 points of clean under every condition.
  5. Model C loses more than B under JPEG 50 and blur 2 (LoRA can learn low-level traces that these changes remove), but stays above A.
  6. With `t_95` fixed, the loss comes mainly from fakes being called real (TPR at `t_95` falls), not from more false alarms: FPR at `t_95` stays at or below 10% for every model and condition.
  7. whatsapp gives the same result as JPEG 75 within 2 points, because few GenImage images are larger than 1600 px.
  8. TPR at 5% FPR falls less than accuracy at `t_95`, so part of the loss is a shift of the logits that a new threshold could fix. This is for understanding only; we keep `t_95`.

## 2026-12-20: Robustness to everyday image changes (Experiment 3), results
- **Timing test:** 128 images in 46.4 s and 512 images in 166.1 s (8 conditions, 3 models, batch 8, 4 workers), so 0.31 s per image and about 6 s to start the workers; estimate 85 to 95 minutes. At most 2.66 GB of GPU memory. Shown to Nadeen; full run started after her OK.
- **Run:** `scripts/robustness.py` at commit `130e10b`, 01:31 to 02:44, 72.7 minutes, 64 parts of 250 images, no rename retry needed, no out-of-memory. The script wrote `git_commit: unknown` because git was not on the PATH of that shell; filled in by hand in `experiment.yaml` (`src/` and `scripts/` were clean). Afterwards the figure legend was moved (it covered the random-guess line) and a wrong timing message fixed ("1 minute per part": the workers start once); the figure was redrawn from `metrics.csv`, nothing re-run.
- **Check:** clean logits against the saved main-run logits: largest difference A 0.016, B 0.003, C 0.000; same decision at 0.5 for 100%.
- **Results (unseen-7 mean, accuracy at `t_95`):** A 66.8 clean, 63.7 to 66.7 under every change. B 77.3 clean, 69.5 at JPEG 50, 65.4 and 62.6 under blur 1 and 2 (FPR 34 to 35%, AP 86.8 -> 68.6). C 81.2 clean, 91.9 at JPEG 50 (ADM 54.2 -> 75.5, VQDM 62.4 -> 93.0, GLIDE 81.7 -> 94.6; FPR 5.2%, AP 97.1); under blur C's FPR rises to 16.4% and 32.5%. whatsapp = JPEG 75 within 0.1 (42 of 16,000 images are larger than 1600 px).
- **Hypotheses:** 1 holds; 2 holds for A and C, B moves −2.2 (just over, within noise); 3 wrong (A on SD v1.4: −1.2 at JPEG 50, −4.3 at blur 2); 4 wrong (B loses the most); 5 wrong (C gains at `t_95`; by AP and TPR at 5% FPR it loses less than B under blur 2); 6 wrong for blur (FPR 11 to 35% for all three), holds for JPEG and down50; 7 holds; 8 mixed (holds for B at JPEG 50, wrong under blur).
- **Something we did not expect, checked from the saved logits** (`scripts/robustness_size_check.py`, written after the run for this check; output `runs/E3_robustness/size_check.txt`): Model C's real-photo logits hardly move (median −9.0 clean, −8.9 JPEG 50); its fake logits follow image size. Halving 1024 px Midjourney fakes to 512 px: median −3.1 -> 5.5; halving 512 px SD v1.4 fakes to 256 px: 8.0 -> −4.2. JPEG 50 raises C's false alarms only on small real photos (shorter side under 300 px, 372 photos: 4.3% -> 17.2%; 375 px and more: 4.9% -> 4.4%). Median shorter side: real 375 px; fakes 1024 (Midjourney), 512 (SD v1.4, SD v1.5, Wukong), 256 (ADM, GLIDE, VQDM), 128 (BigGAN). Reading: C's gain is a size cue of GenImage, not robustness. Not tested directly; a run with real photos resized to each generator's fake size would test it (not done, needs a new plan).
- **Outputs:** `runs/E3_robustness/` (without `parts/`), T9, F10, K12, `docs/experiments/E_robustness.md`, README step 15.

## 2026-12-20: Size test for Model C (part of Experiment 3), plan and hypotheses, written before the run
- **Why:** Experiment 3 suggested that Model C's scores follow image size (real photos about 375 px; fakes 1024 px Midjourney, 512 px SD v1.4, SD v1.5, Wukong, 256 px ADM, GLIDE, VQDM, 128 px BigGAN). Nadeen asked for a direct test.
- **Plan:** `scripts/size_test.py`, Models B and C at their clean-holdout `t_95`, nothing chosen.
  - Arm R: the 1,000 real test photos of each generator, shorter side resized (bicubic, shape kept) to the size of that generator's fakes, paired with the fakes at their own size.
  - Arm F: the 1,000 fakes of each generator, shorter side resized to 375 px, paired with the real photos at their own size.
  - Conditions clean and JPEG 50; order resize -> condition -> JPEG 95 -> model preprocess. Images at their own size come from the saved Experiment 3 logits; a check re-scores 32 images per generator without resize and compares them with those logits.
  - Sample size, decided from the timing test alone, before any result: all 1,000 per generator and arm if the estimate is 15 minutes or less, otherwise 500 per generator and arm drawn with seed 42.
- **Native values (Model C, accuracy at `t_95`, T9):** clean ADM 54.2, GLIDE 81.7, VQDM 62.4, BigGAN 81.0 (mean 69.8); JPEG 50 ADM 75.5, GLIDE 94.6, VQDM 93.0 (gain over clean: mean +21.6). C's FPR at `t_95` on the real photos is 3.6% to 4.9% at their own size.
- **Hypotheses (what we expect if the size cue is real):**
  1. Arm R, clean, C: real photos resized to 256 px (ADM, GLIDE, VQDM) and 128 px (BigGAN) are called fake more often: FPR at `t_95` at least 10% on each of the four.
  2. Arm R, clean, C: the mean accuracy at `t_95` on ADM, GLIDE, VQDM and BigGAN falls by at least 5 points when the real photos have the fakes' size.
  3. Arm R, JPEG 50, C: with real photos at the fakes' size, the JPEG 50 gain on ADM, GLIDE and VQDM (native mean +21.6) shrinks to less than half.
  4. Arm F, C: with the fakes of ADM, GLIDE and VQDM at 375 px, the JPEG 50 gain in TPR at `t_95` shrinks to less than half of the gain at their own size.
  5. Arm R, clean, C: real photos resized to 512 px (SD v1.4, SD v1.5, Wukong; the size of the training fakes) reach an FPR at `t_95` above 10%. Least sure of the five.
  6. Model B depends less on size: its mean change in FPR at `t_95` in arm R (clean, 8 generators, in absolute points) is less than half of Model C's.
  7. If 1 to 3 hold, Model C's gain from `t_95` on ADM, GLIDE, VQDM and BigGAN (F11, K7) partly rests on the size gap; a note goes into F11 and K7.

## 2026-12-20: Error analysis, tag list and samples of 60 for tagging by hand
- Nadeen asked for a short fixed tag list and, for a sheet with more than 60 rows, a sample of 60 drawn with seed 42. Both sheets are longer (2a `extra/tags.csv` 300 rows, 2b `genimage/tags.csv` 447 rows). No tag had been filled in.
- New step `error_analysis.py sample` writes `tags_sample.csv` in each part; `count` uses it, re-weighted. 2a: only COCO photos (Model C has no miss on the fakes): all 23 false alarms + 37 of the 177 other COCO photos (weight 177/37). 2b: 15 rows from each of shared false alarms (of 27), shared misses (of 100 in the sheet), real comparison (of 160), fake comparison (of 160); weight = sheet weight x stratum size / 15. Weight sums: false alarms 27.0 (all 27 shared), real comparison 7,970 (true 7,973), misses 1,738 (true 1,689).
- Tag list, changed after the export: real `black_and_white`, `filter_or_edit`, `studio_or_product`, `close_up_or_pattern`, `night_or_low_light`, `text_or_document`, `other`; fake `illustration_or_art`, `smooth_or_low_detail`, `visible_artifacts`, `faces`, `text_in_image`, `other`. `night_or_low_light` and `text_or_document` are kept because the 2a hypothesis names them; the other real tags come from the first look at the contact sheets, so their rates are exploratory. `portrait_blur` and `screenshot` go back in with the phone photos (the hypothesis also names `screenshot`).

## 2026-12-20: Size test, timing (no result seen)
- `size_test.py --timing 32` (512 images, 2 conditions, Models B and C, batch 16): 63.7 s with 4 workers = 0.124 s per image, so about 33 minutes for all 16,000 images; with 8 workers slower (0.191 s per image). At most 2.39 GB of GPU memory.
- By the rule written in the plan, the run uses 500 images per generator and arm (seed 42). That is still about 17 minutes of scoring plus about 2 minutes for starting workers and the check, so over the 15-minute limit: asked Nadeen before running.
- Nadeen's answer: run all 1,000 images per generator and arm, so the size test matches every other table (this replaces the 500 rule of the plan; decided before any result was seen). Estimate about 35 minutes.

## 2026-12-20: Error analysis, numbered contact sheets for tagging
- New step `error_analysis.py sheets`: one contact sheet per `tags_sample.csv` (60 images, 10 x 6), the number above each image = its row in the CSV (1 = first row below the header). Labels show only real or fake (and the generator for 2b), not whether the image is an error; the order follows the CSV, which is grouped by stratum.
- 2a sheet (real COCO photos): `extra_test/Real_private/error_analysis/extra/tags_sample_sheet.jpg`, not in git. 2b sheet: `results/error_analysis/genimage/tags_sample_sheet.jpg`. Nadeen tags 2a, Ali tags 2b.

## 2026-12-20: Size test for Model C, results
- Run: `size_test.py --per-class 1000`, 16,000 resized images x 2 conditions, Models B and C, 25.0 minutes (batch 16, 4 workers). `experiment.yaml` says `git_commit: 4b289b3-dirty`: the uncommitted changes were the line endings of T1-T6 and `src/report_experiments.py` (T9 parts, not used by the run); `scripts/size_test.py` is unchanged since `8689716`. Check at own size against Experiment 3: largest difference B 0.0044, C 0.0078.
- Model C, mean over the 7 unseen generators, own size -> resized: arm R clean accuracy at `t_95` 81.2 -> 71.4, FPR 4.6 -> 24.1, AP 90.9 -> 82.6; arm F clean 81.2 -> 63.4, TPR 67.0 -> 31.4, AP 90.9 -> 77.6; arm F JPEG 50 91.9 -> 57.0, AP 97.1 -> 68.9.
- Biggest effects at 512 px, the size of the training fakes: real photos resized to 512 px are called fake 44% of the time (SD v1.4, SD v1.5, Wukong: 44.2, 43.7, 44.4); SD v1.4 fakes resized from 512 to 375 px are caught 56.6% (from 100.0), median logit 8.0 -> -7.4. Real photos resized to 1024 px: FPR 26.9.
- Hypotheses: 1 holds (FPR ADM 11.8, GLIDE 10.3, VQDM 10.7, BigGAN 20.8; three of them only just over 10). 2 wrong as written: -4.3 points (69.8 -> 65.5; BigGAN -8.1, ADM -3.4, GLIDE -2.9, VQDM -2.9), though AP falls 84.5 -> 71.7. 3 wrong: with real photos at the fakes' size the JPEG 50 gain on ADM, GLIDE, VQDM is still +15.1 (native +21.6), but it comes with FPR 24.3% instead of 5%. 4 holds: with the fakes at 375 px the JPEG 50 change in TPR is -5.0 (native +43.5). 5 holds (FPR 44%). 6 holds: B's mean absolute FPR change in arm R clean is 6.7 points, C's 22.1; but B also calls 20% of real photos fake at 512 px, and B's accuracy on BigGAN rises 59.8 -> 80.8 when the BigGAN fakes are enlarged to 375 px.
- 7: the condition "1 to 3 hold" is met only partly (1 yes, 2 just missed, 3 no). Nadeen asked for the note if the size cue is confirmed; the cue is confirmed for C (1, 4, 5), so the notes go into F11 and K7, with the measured size of the effect: about a fifth of C's `t_95` gain on ADM, GLIDE, VQDM and BigGAN (4.3 of 19.6 points) is lost when the real photos have the fakes' size.

## 2026-12-20: Error analysis, tagging made blind to the group (before any tag was filled in)
- Problem (Nadeen): `tags_sample.csv` was ordered by stratum and held the group, logits and weights, so the row order showed which images were errors; this can bias the tagging.
- `error_analysis.py sample` now shuffles the same 60 rows per part (separate seed-42 generator, so the rows drawn are unchanged: checked, same paths and weights) and numbers them (`row`). `tags_sample.csv` keeps only `row`, `kind` and the tag columns. `tags_sample_key.csv` next to it holds path, set or generator, the group (`error_C` / `sample`), logits, stratum sizes and weights. The path and generator are hidden too: in 2b the path names the generator folder, and most shared misses come from ADM, VQDM and BigGAN.
- `count` joins the key back in by `row`; tested on a copy with made-up tags and reversed row order (weighted rate equal to a hand calculation). Re-running `sample` keeps filled tags (matched by path through the key; tested). Both numbered sheets were redrawn in the shuffled order, labelled only with the number and real or fake.
- Limit noted in the write-up: other files (key, `tags.csv`, `errors.csv`, the export's contact sheets) still show the group; taggers do not open them while tagging. Nadeen may have seen the COCO false-alarm sheet of the export before.

## 2026-12-20: Experiment 1 and 2a with object-centred COCO photos, plan and hypotheses, written before the run
- **Why:** there is no time to collect phone photos (Nadeen). They are replaced by object-centred COCO val2017 photos of the same subjects as our fakes, as a third real set next to RealCOCO (200 random COCO photos, everyday scenes) and RealImageNet (content control).
- **Selection** (`scripts/sample_coco_object.py`, uses no model output): our 50 fake subjects (from the ChatGPT file names; Gemini follows the same numbers, checked by eye) mapped to COCO categories, the rest listed as unmatched (`results/extra_test/coco_subject_mapping.csv`); 32 of each tool's 50 images show a matched subject, 28 COCO categories. A val2017 photo is a candidate when its largest annotated object (mask area, any category, no tie) is of a mapped category, not a crowd region, and covers at least 25% of the image; photos already in RealCOCO are left out. Up to 200 drawn with seed 42, equal quota per category (a category with fewer candidates gives all it has). Folder `extra_test/RealCOCO_object` (not in git). Annotations: `extra_test/RealCOCO_annotations/` (not in git).
- **Run:** `extra_test.py` with RealCOCO_object added (it replaces `extra_test/Real`, the phone-photo folder, in the default list); only the new photos are scored. Then `error_analysis.py export --part extra`. Thresholds from the real holdout only, as before. The 60-row tagging sample of 2a is not changed (it was drawn from RealCOCO and is about to be tagged); the new set's errors are listed and shown in contact sheets, not tagged.
- **Reference values (T7, at `t_95`):** FPR on RealCOCO 8% (A) to 14% (D v2), C 12%; on the ImageNet control 3% (C) to 10% (B + aug). TPR at 5% FPR against RealCOCO: A 62-64%, CLIP models 78-98%.
- **Hypotheses:**
  1. `t_95` does not hold on the object-centred COCO photos either: for at least 5 of the 7 models the 95% Wilson interval of the FPR at `t_95` lies above 5%.
  2. Content explains little of the COCO false alarms: for every model, the FPR at `t_95` on RealCOCO_object is within 5 points of that on RealCOCO.
  3. Model C: FPR at `t_95` on RealCOCO_object at least 8% (ImageNet control: 3%), because the photos come from another source with another size (COCO about 640 x 480, ImageNet holdout about 500 x 375).
  4. TPR at 5% FPR against RealCOCO_object is within 10 points of that against RealCOCO for every model and tool, and Model A stays the lowest.
  5. (2a) Fewer than a third of Model C's false alarms on RealCOCO_object are also false alarms of A and B (on RealCOCO: 3 of 23).

## 2026-12-20: Experiment 1 and 2a with object-centred COCO photos, results
- **Mapping and selection** (`sample_coco_object.py`): 32 of the 50 subjects map to 28 COCO categories; 18 have no clear COCO match (goldfish, teapot, lemon, pomegranate, strawberry, pineapple, bell pepper, cucumber, cabbage, cauliflower, baguette, frying pan, washing machine, sunglasses, running shoe, lamp, mosque, fountain). 366 val2017 photos pass the rule; 200 drawn over 25 categories (backpack, bottle and mouse have no candidate: never the largest object at 25% or more). Car 14; motorcycle, bus, bench, cat, dog, pizza, chair, laptop, refrigerator 13 each; the rest fewer. Object share 25-93% (51 of 200 at 50% or more); median size 640 x 480, the same as RealCOCO.
- **Run:** `extra_test.py` (only the 200 new photos scored), then `error_analysis.py export --part extra`. `experiment.yaml` says `git_commit: e321a0b-dirty`: the uncommitted changes were the new set in `scripts/extra_test.py`, `scripts/sample_coco_object.py`, the T7 caption and the line endings of T1-T6.
- **FPR at `t_95`** (object-centred / random COCO / ImageNet, %): A 6.5 / 8.0 / 5.5; B 5.0 / 11.0 / 7.5; C 7.5 / 11.5 / 3.0; D v1 5.5 / 11.0 / 8.5; D v2 7.0 / 14.0 / 7.0; D v2 + aug 4.5 / 13.5 / 8.5; B + aug 5.0 / 12.0 / 9.5. No 95% Wilson interval on the object-centred set lies above 5%.
- **TPR at 5% FPR against the object-centred set** (ChatGPT / Gemini, %): A 62 / 54, B 100 / 98, C 98 / 100, D v1 100 / 96, D v2 96 / 90, D v2 + aug 98 / 96, B + aug 100 / 100. AP is higher than against random COCO for all 14 model-tool pairs. Model C's median logit on the object-centred set -8.80 (random COCO -8.70, ImageNet -8.97).
- **2a:** Model C calls 15 of the 200 fake, A 13, B 10; of C's 15, A shares 2, B 2, all three 0. C's 15 are spread over 11 categories (at most 3, bench). The occlusion maps of the 10 false alarms farthest from `t_95` now come from both sets (7 random COCO, 3 object-centred). The 60-row tagging sample is unchanged.
- **Hypotheses:**
  1. Wrong: no model's interval lies above 5% (the point FPR is 4.5% to 7.5%).
  2. Wrong for 5 of 7: only A (-1.5) and C (-4.0) are within 5 points; B -6.0, D v1 -5.5, D v2 -7.0, D v2 + aug -9.0, B + aug -7.0.
  3. Wrong, just: 7.5% (8% was the bar).
  4. Wrong for 3 of 14 pairs, all on Gemini (D v1 +18, B +12, D v2 +12 points over random COCO); the other 11 within 10 points. A stays the lowest: holds.
  5. Holds: 0 of 15.
- **Reading:** the object-centred photos have the source and size of random COCO but the content of our fakes, and their FPR is about half of random COCO's for 5 of 7 models. So much of the extra false alarms on random COCO comes from the content (busy everyday scenes), not from the source or the size. `t_95` carries over to object-centred web photos. F11, F12, F13, K7, K10, K11, T7 and the write-ups were updated; the docs say that the phone photos were replaced by this set and why.

## 2026-12-20: Error analysis, tags and error rate per tag
- **Who tagged:** a vision-language model in a separate session, not the authors (no time). For it, the 60 images of each `tags_sample.csv` were copied to `tag_images/<part>/001.jpg` ... `060.jpg` (git-ignored; JPEGs copied without re-encoding with metadata removed, pixels checked unchanged; the 30 PNG fakes of 2b saved as JPEG 95), with `blank.csv` (row, kind, reviewed, tag columns only) and `TAGGING_GUIDE.md` (one-line definition per tag; 1 if clearly applies, else empty; several or none allowed). It saw no path, generator, group, logit or weight.
- **Checks of the filled sheets** (counted from the files): 60 rows each, rows 1-60 once, `kind` equal to the sample, every row reviewed, only `1` or empty, no tag of the wrong class. 2b has 30 real and 30 fake rows; the session's own message said 31/29, which was wrong. Tags copied into both `tags_sample.csv` by row.
- **Spot-check:** 10 rows per sample at random (seed 7; rows 4, 14, 19, 32, 33, 37, 44, 48, 49, 54 in both), checked by eye by Nadeen: 0 of 20 corrected.
- **Code:** `count` now adds "(all reviewed)" and "(no tag)" rows and a 95% Wilson interval on the Kish effective sample size for weighted rates; its printout gave the larger of the real and fake counts as "rows reviewed" (30 for 2b) and now gives both. T8 got parts c (2a) and d (2b); the old single tag part had a column named "Part" that broke `make_report.py`.
- **2a (random COCO, Model C at `t_95`):** black-and-white or edited photos: 15 of C's 23 false alarms against 1 of 37 other photos (Fisher p = 1e-7); re-weighted rate 75.8% (45.5-92.2) against 4.4% (1.1-15.9) for the rest, 11.5% overall. `black_and_white` 5 of 5, `filter_or_edit` 11 of 12. Hypothesis (text, screenshot or night above 12%): not shown, 17.3% (3.1-58.1) on 8 photos; `screenshot` not in the list. The black-and-white and edit pattern was first seen by eye on these photos, so this confirms it blind but is not a test on new photos.
- **2b:** real photos called fake by all three: black-and-white or edited 8 of 15 against 3 of 15 comparison photos (p = 0.13), close-up 7 against 4 (p = 0.45). Fakes missed by all three: `smooth_or_low_detail` 9 against 6 (p = 0.47), `visible_artifacts` 4 against 5. No significant tag. Limit: image size hints at the generator, and so at the group, in 2b.
- **Outputs:** `results/error_analysis/tag_counts.csv`, T8 parts c and d, F13, K11 (and a conclusion line), `docs/experiments/E_error_analysis.md`, README step 14.
