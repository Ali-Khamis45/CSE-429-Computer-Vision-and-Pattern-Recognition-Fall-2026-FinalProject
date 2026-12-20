# Findings: our results next to what the papers claim

This file is written by hand and updated after every new experiment. The numbers come from the generated tables in `results/tables/` (T1 to T6, and T7 to T10 for the later experiments) and from the run folders in `runs/`. Each later experiment also has a write-up in `docs/experiments/`.

**Setup of every result of ours.** Trained on Stable Diffusion v1.4 only (18,000 real + 18,000 fake images; 2,000 + 2,000 more as holdout). Tested on the val images of 8 generators, 1,000 real + 1,000 fake each. Unless a finding says otherwise, the `jpeg` protocol is used: every image, real and fake, is re-encoded to JPEG quality 95 before it reaches a model. Accuracy uses a threshold of 0.5 (F11 looks at other thresholds). Every setting was chosen on the holdout, never on the test generators.

**Noise.** With 2,000 test images per generator, a difference of about 2 points on one generator is noise. Every model was trained once, with one seed (exception: F14 trains Model B again with 3 seeds per training size).

**Where the paper claims were read.**
- Kuturin et al., CausalCLIP (Liu et al.), DeeCLIP and our own proposal: the PDFs in `docs_imp/`. Page numbers are PDF pages.
- Ojha et al., Wang et al. and GenImage (Zhu et al.): the arXiv abstract page and the HTML version of the arXiv paper (ar5iv). That version has no page numbers, so sections and tables are given. The quotes and table numbers were taken from the HTML text by a fetch tool; **check them against the PDF by eye before they go into the final report.** Exception: where a page number is given for one of these three papers (F11, and GenImage Table 3 in F2), the passage was read in the text of the arXiv PDF, and the page is a page of that PDF.
- Adebayo et al. (F9): the arXiv abstract page, the HTML version of the arXiv paper (ar5iv) and the NeurIPS proceedings page. No page numbers, so sections are given. **Check against the PDF by eye before the final report.**
- "Not found in the paper" means we searched the text and did not find the statement.

## Overview

| # | Finding | Verdict |
|---|---|---|
| F1 | Removing the file-format difference costs the linear probe 4.4 points of mean accuracy, up to 15 on one generator | Partly confirmed |
| F2 | A CNN trained on one generator calls the fakes of most other generators "real" | Confirmed |
| F3 | Frozen CLIP features carry over to unseen generators better than the CNN | Confirmed |
| F4 | Our UnivFD-style baseline is about 10 accuracy points above the published UnivFD numbers | Partly confirmed |
| F5 | The gains of CausalCLIP do not appear under our protocol | Not reproduced |
| F6 | Blur + JPEG augmentation did not help, and cost 11 points on GLIDE | Partly confirmed |
| F7 | Which generators are easy and which are hard | Partly confirmed |
| F8 | LoRA on CLIP (Model C) raises average precision on unseen generators but lowers accuracy at the fixed threshold | Partly confirmed |
| F9 | Only occlusion maps pass the deletion test; Grad-CAM and attention rollout show no advantage over a random map, and rollout is the same for two different detectors | Partly confirmed |
| F10 | Under JPEG 50 and blur, Model B loses 8 to 15 points and blur makes a third of real photos look fake; Model A hardly moves; Model C even gains, but its scores follow image size (confirmed by a size test), so the gain is not robustness | Partly confirmed |
| F11 | A threshold set from real holdout images only lifts Model C from 66.6% to 81.2% on the unseen generators; it does not help the ResNet-50; about a fifth of the gain on ADM, GLIDE, VQDM and BigGAN rests on image size | Partly confirmed |
| F12 | On random COCO photos (scenes) the real-only threshold `t_95` calls 8% to 14% fake, not 5%; on object-centred COCO photos of our subjects 4.5% to 7.5% (intervals include 5%); the CLIP models separate our ChatGPT and Gemini images from COCO and ImageNet photos well, but the style of the fakes is not controlled | Partly confirmed |
| F13 | Most misses on the hard generators are shared by A, B and C (73% of C's); false alarms are mostly model-specific (27 shared of 8,000 real photos); Model C's COCO false alarms are mostly black-and-white or edited photos (15 of 23) | No claim found in the papers (our own result) |
| F14 | Model B learns SD v1.4 from 1,000 images per class; more SD v1.4 data still helps the unseen generators, but accuracy at 0.5 hides it | No claim found in the papers (our own result) |

---

## F1. File-format shortcut

**1. Finding.** When real and fake images are brought to the same file format, the linear probe loses 4.4 points of mean accuracy, and almost all of the loss is on the low-resolution generators (BigGAN -15.4, VQDM -11.2).

**2. What the paper says.** Kuturin et al. 2026, Section 2 (Related Work), p. 2: "Common corpora store real images as JPEG and generated ones as PNG, so a detector partly solves 'guess the format'." The authors cite earlier work for this and state in Section 1 (p. 2) that they do not claim to have discovered format bias. On their own data (real = WebP, generated = JPEG) their best model falls from 0.9999 to 0.7254 PR-AUC once the generated images are re-encoded to the format of the real ones (Section 3.4, p. 3). They also report that fixing one class only moves the shortcut instead of removing it, and that one identical final encode for both classes equalises the last step only (Abstract, p. 1).

**3. Our evidence.** Table `T1_format_shortcut`, Model B (linear probe) trained and tested on each variant.

| Variant | mean accuracy | mean AP | BigGAN | VQDM | GLIDE | ADM |
|---|---:|---:|---:|---:|---:|---:|
| `orig` (files as they are) | 82.3 | 92.8 | 71.9 | 67.7 | 86.4 | 63.4 |
| `res_only` (all 256 px, no JPEG step) | 81.3 | 91.5 | 69.8 | 63.5 | 83.9 | 63.9 |
| `jpeg` (JPEG step) | 77.9 | 88.4 | 56.5 | 56.5 | 79.9 | 59.6 |
| `jpeg_res` (256 px, then JPEG step) | 77.5 | 87.8 | 55.9 | 60.9 | 76.0 | 67.8 |

- The JPEG step costs 4.4 points of mean accuracy at original sizes (82.3 -> 77.9) and 3.8 when all images are 256 px (81.3 -> 77.5). Making the resolution equal costs 1.0 or less.
- At original sizes, the four generators of 512 px or more (Midjourney, SD v1.4, SD v1.5, Wukong) change by 1 point or less with the JPEG step.
- Runs: `20261210-2123_linearprobe_orig`, `20261210-2203_linearprobe_res_only`, `20261210-2114_linearprobe_jpeg`, `20261210-2124_linearprobe_jpeg_res`.

**4. Verdict.** Partly confirmed. The direction matches the paper: scores fall when both classes get the same format. We cannot show that the lost part was a format shortcut.

**5. Explanation.** In GenImage the real images are JPEG files and the fake ones PNG files. A probe trained on such data can learn "JPEG traces = real". Passing every image through the same JPEG step takes that cue away. Hypothesis: on the large generators other cues are strong enough, so nothing is lost; on BigGAN and VQDM the format cue was doing much of the work. A second hypothesis explains the same numbers: JPEG compression also wipes out fine generator traces, and those may be what the probe used on the small generators. One operation removes both, so our four variants cannot tell the two apart.

**6. Caveats.**
- Noise: about 2 points per generator. ADM and VQDM do not behave the same way in both comparisons (ADM: -3.8 at original size, +3.8 at 256 px), so only BigGAN and the mean are safe to read.
- Each variant changes the training images and the test images, so a change can come from either side.
- Our JPEG step equalises only the last encode. Real images have then been compressed twice and fake ones once. Kuturin et al. warn about exactly this kind of leftover cue (Appendix, "Storage format as a leakage channel", p. 13) and suggest a random shift of 0 to 7 pixels before encoding, which they did not run. We did not use it either, so a format cue may still be present in `jpeg` (hypothesis, not tested).
- The paper measures PR-AUC on marketplace photos with WebP and JPEG; we measure accuracy on GenImage with JPEG and PNG. The sizes of the two effects cannot be compared.

---

## F2. A CNN trained on one generator fails on other generators

**1. Finding.** The ResNet-50 trained on SD v1.4 (Model A) is at 50% accuracy on ADM, GLIDE, VQDM and BigGAN, because it calls almost all of their fake images "real".

**2. What the papers say.**
- Ojha et al. 2023, Abstract: when a network is trained for real-vs-fake classification, "the real class becomes a 'sink' class holding anything that is not fake", and this includes generated images from models that were not seen in training. Their Table 1 (Section 3.2) shows it for a ResNet-50 trained on ProGAN: on latent diffusion (LDM) it gets 99.61% of the real images right and 3.05% of the fake ones; on guided diffusion 99.14% and 4.67%; on DALL-E 99.61% and 4.9%.
- Zhu et al. 2023 (GenImage), Table 3 (p. 6 of the arXiv PDF; this row is also in our `T2_main` as a published row): a ResNet-50 trained on SD V1.4 reaches 99.9% on SD V1.4, 99.7% on SD V1.5 and 98.2% on Wukong, but 54.9% on Midjourney, 53.5% on ADM, 61.9% on GLIDE, 56.6% on VQDM and 52.0% on BigGAN (average 72.1%).
- Wang et al. 2020 claim something narrower, and it should not be stretched. Abstract: a ResNet-50 trained on ProGAN alone "is able to generalize surprisingly well" to other generators. This holds for the 11 CNN-based generators they tested, with 720,000 training images and with blur and JPEG augmentation (Section 4.1). No diffusion model is tested. Section 4.5 limits the claim to future generators that "use similar underlying building blocks", and Section 5 adds that "this does not mean that the current situation will persist."

**3. Our evidence.** Table `T2_main`, row A, and the per-image scores in `runs/20261211-0616_resnet50_jpeg/predictions/`.

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A, accuracy | 66.2 | 99.1 | 98.7 | 49.5 | 50.3 | 97.0 | 49.5 | 49.4 | 70.0 |
| GenImage Table 3, ResNet-50 | 54.9 | 99.9 | 99.7 | 53.5 | 61.9 | 98.2 | 56.6 | 52.0 | 72.1 |
| Model A, real images right | 98.6 | 98.9 | 98.8 | 98.6 | 98.9 | 98.9 | 98.9 | 98.8 | |
| Model A, fake images right | 33.8 | 99.2 | 98.6 | 0.4 | 1.7 | 95.2 | 0.2 | 0.0 | |

Run: `20261211-0616_resnet50_jpeg` (holdout accuracy 98.95%, best epoch 9 of 10).

Model C (CLIP + LoRA, also trained on the images) shows the same pattern in accuracy: 0% to 1.2% of the fakes of ADM, GLIDE, VQDM and BigGAN are detected. Its ranking is still good, though; see F8.

**4. Verdict.** Confirmed, for the sink-class claim of Ojha et al. and for the cross-generator table of GenImage. The claim of Wang et al. was not tested: we have no ProGAN-trained model and no GAN-only test set.

**5. Explanation.** The network only has to separate SD v1.4 images from real photos, so it learns what SD v1.4 output looks like. An image without those traces is "real" to it, whether it is a photo or the output of a different generator. That is the sink class of Ojha et al.: 99% of real images right, 0% to 2% of the fakes of ADM, GLIDE, VQDM and BigGAN. SD v1.5 and Wukong are detected because their images carry traces close to those of SD v1.4 (GenImage, Section 4.4, puts these three together as models "with similar architectures"). Our result does not contradict Wang et al.: their claim is about generators built from similar parts, and the generators that fail here are of other kinds.

**6. Caveats.**
- Noise: about 2 points per generator; the differences here are far larger.
- Against GenImage Table 3 our setup differs: we use the JPEG step, 36,000 training images and ImageNet weights as the starting point. GenImage trains on its SD V1.4 training subset, mentions no format step, and says of its backbones "We train them from scratch for binary classification" (Section 3.2, p. 5); it gives no image size, augmentation or optimizer. Midjourney (66.2 against 54.9) and GLIDE (50.3 against 61.9) differ by more than noise; we did not look into why.
- Against Ojha et al. the training generator differs (SD v1.4 here, ProGAN there) and so do the test generators. The pattern is the same, the numbers are not comparable.
- Model A was trained without blur or JPEG augmentation and with one seed.
- For ADM, VQDM and BigGAN the average precision is below 50% (46% to 48%), so a different threshold would not help. For Midjourney it would (AP 86.9%, accuracy 66.2%). F11 tests this: with a threshold set from real holdout images, Model A goes from 66.2% to 75.9% on Midjourney and stays at 49% to 51% on ADM, GLIDE, VQDM and BigGAN.

---

## F3. Frozen CLIP features carry over better than a CNN

**1. Finding.** A linear layer on frozen CLIP features (Model B) is 9 points more accurate on the 7 unseen generators than the fine-tuned ResNet-50 (Model A), although it fits the training generator less well.

**2. What the paper says.** Ojha et al. 2023 propose to classify in the feature space of a model that was not trained for the task: the last layer of the CLIP ViT-L/14 image encoder, kept frozen, with nearest neighbour or a single linear layer on top (Section 4). The Abstract reports for nearest neighbour an improvement of "+15.07 mAP and +25.90% acc when tested on unseen diffusion and autoregressive models". Section 1 gives +19.49 mAP and +23.39% accuracy for the linear layer. Their models are trained on ProGAN (720,000 images, Section 3.1).

**3. Our evidence.** Tables `T2_main` and `T3_main_ap`, rows A and B.

| | holdout accuracy | mean accuracy (8) | mean AP (8) | unseen accuracy (7) | unseen AP (7) |
|---|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 98.95 | 70.0 | 73.4 | 65.8 | 69.6 |
| B: linear probe on frozen CLIP | 97.80 | 77.9 | 88.4 | 75.1 | 86.8 |
| B minus A | -1.15 | +7.9 | +15.0 | +9.3 | +17.2 |

- Per generator, B minus A in accuracy: GLIDE +29.6, Midjourney +19.3, ADM +10.1, BigGAN +7.1, VQDM +7.0; SD v1.5 -1.7, SD v1.4 -1.9, Wukong -6.2.
- Runs: `20261211-0616_resnet50_jpeg` (A), `20261210-2114_linearprobe_jpeg` (B). The unseen means are in each run's `metrics.json` (`mean_unseen`).

**4. Verdict.** Confirmed in direction. The gain in AP (+17 on unseen generators) is of the size the paper reports; the gain in accuracy (+9) is smaller than the paper's (+23 to +26).

**5. Explanation.** CLIP was trained on a very large set of images for a different task and is not changed here, so its features cannot specialise in SD v1.4 traces. The linear layer can only weigh features that already exist. The ResNet-50 changes all of its weights and builds features for exactly one generator (see F2). This is the argument of Ojha et al., and our two models behave as it predicts: A is better on SD v1.4 and its two close relatives, B is better everywhere else.

**6. Caveats.**
- "Better" is not "good": Model B is still at 56.5% on VQDM and BigGAN and 59.6% on ADM.
- Different training data from the paper (SD v1.4 with 36,000 images here, ProGAN with 720,000 there) and different test generators, so the sizes of the gains are not a like-for-like comparison.
- The two models differ in more than the features: ResNet-50 against ViT-L/14, 224 px random crops against the CLIP preprocess, ImageNet against CLIP pretraining. We compare two complete recipes, not one factor.
- One seed each; noise about 2 points per generator.

---

## F4. Our UnivFD-style baseline against the published UnivFD numbers

**1. Finding.** Our linear probe (Model B) is 9.9 points above the UnivFD row of the CausalCLIP paper in accuracy, and 3.2 points above it in average precision, on the 7 generators both report.

**2. What the paper says.** Liu et al. 2026 (CausalCLIP), Table 2 (accuracy) and Table 1 (AP), row "Univfd", trained on GenImage SD v1.4: accuracy 71.6 / 83.5 / 84.8 / 53.4 / 75.3 / 73.5 / 55.1 and AP 91.1 / 96.0 / 96.3 / 66.3 / 93.7 / 91.0 / 74.5 for Midjourney / SD v1.4 / SD v1.5 / ADM / GLIDE / Wukong / VQDM. The training set is "32k high-quality generated images from Stable Diffusion v1.4", paired with real images (p. 4), and inputs are center-cropped to 224 x 224 (Implementation Details, p. 5). How the UnivFD baseline itself was trained: not found in the paper.

**3. Our evidence.** Tables `T2_main` and `T3_main_ap`. Means over the 7 shared generators, computed by us for every row.

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | mean of 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UnivFD (published), accuracy | 71.6 | 83.5 | 84.8 | 53.4 | 75.3 | 73.5 | 55.1 | 71.0 |
| Model B, accuracy | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 80.9 |
| UnivFD (published), AP | 91.1 | 96.0 | 96.3 | 66.3 | 93.7 | 91.0 | 74.5 | 87.0 |
| Model B, AP | 95.7 | 99.5 | 99.5 | 75.0 | 92.5 | 97.2 | 72.5 | 90.2 |

Without the JPEG step (`orig`, closer to the paper's setup) Model B is higher still: 83.8% accuracy and 93.2% AP on the same 7 generators (computed from the `orig` rows of table `T1_format_shortcut`). Runs: `20261210-2114_linearprobe_jpeg`, `20261210-2123_linearprobe_orig`.

**4. Verdict.** Partly confirmed. The AP values are close and both rows order the generators the same way (SD v1.4 and v1.5 on top, ADM and VQDM at the bottom). The accuracy values are not matched.

**5. Explanation.** Hypotheses, none tested.
- The published row has 83.5% accuracy on SD v1.4, its own training generator, with an AP of 96.0%. A high AP with a low accuracy points to a decision threshold that sits in the wrong place, or to a linear layer that was not trained to the end. In our runs a linear layer on these features under-trains at learning rate 1e-4 (holdout 94.8% in the D v2 runs) and needs 1e-2 (holdout 98.4%).
- AP does not depend on the threshold, and there the two rows differ by 3.2 points only. That fits the first hypothesis.
- The training sets differ (32,000 generated images there, 18,000 here), and the baseline may have been trained with augmentation, as in the original UnivFD paper (Ojha et al., Section 6.7, trains the linear layer with blur + JPEG augmentation). Our augmented run (B + aug) is 1.4 points below B in accuracy.

**6. Caveats.**
- The comparison is with a baseline row in another paper, not with the UnivFD authors' own numbers (their paper trains on ProGAN).
- Setup differences: the JPEG step (ours only), the amount of training data, the test images (we use 1,000 + 1,000 of the GenImage val images per generator).
- The paper's BigGAN column is a different test set (ForenSynths), so it is left out.
- Noise: about 2 points per generator.

---

## F5. The gains of CausalCLIP are not reproduced

**1. Finding.** Our three versions of the CausalCLIP method (D v1, D v2, D v2 + aug) are within 0.8 points of the plain linear probe in mean accuracy over our 8 generators; the paper reports 20 points more than its UnivFD baseline on the same 7 generators.

**2. What the paper says.** Liu et al. 2026, Abstract (p. 1): on unseen generators the method achieves "improvements of 6.83% in accuracy and 4.06% in average precision over state-of-the-art methods." Tables 2 and 1, row "Ours", trained on GenImage SD v1.4: accuracy 80.7 / 99.8 / 99.6 / 78.0 / 89.2 / 99.1 / 90.7 and AP 98.2 / 100.0 / 100.0 / 95.4 / 99.5 / 100.0 / 98.8 on the 7 generators we share. The method is a per-image mask on the frozen CLIP embedding, an adversary on the masked-out part, a sparsity + HSIC loss and a consistency loss. The paper gives Adam, learning rate 1e-4, batch size 256 and early stopping (p. 5). Loss weights, temperature, drop probability, network sizes and the augmentation shown in its Figure 2: not found in the paper.

**3. Our evidence.** Tables `T2_main`, `T3_main_ap` and `T4_d_settings`.

| | mean accuracy of 7 | mean AP of 7 | mean accuracy of 8 | mean AP of 8 |
|---|---:|---:|---:|---:|
| B: linear probe | 80.9 | 90.2 | 77.9 | 88.4 |
| D v1 (simplified mask) | 80.8 | 90.0 | 77.5 | 87.4 |
| D v2 (as in the paper) | 80.3 | 88.6 | 77.6 | 86.9 |
| D v2 + aug | 79.4 | 90.0 | 77.1 | 88.6 |
| UnivFD (published) | 71.0 | 87.0 | | |
| CausalCLIP (published) | 91.0 | 98.8 | | |

- 18 settings were tried for D v1, 15 for D v2 and 6 for D v2 + aug. The 15 D v2 settings lie between 76.6% and 78.2% mean accuracy.
- In the D v2 runs the adversary still reads the label from the masked-out part with 72% to 99% holdout accuracy, in every run but one.
- Main-table runs: `20261210-2140_causalmask_jpeg-2`, `20261210-2225_causalclip_jpeg`, `20261210-2245_causalclip-aug_jpeg`.

**4. Verdict.** Not reproduced.

**5. Explanation.** We do not know why. Hypotheses, none tested on its own:
- The paper mentions no control for the file format. For Model B the JPEG step is worth about 3 points on these 7 generators (83.8% without, 80.9% with). We never ran D v2 without it.
- The method needs a masked-out part without label information. In our runs the adversary never reached that, so the split into "causal" and "non-causal" features did not happen.
- With a strong sparsity weight the mask keeps about 1% of the 768 dimensions and the holdout accuracy is still 98%. SD v1.4 alone may be too easy to force features that work elsewhere. This cannot be the whole reason, because the published row is trained on SD v1.4 too.
- Parts of the method are not specified (see point 2), so our version may differ from the authors' in ways that matter.

**6. Caveats.**
- Our loss weights are guesses, tried one value at a time. A setting that works may exist outside what we tried.
- The learning rate is 1e-2, chosen on the holdout; with the paper's 1e-4 the holdout accuracy was 94.8%.
- D v2 + aug uses a different setting from D v2, because the D v2 setting did not train with augmentation (holdout 79.6%).
- The published rows come from the paper's setup (no JPEG step mentioned, 32,000 generated training images). They are a rough reference, not a like-for-like comparison.
- Noise: about 2 points per generator. The differences among our own rows are inside it.

---

## F6. Blur + JPEG augmentation did not help, and hurt GLIDE

**1. Finding.** Training with the blur + JPEG augmentation of Wang et al. changes the mean accuracy by -1.4 (Model B) and -0.5 (Model D v2), and costs both models about 11 points on GLIDE.

**2. What the paper says.** Wang et al. 2020, Section 4.1: images are blurred with 50% probability (sigma uniform in [0, 3]) and JPEG-compressed with 50% probability (quality 30 to 100). Section 4.2 has the heading "Augmentation (usually) improves generalization". The caption of Figure 2 says: "In general, training with augmentation helps performance. Notable exceptions are super-resolution and DeepFake." In their Table 2 the AP on the super-resolution model SAN falls from 93.6 without augmentation to 63.9 with Blur+JPEG (0.5), and on DeepFake from 98.2 to 66.3. Their reason for SAN (Section 4.2): for a super-resolution model, "only high-frequency components can differentiate between real and fake images." The same section reports that augmented models are more robust to blur and JPEG applied at test time.

**3. Our evidence.** Tables `T2_main` and `T3_main_ap`.

| | mean accuracy | mean AP | GLIDE accuracy | GLIDE AP |
|---|---:|---:|---:|---:|
| B | 77.9 | 88.4 | 79.9 | 92.5 |
| B + aug | 76.5 | 87.9 | 69.2 | 85.7 |
| D v2 | 77.6 | 86.9 | 75.6 | 87.1 |
| D v2 + aug | 77.1 | 88.6 | 64.9 | 83.1 |

- For Model B every generator other than GLIDE moves by 2 points or less.
- Runs: `20261210-2242_linearprobe-aug_jpeg`, `20261210-2245_causalclip-aug_jpeg`; without augmentation `20261210-2114_linearprobe_jpeg`, `20261210-2225_causalclip_jpeg`.

**4. Verdict.** Partly confirmed. The general gain ("usually improves") does not appear in our setup. What does appear is the kind of exception the paper describes: one generator on which augmentation costs a lot. The robustness claim was not tested for the augmented models; F10 tests robustness only for models A, B and C, which were trained without augmentation.

**5. Explanation.** Hypothesis, not tested: blur teaches the model to ignore fine high-frequency detail, and that detail may be the trace GLIDE leaves. This is the reason Wang et al. give for their SAN exception. A test would be to train with JPEG only and with blur only. A second point: in our setup the augmentation acts on a frozen CLIP that already reduces every image to 224 px, so it has less to change than in a CNN trained on pixels.

**6. Caveats.**
- The setups differ a lot. Wang et al. augment the training of a ResNet-50 on ProGAN and test on CNN-based generators. We add one augmented copy of each SD v1.4 training image to the features of a frozen CLIP and test on mostly diffusion models.
- One augmented copy, one seed, one recipe. Choosing this recipe for CausalCLIP is our decision; the CausalCLIP paper does not say which augmentation it uses.
- The changes of the means (-1.4, -0.5) are inside the noise. Only the GLIDE change is clearly outside it.

---

## F7. Which generators are easy and which are hard

**1. Finding.** For every one of our models SD v1.5 and Wukong are easy (90% to 100%) and ADM, VQDM and BigGAN are hard (49% to 61%); Midjourney is hard for the two models trained on pixels (ResNet-50 and CLIP + LoRA, 66%) but not for the models on frozen CLIP features (81% to 86%).

**2. What the paper says.** Zhu et al. 2023 (GenImage), Section 4.4 (Generator Correlation Analysis): "Generators exhibiting higher similarity tend to yield superior cross-generator performance." The section names SD V1.4, SD V1.5 and Wukong as models with similar architectures, says a detector trained on Stable Diffusion carries over to Wukong, and states that "Midjourney poses the greatest challenge in terms of generalization." Their Table 3 (trained on SD V1.4) gives for ResNet-50: Midjourney 54.9, SD V1.4 99.9, SD V1.5 99.7, ADM 53.5, GLIDE 61.9, Wukong 98.2, VQDM 56.6, BigGAN 52.0. The other six detectors in that table show the same split. The paper gives the resolutions: Midjourney 1024, SD and Wukong 512, GLIDE and VQDM 256, BigGAN 128 (Section 2.2; ADM: not found in the text we read). A statement about JPEG and PNG file formats: not found in the paper.

**3. Our evidence.** Table `T2_main`, accuracy.

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50 | 66.2 | 99.1 | 98.7 | 49.5 | 50.3 | 97.0 | 49.5 | 49.4 |
| B: linear probe | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 |
| C: CLIP + LoRA | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 |
| D v1 | 85.9 | 96.8 | 96.5 | 60.4 | 79.8 | 90.0 | 56.5 | 53.9 |
| D v2 | 82.8 | 98.0 | 97.8 | 58.2 | 75.6 | 91.3 | 58.4 | 58.8 |
| GenImage Table 3, ResNet-50 | 54.9 | 99.9 | 99.7 | 53.5 | 61.9 | 98.2 | 56.6 | 52.0 |

Runs: the main-table runs of A, B, C, D v1 and D v2 (names in F2, F3, F5 and F8).

**4. Verdict.** Partly confirmed. The easy group (SD v1.5, Wukong) and the hard group (ADM, VQDM, BigGAN) match the paper for all our models. "Midjourney is the hardest" does not hold for our models on frozen CLIP features, and GLIDE is not hard for them either (76% to 80% without augmentation). The two models trained on pixels (A and C) show the paper's pattern in full, including Midjourney and GLIDE.

**5. Explanation.** The paper's reason fits what we see: SD v1.5 and Wukong are close to the training generator, so whatever a detector learns from SD v1.4 also fires on them. ADM, VQDM and BigGAN are built differently. Hypothesis for Midjourney and GLIDE: both make images from a text prompt, as SD v1.4 does, and frozen CLIP features may pick up something these images share. A model that is trained on SD v1.4 pixels (A, C) narrows down to SD v1.4 traces and loses it at the fixed threshold; for Model C the ranking is still there (AP 98.4% on Midjourney, 93.5% on GLIDE, see F8). We have no direct test for this.

**6. Caveats.**
- Image size and difficulty are mixed up in this dataset. In our copy the fake images of the three hard generators are small (BigGAN 128 px; ADM and VQDM 256 px), but GLIDE is 256 px too and does not follow the pattern. F1 shows that size and file format interact with the scores, so "hard" may partly mean "small".
- GenImage reports no control for the file format; our rows use the JPEG step. Without it, Model B scores 71.9% on BigGAN and 67.7% on VQDM (F1).
- The paper's sentence about Midjourney rests on its Figure 3, which covers all training generators, not on the SD V1.4 row alone.
- Noise: about 2 points per generator.

---

## F8. LoRA adaptation of CLIP (Model C)

**1. Finding.** Letting CLIP adapt with LoRA (Model C) gives the best average precision of all our models (92.0%, Model B 88.4%), but at the fixed threshold of 0.5 its accuracy on the unseen generators is 8.5 points below Model B, because it calls almost all fakes of four generators "real".

**2. What the paper says.** Keita et al. 2025 (DeeCLIP), Abstract (p. 1): the authors adopt LoRA inside the CLIP-ViT backbone for a light adaptation that keeps the pretrained knowledge, and write: "This approach supports effective zero-shot learning without sacrificing generalization." Trained on 4-class ProGAN data, DeeCLIP reaches an average accuracy of 89.00% on 19 test sets of GAN and diffusion models. DeeCLIP is more than LoRA: it also has a module that fuses high-level and low-level features and a triplet loss.

**3. Our evidence.** Tables `T2_main` and `T3_main_ap`, rows B and C; `runs/20261211-0714_cliplora_jpeg/predictions/` and `test_per_epoch.csv`; figures `modelC_clip_lora_test_per_epoch.png` and `modelC_clip_lora_test_per_epoch_ap.png` in `results/figures_report/`.

| | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B, accuracy | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 | 77.9 | 75.1 |
| C, accuracy | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 | 70.7 | 66.6 |
| B, AP | 95.7 | 99.5 | 99.5 | 75.0 | 92.5 | 97.2 | 72.5 | 75.1 | 88.4 | 86.8 |
| C, AP | 98.4 | 100.0 | 100.0 | 71.9 | 93.5 | 100.0 | 82.5 | 90.0 | 92.0 | 90.9 |
| C, fake images right | 31.2 | 100.0 | 99.8 | 0.0 | 0.9 | 99.5 | 1.2 | 0.0 | | |

- Model C gets at least 99.7% of the real images right on every generator. The median score of a fake image from ADM, GLIDE, VQDM or BigGAN is 0.000 to 0.001.
- Holdout accuracy 100.0% at the chosen checkpoint (1.25 epochs). Training stopped early after 2.25 epochs.
- After epoch 1 and after epoch 2 (analysis only, never used to choose): AP rose on every unseen generator (for example VQDM 71.9 -> 78.9, ADM 61.3 -> 69.3). Accuracy stayed at 50% on ADM, GLIDE, VQDM and BigGAN and rose on Midjourney (52.4 -> 63.8).
- Runs: `20261211-0714_cliplora_jpeg` (C), `20261210-2114_linearprobe_jpeg` (B).

**4. Verdict.** Partly confirmed. In average precision, LoRA did not cost generalization: it is higher than frozen CLIP on 6 of the 7 unseen generators. In accuracy at a fixed threshold it did.

**5. Explanation.** LoRA lets the model fit SD v1.4 completely (holdout 100%). The scores then become extreme: SD-like images get scores near 1 and everything else scores near 0. Fake images from other generators still score a little higher than real images, which is why AP is high, but both sit far below 0.5, so all of them are called "real". This is the sink class of Ojha et al. (F2) again, now in a model whose ranking is still good. For the ResNet-50 the ranking was lost too (AP below 50% on three generators). This was a hypothesis when Model C was run; F11 then tested it with a threshold that is set from real holdout images only. With that threshold Model C reaches 81.2% on the unseen generators, above Model B (77.3% with the same kind of threshold).

**6. Caveats.**
- We tested LoRA with a linear head only, not the DeeCLIP system, and we trained on SD v1.4, not ProGAN. This says little about DeeCLIP's own numbers.
- One run, one seed, learning rates not tuned (1e-4 for LoRA, 1e-2 for the head).
- The holdout is 100% right from 1.25 epochs on, so it can no longer tell checkpoints apart, and holdout accuracy cannot be used to place the threshold (F11 uses the real holdout images alone instead).
- The per-epoch test numbers cover two epochs only. They show no harm from the second epoch; they say little about much longer training.
- Noise: about 2 points per generator. The AP difference on GLIDE (+1.0) is inside it; ADM (-3.1) is just outside.

## F9. Do heatmaps show what the detector uses?

**1. Finding.** Of the three heatmap methods only occlusion passes the deletion test: deleting the cells it ranks highest lowers the fake logit more than deleting the cells of a random map or a center map, for Model A and Model C, and for Model B outside the three easy generators. Grad-CAM shows no advantage in the main test, and attention rollout shows none in any test. Even the occlusion maps explain little: deleting 30% of an image changes the decision for only 10% to 15% of the detected fakes.

**2. What the papers say.**
- Kuturin et al. 2026, Abstract (p. 1): maps are tested by deletion. On their selected detector perturbation-based maps lead, attention rollout is third, no gradient-CAM variant shows a positive advantage, and on generated images the center prior is worse than random. Table 2 (p. 6), generated images, advantage over the random map with 95% intervals: occlusion +0.113 [+0.062, +0.155], attention rollout +0.078 [+0.056, +0.100], ViT Grad-CAM -0.042 [-0.077, -0.011], center -0.058 [-0.120, -0.002]. Their advantage is on a normalised score, not in logits, so only the signs can be compared with ours.
- Their rule (Appendix E, p. 17): a method counts as working only if the lower end of the interval of its advantage over random is above zero. Section 4.3 (p. 7) adds that an interval that covers zero only means the method did not show an advantage with this protocol and sample size.
- Their stated weakness (Section 4.1, p. 5, and Section 4.3, p. 7): deleted regions are replaced by blur only, and occlusion is itself built on blur. On one of their detectors, a switch from blur to the channel mean reversed the sign of the advantage of one family of methods. "A faithfulness ranking is therefore a statement about a protocol as much as about a method." (Section 4.3, p. 7)
- They note that the evidence in this task is spread over the frame (Section 4.2, p. 5), and that passing the deletion test is not yet proof of a faithful explanation (Section 1, p. 2).
- Adebayo et al. 2018, Section 1: in the model parameter randomization test, the map of a method on the trained model is compared with its map on a model with random weights. A method whose map does not change cannot explain what the model has learned. Similarity is measured with the Spearman rank correlation, among others (Section 2.2). They report that Grad-CAM passes this check. Kuturin et al. use a version with a head retrained on shuffled labels (Appendix E, p. 17).

**3. Our evidence.** Table `T6_faithfulness` (all parts); figures `modelA_resnet50_heatmap_examples.png`, `modelB_linear_probe_heatmap_examples.png`, `modelC_clip_lora_heatmap_examples.png` and the three `*_heatmap_deletion.png` in `results/figures_report/`; maps and the deletion test in `runs/<run>/heatmaps/` of the main-table runs of Models A, B and C; made by `scripts/heatmaps.py`.

Setup. 800 test images: 50 fake + 50 real per generator, drawn at random once (seed 42, `results/heatmap_sample.csv`), the same for every model and map. A map is a 16 x 16 grid of cells over the 224 x 224 model input. Grad-CAM is our own implementation (last convolution block for the ResNet; the patch tokens entering the last block for CLIP). Occlusion moves a gray 28 x 28 patch over 225 positions. Attention rollout exists for the CLIP models only. Deletion test: the 10%, 20% and 30% of cells a map ranks highest are replaced by a blurred copy of the image (main test) or by gray (second test), and the drop of the fake logit is measured. Controls: a random map and a center map. "Advantage" = mean drop of a map minus mean drop of the control on the same image, averaged over the images, with a 95% bootstrap interval. The main group is the detected fakes: fake images with a logit above the model's `t_95` (F11).

Main test (blur fill, detected fakes). Advantage over the best control, in logits:

| Model | Detected fakes | Best control | Occlusion | Grad-CAM | Attention rollout | Center map against random map |
|---|---:|---|---:|---:|---:|---:|
| A | 186 | random | +1.50 [+1.19, +1.83] | -0.77 [-1.17, -0.39] | (none) | -2.52 [-2.91, -2.13] |
| B | 274 | random | +0.10 [-0.08, +0.28] | -0.09 [-0.23, +0.06] | -0.49 [-0.65, -0.32] | -1.40 [-1.59, -1.21] |
| C | 296 | center | +0.86 [+0.70, +1.02] | -0.05 [-0.23, +0.13] | -0.32 [-0.50, -0.15] | +0.17 [-0.02, +0.37] |

- **Occlusion** beats the best control for Models A and C. For Model B it does not on the detected fakes, but it does on all 400 fakes (+0.33 [+0.17, +0.48]) and on the detected fakes of the five harder generators (+0.46 [+0.19, +0.74]).
- **Grad-CAM** beats no control in the main test. For Model A it is below the random map. Against the random map alone, Model C's Grad-CAM has a small advantage (+0.13 [+0.02, +0.24]), but the center map does as well.
- **Attention rollout** is below the random map for both CLIP models, and it beats the best control in none of the eight deletion parts of T6.
- **The fill changes the result.** With the gray fill, Grad-CAM beats the best control for Model A (+1.19 [+0.95, +1.43]) and for Model C (+0.18 [+0.09, +0.27]), and for Model A the center map is then better than the random map (+1.47 [+0.92, +1.97]). Occlusion beats the best control for all three models with the gray fill, but its maps are made with a gray patch, so this fill favours it.
- **Split by generator.** On the detected fakes of SD v1.4, SD v1.5 and Wukong, no map of Model B or Model C beats the random map (Model C occlusion +0.11 [-0.06, +0.29]). There a random deletion already lowers the logit clearly (mean drop 2.62 for B, 1.89 for C). On the detected fakes of the other five generators occlusion beats the best control for every model (A +2.37, B +0.46, C +0.79), and for Model A Grad-CAM does too (+0.92 [+0.17, +1.61], 36 images).
- **Decisions rarely change.** After deleting the 30% of cells that occlusion ranks highest, 14.5% (A), 14.2% (B) and 9.8% (C) of the detected fakes fall to `t_95` or below; with the random map 5.4%, 12.8% and 0.0%. The detected fakes are far above the threshold: the median distance is 14.1 logits for A, 4.9 for B and 12.8 for C, and the mean drop at 30% is 6.8, 1.9 and 1.6.
- **The methods do not agree with each other.** Spearman rank correlation between the Grad-CAM map and the occlusion map of the same image: 0.20 for Model A, 0.01 for Model B, 0.01 for Model C.
- **Attention rollout is the same for two different detectors.** Between Model B and Model C the rollout maps of the same image have a rank correlation of 1.00 (lowest 0.99 over 800 images). Occlusion maps: 0.19. Grad-CAM maps: 0.13.
- **Sanity check (Model C, 50 images).** The linear head was replaced by a random one (seed 42) and the maps were made again. Rank correlation with the maps of the trained model: Grad-CAM -0.04, occlusion -0.28, attention rollout 1.00. The Grad-CAM and occlusion maps change. The rollout map does not change at all, because rollout never uses the head.
- **Flat Grad-CAM maps.** For Model A, 311 of the 800 Grad-CAM maps are zero in every cell: 190 of the 400 real images, 121 of the 400 fakes, and none of the 186 detected fakes. This is how the method works, not a bug. Grad-CAM keeps only positive evidence for the target class (a ReLU on the weighted activations). When the model is sure an image is real, usually no cell pushes the fake logit up, and the whole map becomes zero. All flat maps belong to images the model calls real: their median logit is -17.28 and the highest is -5.78, below `t_95` = -4.10. That also explains why no detected fake has a flat map. For a flat map the deletion test deletes random cells, which is one reason why the detected fakes are the main group. Models B and C have no flat maps.
- Real images: with the blur fill, deleting cells of a random map *raises* the fake logit of real photos (mean drop -1.79 for A, -2.25 for B, -1.13 for C). The blurred cells themselves look a little fake to the detectors.
- Runs: `20261211-0616_resnet50_jpeg` (A), `20261210-2114_linearprobe_jpeg` (B), `20261211-0714_cliplora_jpeg` (C). Time: 79 minutes on the RTX 3060 Laptop, of which 62 minutes are the occlusion maps of the two CLIP models.

**Five points to state with this result.**
1. Occlusion is the only map that passes the deletion test. It beats the best control for Models A and C (T6, main test). For Model B it passes on all fakes and on the five harder generators, not on the detected fakes as a whole.
2. Grad-CAM and attention rollout fail the test. Rollout gives the same map for Models B and C (rank correlation 1.00), although the two models decide differently: in the sample Model B detects 19 BigGAN fakes and Model C 40, and on ADM it is 19 against 9 (T6, part "Detected fakes in the sample"; F8 for the full test sets). So rollout shows where CLIP's attention goes, not what the detector bases its decision on. The sanity check after Adebayo et al. confirms it: with a re-initialised head on Model C the rollout map is unchanged (correlation 1.00).
3. Even occlusion explains only part of the decision. Deleting the 30% of cells it ranks highest flips only about 10% to 15% of the detected fakes (14.5% A, 14.2% B, 9.8% C). On the SD-like generators (SD v1.4, SD v1.5, Wukong) no map of Model B or C beats the random map. Hypothesis, not tested: the traces are spread over the whole image and do not sit in one region.
4. Design decision for the demo: the demo will show occlusion maps, not Grad-CAM. This choice comes from the deletion test (T6, this finding). What the proposal says: it promises a heatmap for every prediction and in the demo without naming the method there (pp. 1, 2 and 4), it lists Grad-CAM first among the three methods and names the pytorch-grad-cam library for it (pp. 2 and 4), and it expects occlusion to beat Grad-CAM (p. 4). The report should state that a Grad-CAM heatmap, the usual default, was dropped for the demo because of this result. Cost: our occlusion map needs 225 forward passes, about 2.3 seconds per image for a CLIP model on our laptop (30.9 minutes for 800 images), which is above the proposal's target of 2 seconds for the demo (p. 4). Decision (2026-12-11): the demo keeps the tested occlusion map (225 positions), and the time target for the demo is changed from the proposal's "under 2 seconds" (p. 4) to about 2.3 s per image on an RTX 3060 laptop. The 2.3 s is the measured cost of the occlusion map for a CLIP model in the heatmap run (30.9 minutes for 800 images); it has not been measured in the demo itself, which is not built yet. A coarser, faster map is not used unless it passes the deletion test.
5. The fill matters. With the gray fill Grad-CAM beats the controls for Models A and C; with the blur fill it does not. Any heatmap evaluation must say which fill it used, as Kuturin et al. warn (Section 4.3, p. 7).

**4. Verdict.** Partly confirmed. Our results agree with Kuturin et al. on three points, with the blur fill that they also use: perturbation (occlusion) leads, Grad-CAM shows no advantage over the controls, and the center map is worse than the random map on generated images (Models A and B; not Model C, where the two controls are level). Model A alone already shows all three. One point differs: their attention rollout has a positive advantage, ours has none. And as they warn, the ranking depends on the fill: with gray, Grad-CAM passes for Models A and C.

**5. Explanation.**
- Occlusion measures directly what the deletion test measures (hide a region, look at the logit), so it is the method most likely to pass. Grad-CAM and rollout are indirect.
- Rollout follows the attention of the CLIP encoder and ignores the head, so it shows where the encoder looks, not why the detector says "fake". It is the same for Models B and C and for a random head. LoRA changed the attention too little to change the ranking of the cells.
- Hypothesis for the SD-like generators (not tested): the traces the models use are spread over the whole image, as Kuturin et al. also note for their task. Then deleting scattered random cells removes as much as deleting any chosen region, and no map can beat the random map. A random map is also scattered while the method maps are clumped, which may favour the random map with the blur fill.
- Hypothesis for the fill dependence (not tested): blur removes fine detail and adds its own trace, gray removes everything. The real images show that blur is not neutral for our detectors.
- The low share of changed decisions fits F11: detected fakes of the SD-like generators lie many logits above the threshold, and a deletion of 30% moves the logit by a few logits only.

**6. Caveats.**
- The deletion test shows whether a map finds regions that move the logit. It does not show that the map is a full or correct explanation (Kuturin et al., Section 1).
- An interval that covers zero means "no advantage shown with 186 to 296 images and this protocol", not "the method is useless".
- Two fills, both artificial. Blur adds its own trace; gray favours occlusion. We did not try other fills, other patch sizes or other grid sizes.
- More than half of the detected fakes come from SD v1.4, SD v1.5 and Wukong (150 of 186 for A, 142 of 274 for B, 150 of 296 for C). The split by generator is in T6. Model A detects only 36 fakes of the other five generators, and ADM, VQDM and BigGAN are almost absent for it.
- `t_95` decides which fakes count as detected. The test generators were not used to choose it (F11).
- Our Grad-CAM for CLIP is one of several possible variants (tokens entering the last block, gradient averaged over the tokens). Another variant could behave differently.
- Sanity check: one random head, 50 images, Model C only, and only the head was randomised, not the encoder (Adebayo et al. also randomise the layers one after another). The occlusion correlation is negative, not zero (-0.28): the map changed, and part of the pattern is reversed. We did not look into the reason.
- The example figures show a few images picked by a fixed rule (the first detected fake of each generator). They illustrate the maps; the numbers above are the evidence.
- Kuturin et al. use another detector, another dataset (review photos) and a normalised score. Only the direction of the results can be compared.
- One run per model, one seed, one sample of 800 images.

## F10. Robustness to JPEG, blur and resizing at test time

**1. Finding.** With the clean-holdout threshold `t_95` kept fixed, Model B loses 7.8 points of unseen-7 accuracy under JPEG 50 and 11.9 to 14.7 under blur, and blur makes a third of the real photos look fake to it. Model A changes by at most 3.1 points, but it was already near chance on four of the seven unseen generators. Model C gains, up to 10.7 points under JPEG 50, but its scores move with image size, so we do not read this as robustness. A direct size test confirms it: real photos resized to 512 px, the size of C's training fakes, are called fake 44% of the time, and the JPEG 50 gain disappears when the small fakes are enlarged to the size of the real photos.

**2. What the papers say.**
- DeeCLIP (Keita et al. 2025), Table 3 on p. 10 and Figure 5 on p. 11: under Gaussian blur "performance decreases as severity increases", and under JPEG compression "both methods degrade with lower quality" (DeeCLIP and C2P-CLIP). DeeCLIP's mean accuracy is 86.38% at blur sigma 1 and 69.82% at sigma 3; 68.33% at JPEG 80 and 61.52% at JPEG 60. Abstract: built for "robustness against degradations such as compression and blurring".
- CausalCLIP, "Robustness" on p. 7 and Figure 4: under JPEG and Gaussian blur, "Conventional approaches degrade significantly as perturbations increase" (UnivFD is one of them).
- Kuturin et al., p. 11: a study of preprocessing finds "per-generator conclusions moving by up to 0.38 AUROC when the resize policy changes". p. 13: a JPEG applied to both classes could create a new shortcut ("aligned double JPEG = fake").
- Wang et al. 2020, Section 4.2 (from the HTML text, see the header): models trained with augmentation are more robust to the post-processing they were trained with. Not tested here (see Caveats).

**3. Our evidence.** Table `T9_robustness`, figure `E3_robustness.png`, run `runs/E3_robustness/` (8 conditions × 16,000 test images × models A, B, C; write-up `docs/experiments/E_robustness.md`). Mean over the 7 unseen generators, accuracy at `t_95` / FPR at `t_95` / AP, in %:

| | clean | JPEG 50 | down50 | blur 1 | blur 2 |
|---|---:|---:|---:|---:|---:|
| A | 66.8 / 4.5 / 69.7 | 65.5 / 1.5 / 66.9 | 66.7 / 3.9 / 70.7 | 63.9 / 13.2 / 66.1 | 63.7 / 11.3 / 66.0 |
| B | 77.3 / 6.9 / 86.8 | 69.5 / 1.4 / 87.1 | 73.5 / 5.2 / 86.0 | 65.4 / 34.0 / 72.1 | 62.6 / 35.0 / 68.6 |
| C | 81.2 / 4.6 / 90.9 | 91.9 / 5.2 / 97.1 | 83.8 / 5.4 / 93.8 | 85.6 / 16.4 / 88.1 | 82.7 / 32.5 / 86.8 |

- JPEG 90 and 75 change A and B by at most 2.2 points; C gains 1.6 (JPEG 90) and 4.7 (JPEG 75). The WhatsApp-like condition equals JPEG 75 within 0.1 points, because only 42 of 16,000 images are larger than 1600 px.
- Model C under JPEG 50 gains on its three weakest generators: ADM 54.2 to 75.5, VQDM 62.4 to 93.0, GLIDE 81.7 to 94.6.
- Model C's real-photo logits hardly move under any change (median −9.0 clean, −8.9 JPEG 50). Its fake logits follow size: halving 1024 px Midjourney fakes to 512 px (the size of the training fakes) moves their median from −3.1 to 5.5; halving 512 px SD v1.4 fakes to 256 px moves it from 8.0 to −4.2. Under JPEG 50, C's false-alarm rate rises only on small real photos (shorter side under 300 px: 4.3% to 17.2%; 375 px and more: 4.9% to 4.4%).
- The clean condition reproduces the saved logits of the main runs (largest difference 0.016; every decision at 0.5 the same).
- **Size test** (`runs/E3_robustness/size_test/`, last four parts of T9, Models B and C; hypotheses S1 to S7 logged before the run). Arm R: the real photos of each generator resized to the size of its fakes; arm F: the fakes resized to 375 px. Model C, mean over the 7 unseen generators, own size → resized: arm R clean accuracy at `t_95` 81.2 → 71.4 (FPR 4.6 → 24.1); arm F clean 81.2 → 63.4 (TPR 67.0 → 31.4); arm F JPEG 50 91.9 → 57.0 (AP 97.1 → 68.9).
  - Strongest at 512 px: real photos enlarged to 512 px are called fake 44% of the time; SD v1.4 fakes reduced to 375 px are caught 56.6% of the time (from 100.0).
  - JPEG 50 with the ADM, GLIDE and VQDM fakes at 375 px changes C's TPR by −5.0 points (at their own size +43.5). With the real photos at 256 px instead, JPEG 50 still raises accuracy, but calls 24% of the real photos fake.
  - Model B reacts less: its FPR changes by 6.7 points on average in arm R, C's by 22.1; but B also calls 20% of the real photos fake at 512 px.

**4. Verdict.** Partly confirmed. For Model B the papers' claim holds: strong JPEG and blur cost accuracy, blur the most. For Model C it does not: its accuracy rises under JPEG and resizing. The size test shows why: C's decision depends strongly on image size, and the GenImage size gap between the 375 px real photos and the fakes of each generator lets JPEG 50 help it. This is not the kind of robustness the papers mean.

**5. Explanation.** Model C has learned, in large part, how an image of the size of its training fakes (512 px) looks after CLIP's resize to 224 px. The size test supports this: moving a real photo to 512 px makes it look fake, and moving an SD v1.4 fake away from 512 px makes it look real. Why JPEG 50 makes small images look fake to C is not tested; one guess is that compression artefacts look different after the resize to 224 px when the image is small. For Model B, blur seems to remove what separates real from fake: the classes overlap more (AP −18.2) and real photos cross `t_95`. This fits F6, where blur augmentation cost B 11 points on GLIDE.

**6. Caveats.**
- Only A, B and C. The augmented models (B + aug, D v2 + aug) were not tested, so Wang et al.'s claim about augmentation and robustness is still open.
- One strength per change and no combinations.
- The size test cannot fully separate image size from the traces a resize leaves. Two results point to size: resizing moves real photos towards "fake" but SD fakes towards "real", and an enlargement to 1024 px raises false alarms less than one to 512 px. One resize method (bicubic), Models B and C only.
- Every changed image is compressed again at JPEG 95 (our protocol), so "JPEG 50" is two compressions.
- With 2,000 images per generator, differences under about 2 points are noise.

## F11. A decision threshold set from real images only

**1. Finding.** With a threshold placed by the real holdout images alone (5% of them called fake), Model C goes from 66.6% to 81.2% accuracy on the 7 unseen generators and becomes our most accurate model; ADM and VQDM stay low, and the same kind of threshold does almost nothing for the ResNet-50. At the same false-alarm rate of 5% on every test set, Model C also catches the most fakes (68.2% on the unseen generators, Model B 55.9%), so its gain is not just extra false alarms.

**2. What the papers say.**
- Ojha et al. 2023, Section 5.3 (p. 6): for the trained baselines the threshold is tuned on held-out validation images of the training generator. They add an "oracle" version, where the threshold is calibrated on each test set. Table 3 (p. 7): the oracle threshold raises the average accuracy of their trained CNN baseline from 64.73% to 76.26%, which is still below their nearest-neighbour model on CLIP features (84.25%). Section 6.2 (p. 7): "This shows that the issue with training neural networks for this task is not just the improper threshold at test time."
- Wang et al. 2020, Appendix A.6 (p. 11) and Table 5 (p. 13): accuracy of the ProGAN-trained classifier with the threshold from training ("uncalibrated"), after calibration with one real and one fake image of the test set ("two-shot"), and with the best threshold on the test set ("oracle"). On their two hardest test sets: SAN 50.5 / 54.8 / 68.0, DeepFake 53.5 / 65.7 / 80.7.
- A threshold set from real images only, or the true positive rate at a fixed false positive rate: not found in either paper. Both papers calibrate with fake images of the test set. Our threshold never sees them.

**3. Our evidence.** Table `T5_threshold` (all parts and all seven models). The logits are in `runs/<run>/logits/` of the seven main-table runs; they were computed once from the saved `best.pt` by `scripts/threshold_analysis.py`. `t_95` and `t_99` are the 95th and 99th percentile of the logits of the 2,000 real holdout images. FPR = share of real images called fake, TPR = share of fake images called fake.

| Accuracy (%) | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C at 0.5 | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 | 70.7 | 66.6 |
| C at t_95 | 93.8 | 97.9 | 97.9 | 54.2 | 81.7 | 97.5 | 62.4 | 81.0 | 83.3 | 81.2 |
| C at t_99 | 88.6 | 99.7 | 99.6 | 50.3 | 64.1 | 99.5 | 54.2 | 54.1 | 76.3 | 72.9 |
| B at 0.5 | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 | 77.9 | 75.1 |
| B at t_95 | 87.2 | 96.5 | 96.4 | 62.2 | 83.6 | 92.2 | 59.8 | 59.8 | 79.7 | 77.3 |
| A at 0.5 | 66.2 | 99.1 | 98.7 | 49.5 | 50.3 | 97.0 | 49.5 | 49.4 | 70.0 | 65.8 |
| A at t_95 | 75.9 | 98.1 | 97.5 | 48.7 | 51.2 | 96.7 | 48.9 | 48.5 | 70.7 | 66.8 |

| Model C, other numbers (%) | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FPR of t_95 on the real test images (target 5.0) | 3.8 | 4.3 | 4.2 | 5.0 | 4.4 | 5.1 | 4.9 | 4.7 | 4.5 | 4.6 |
| TPR at 5% FPR (comparison only) | 93.0 | 100.0 | 100.0 | 13.4 | 70.5 | 100.0 | 30.3 | 70.1 | 72.2 | 68.2 |
| TPR at 1% FPR (comparison only) | 80.1 | 100.0 | 100.0 | 1.5 | 28.4 | 99.9 | 12.1 | 2.4 | 53.1 | 46.3 |

- Accuracy on the 7 unseen generators, at 0.5 -> at t_95, all models: A 65.8 -> 66.8, B 75.1 -> 77.3, C 66.6 -> 81.2, D v1 74.7 -> 76.4, D v2 74.7 -> 76.8, D v2 + aug 74.1 -> 79.1, B + aug 73.6 -> 76.4.
- At t_99, Model C is at 72.9% on the unseen generators. Every other model is below its own result at 0.5 (Model B 69.7%).
- Does the threshold carry over to the test sets? t_95 should call 5% of real images fake. On the real test images it calls 3.8% to 5.1% fake for Model C and 3.4% to 5.4% for Model A, but 5.5% to 8.8% for the five models on frozen CLIP features (means 6.5% to 8.1%).
- Where the thresholds are: for Model C, t_95 is logit -7.59 (score 0.0005); for Model B, logit -0.87 (score 0.30); for Model A, logit -4.10 (score 0.016).
- **"TPR at 5% FPR" is the fair comparison across models.** `t_95` does not carry over equally: it gives the frozen-feature models more false alarms than Models A and C (previous point), and more false alarms mean more caught fakes. "TPR at 5% FPR" sets the threshold on each generator's own real test images, so every model has exactly 5% false alarms on every test set. It is not a result of our rule (it uses real test images), only the yardstick. Mean over the unseen generators: C 68.2, D v2 + aug 61.4, D v2 57.9, B 55.9, D v1 54.8, B + aug 52.9, A 38.4. Model C leads here too, by 12.3 points over Model B.

**Four points to state with this result.**
1. The ResNet-50 does not recover with the same kind of threshold (65.8% -> 66.8%). This agrees with Ojha et al.: the failure of a trained CNN is not only a threshold problem. For Model C, most of it was.
2. The papers we read that discuss thresholds (Ojha et al., Wang et al.) calibrate with fake test images. A threshold set from real images only was not found in the papers we read. We do not claim it is new.
3. Main limit: the rule works because all real images, in the holdout and in every test set, are ImageNet photos that went through the same JPEG step. With real photos from another source the 5% false-alarm rate may not hold. Check (F12): on 200 random COCO photos, mostly scenes, `t_95` calls 8% to 14% fake, so it does not hold there. On 200 object-centred COCO photos of the subjects of our fakes (same source and size) it calls 4.5% to 7.5% fake, and every interval includes 5%. So the rule carries over to another web source when the photos show the same kind of content as the holdout, and fails when the content changes. Phone photos were not tested (replaced by the object-centred COCO set for lack of time).
4. Part of the gain rests on image size (size test, F10). In GenImage the real photos are about 375 px and the fakes of ADM, GLIDE and VQDM 256 px, BigGAN 128 px. With the real photos resized to the fakes' size, Model C's accuracy at `t_95` on these four falls from 69.8% to 65.5%, and 13% of the real photos are called fake instead of 5%. At 0.5 these four were at 50.2%, so about a fifth of the gain (4.3 of 19.6 points) goes away. Most of it stays (GLIDE 78.8%). Midjourney is lower too with real photos enlarged to 1024 px (93.8% to 82.2%).

**4. Verdict.** Partly confirmed. For Model C the threshold was most of the problem: of the five generators where it was at 50% to 66%, three are at 81% to 94% with t_95 (Midjourney, GLIDE, BigGAN). ADM (54.2%) and VQDM (62.4%) are not recovered. For Model A a better threshold does not help, which agrees with the statement of Ojha et al. about a trained CNN.

**5. Explanation.** Model C puts real photos in a narrow band of logits: the median is about -9.0 on the holdout and on every test set. SD v1.4 fakes are near +8. Fakes of the other generators lie just above the real band (median logit -3.1 for Midjourney, -7.3 for BigGAN, -8.4 for ADM), far below the usual threshold of 0. t_95 = -7.59 sits at the upper edge of the real band, so most Midjourney, GLIDE and BigGAN fakes are above it. ADM and VQDM fakes overlap the real band too much: with 5% of real images called fake, only 13% and 30% of them are caught. For the ResNet-50, the fakes of ADM, VQDM and BigGAN have the same logits as real photos (ADM: median -14.9 for fakes, -14.7 for real images), so no threshold can separate them. For the models on frozen features, 0.5 was already close to t_95 (score 0.30 for Model B), so little changes. The rule can work because all real images, in the holdout and in every test set, are ImageNet photos that went through the same JPEG step: the real band is in the same place everywhere.

**6. Caveats.**
- t_95 has a price by design: 5% of real images are called fake, so accuracy cannot be above 97.5%. On SD v1.4, SD v1.5 and Wukong, Model C loses about 2 points.
- t_95 and t_99 were both fixed before we looked at the test results, and both are reported. Picking the better of the two from the table would be a choice made on the test generators. At t_99 the gain for Model C is much smaller.
- The threshold carries over because the real test images are of the same kind as the real holdout images. With other real photos (other cameras, other compression) the share of false alarms would not stay at 5%. Tested since (F12): `t_95` calls 8% to 14% of 200 random COCO photos fake, but 4.5% to 7.5% of 200 object-centred COCO photos (intervals include 5%). Phone photos were not tested.
- For the models on frozen CLIP features, t_95 calls 5.5% to 8.8% of the real test images fake, not 5%. A part of their gain at t_95 comes from these extra false alarms, which is why "TPR at 5% FPR" is the fair comparison across models. We did not look into the reason. Hypothesis: the holdout images are ImageNet training images and were also used to pick the epoch, the test images are ImageNet validation images.
- Noise: about 2 points per generator. A percentile from 2,000 real holdout images is uncertain by about 0.5 points of FPR. The 1% FPR numbers rest on 10 real images per test set and are rough.
- Model C's logits are computed in half precision: the 2,000 real holdout images have only 338 different values, so ties at the threshold are possible.
- Against the papers: they train on ProGAN and calibrate with fake test images; the numbers cannot be compared, only the direction.
- One run per model, one seed.

## F12. Extra test: ChatGPT and Gemini images against COCO photos

**1. Finding.** On 200 random COCO photos (mostly scenes), the real-only threshold `t_95` calls 8% to 14% of the photos fake, not the 5% it was set for, about twice its rate on the ImageNet test photos. On 200 object-centred COCO photos of the subjects of our fakes (same source and size, one large subject) it calls 4.5% to 7.5% fake, and every 95% interval includes 5%: the threshold fails on scenes, not on COCO as such. The CLIP-based models separate our 100 ChatGPT and Gemini images from the COCO photos well (78% to 98% caught at exactly 5% false alarms on COCO; AP 86 to 96), the ResNet-50 less so (62% to 64%; AP 75 to 82). Model C again catches almost nothing at 0.5 (18% and 20%) and everything at `t_95`. Against the object-centred COCO photos and against 200 object-centred ImageNet photos (content control) the fakes are caught as often or more often (CLIP models 90% to 100% at 5% FPR against object-centred COCO), so COCO's scene content does not explain the separation. The studio style of many fakes is not controlled, so this is not yet evidence that the models detect these tools in general.

**The phone photos were replaced by object-centred COCO photos.** There was no time to collect the planned phone photos. The object-centred COCO set (`extra_test/RealCOCO_object`, `scripts/sample_coco_object.py`) gives real photos of the same kinds of subjects from a source other than ImageNet. It is still a web source like ImageNet, so it is a milder test than phone photos would have been, and it says nothing about phone cameras or messenger compression.

**2. What the papers say.**
- Keita et al. (DeeCLIP), p. 8, Table 2: detectors trained on ProGAN, tested on 3,000 MS COCO and 3,000 Flickr real photos and on 10 newer generators. Accuracy on the MS COCO photos: DeeCLIP 97.83%, RINE 99.80%, C2P-CLIP 99.67% (so 0.2% to 2.2% called fake); DeeCLIP on DALL·E 3: 69.33%. Their threshold rule is not stated in the passages we read.
- Kuturin et al. 2026, p. 2 to 3: each synthetic image is generated from a real reference photo and "inherits the product group of its reference"; train and test are split by product group. So their real and fake images show the same kind of content, the control our COCO comparison lacks. Table A6 (p. 17): with the Gemini image family held out, PR-AUC 0.850 and recall 0.598 at 95% precision for their run with a CLIP-L backbone (other training data and real photos; not comparable).
- A test of whether a threshold set on one kind of real photo carries over to another: not found in the papers we read.

**3. Our evidence.** Table `T7_extra_test`, figure `results/figures_report/E1_extra_test.png`, run folder `runs/E1_extra_test/`, write-up `docs/experiments/E_extra_test.md`. Fakes: `extra_test/fakeChatgpt` and `extra_test/fakeGemini`, 50 each. Real: 200 COCO val2017 photos drawn with seed 42 (`extra_test/RealCOCO`, not in git; list in `results/extra_test/realcoco_files.csv`). Every image turned upright (`exif_transpose`; no image had a rotation note), then the `jpeg` protocol; the seven main-table checkpoints; thresholds from the real ImageNet holdout only. In %, 95% Wilson interval in brackets:

| Model | COCO photos called fake at `t_95` | ChatGPT caught at `t_95` | Gemini caught at `t_95` | ChatGPT caught at 5% FPR on COCO (comparison) | Gemini caught at 5% FPR on COCO (comparison) | AP ChatGPT / Gemini vs COCO |
|---|---:|---:|---:|---:|---:|---:|
| A | 8 (5-13) | 78 (65-87) | 76 (63-86) | 64 (50-76) | 62 (48-74) | 81.6 / 74.9 |
| B | 11 (7-16) | 100 (93-100) | 96 (87-99) | 98 (90-100) | 86 (74-93) | 96.1 / 90.0 |
| C | 12 (8-17) | 100 (93-100) | 100 (93-100) | 94 (84-98) | 96 (87-99) | 91.2 / 92.2 |
| D v1 | 11 (7-16) | 100 (93-100) | 96 (87-99) | 98 (90-100) | 78 (65-87) | 95.7 / 85.9 |
| D v2 | 14 (10-19) | 96 (87-99) | 92 (81-97) | 96 (87-99) | 78 (65-87) | 93.5 / 88.4 |
| D v2 + aug | 14 (9-19) | 98 (90-100) | 96 (87-99) | 96 (87-99) | 92 (81-97) | 96.0 / 92.5 |
| B + aug | 12 (8-17) | 100 (93-100) | 100 (93-100) | 96 (87-99) | 94 (84-98) | 96.3 / 94.0 |

- At 0.5: COCO photos called fake 0% (C) to 8%; Model C catches 18% (ChatGPT) and 20% (Gemini). At `t_99`: 1% to 5% of COCO photos called fake (target 1%).
- AP: a random ranking gives 20 (50 fakes against 200 photos).
- "At 5% FPR on COCO" sets the threshold on the COCO photos themselves; it is only the yardstick that puts every model at the same false-alarm rate, as in F11, not a result of our rule.
- Size-matched control (shorter side reduced to 1024 px first): at `t_95` one image changes in the whole table; no COCO photo is changed by it.
- **Content control (comparison only):** 200 real ImageNet photos, 25 from each GenImage test folder (seed 42), mostly centred on one object like the fakes. Fakes caught at 5% FPR against them, ChatGPT / Gemini: A 74 / 70, B 98 / 90, C 100 / 100, D v1 100 / 90, D v2 96 / 90, D v2 + aug 96 / 92, B + aug 96 / 96, the same or higher than against COCO for every model and tool (all within the Wilson intervals); AP higher for all 14 pairs. False alarms at `t_95` on them: 3% (C) to 10%, near the T5 values. Caveat: these photos come from the same source as the holdout photos that set `t_95` and that the models learned "real" from, so they are the easiest real photos for the models (Model C median logit -8.97, COCO -8.70); their false-alarm rate tests nothing about the threshold. T7, last part.
- **Object-centred COCO photos (in place of the phone photos; hypotheses O1 to O5 logged before the run):** 200 COCO val2017 photos whose largest annotated object is of one of the 28 COCO categories our subjects map to and covers at least 25% of the photo (equal quota per category, seed 42, no overlap with the random COCO set; 32 of each tool's 50 subjects have a category; `results/extra_test/coco_subject_mapping.csv`). In %, called fake at `t_95` / ChatGPT and Gemini caught at 5% FPR against them / AP ChatGPT and Gemini:

| Model | Called fake at `t_95` | ChatGPT at 5% FPR | Gemini at 5% FPR | AP ChatGPT / Gemini |
|---|---:|---:|---:|---:|
| A | 6 (4-11) | 62 (48-74) | 54 (40-67) | 84.3 / 79.3 |
| B | 5 (3-9) | 100 (93-100) | 98 (90-100) | 97.9 / 94.6 |
| C | 8 (5-12) | 98 (90-100) | 100 (93-100) | 97.2 / 98.0 |
| D v1 | 6 (3-10) | 100 (93-100) | 96 (87-99) | 98.4 / 92.8 |
| D v2 | 7 (4-11) | 96 (87-99) | 90 (79-96) | 96.4 / 93.7 |
| D v2 + aug | 4 (2-8) | 98 (90-100) | 96 (87-99) | 97.7 / 96.1 |
| B + aug | 5 (3-9) | 100 (93-100) | 100 (93-100) | 97.7 / 96.8 |

  Exact false-alarm rates: A 6.5, B 5.0, C 7.5, D v1 5.5, D v2 7.0, D v2 + aug 4.5, B + aug 5.0; lower than on random COCO by 1.5 (A), 4.0 (C) and 5.5 to 9.0 points (frozen-feature models). AP is higher than against random COCO for all 14 pairs. Experiment 2a: Model C has 15 false alarms on this set (random COCO 23), none shared by A and B.

**4. Verdict.** Partly confirmed. The threshold transfer fails on COCO scenes, as F11 warned, but not on object-centred COCO photos of the same kinds of subjects (all intervals include 5%): what breaks it here is content, not the photo source. Our hypotheses for the object-centred set (written before the run) expected the opposite: O1 (fails there too) wrong, O2 (within 5 points of random COCO) wrong for 5 of 7 models, O3 (Model C at least 8%) wrong just (7.5%), O4 wrong for 3 of 14 pairs (all upward), Model A lowest holds, O5 (few shared false alarms) holds. The CLIP models separate these fakes from COCO photos, and from object-centred ImageNet photos, about as well as they separate the SD-like generators, which agrees with F3 (CLIP features carry over better than a CNN). The scene content of COCO does not explain it (content control), but the separation cannot yet be credited to traces of generation alone (caveats). Our hypotheses (written before the run): false alarms of 4% to 9% at `t_95`, wrong; at most 80% of the fakes caught, wrong (92% to 100% for six models); Model A catches the fewest, holds; Model C above Model B, not shown (intervals overlap). Content control (hypotheses written before it ran): false alarms near T5, holds; fewer fakes caught against ImageNet than against COCO, wrong.

**5. Explanation.** For Model C, the COCO photos sit only a little higher than the ImageNet photos (median logit -8.70 against about -9.0), but `t_95` = -7.59 lies at the upper edge of the real band, so this small shift moves about 12% of the photos above it. Why COCO photos sit higher: the object-centred COCO set, with the same cameras, compression and size, gives fewer false alarms for every model (C 7.5%), so most of it comes from the scenes; the mechanism is not tested. Model C's logits for the fakes lie mostly between -7 and 0 (median -4.4 ChatGPT, -3.3 Gemini): above the real band, below 0. That is the pattern of F8 and F11 again.

**6. Caveats.**
- **Style:** all 100 fakes show one centred animal or object (the same 50 subjects for both tools), many ChatGPT images in studio style. The object-centred COCO set controls content and source, but not the style.
- **Object-centred COCO instead of phone photos:** web photos, not phone photos; only 32 of the 50 subjects have a COCO category; the largest object often shares the frame with others; uneven draw across categories (1 to 14 photos). With 200 photos an interval that includes 5% does not rule out rates up to about 8% to 12%.
- **Size:** COCO photos have a shorter side of 428 px (median), the fakes 1024 px (ChatGPT) and 1752 px (Gemini). The size-matched control at 1024 px does not close this gap.
- **Small samples:** 50 images per tool, one draw of 200 COCO photos. 1% at `t_99` is 2 photos.
- **How the fakes were made:** not every image follows the prompt list of the guide, and whether only the first image was kept cannot be checked.
- One run per model, one seed.

## F13. Error analysis: which images the models get wrong

**1. Finding.** At their own `t_95`, Models A, B and C miss mostly the same fakes: 1,689 GenImage fakes are missed by all three, 73% of Model C's 2,312 misses (90% on BigGAN, 83% on VQDM, 73% on ADM), and 90% of these shared misses come from ADM, VQDM and BigGAN. False alarms are mostly model-specific: each model calls 352 to 542 of the 8,000 real test photos fake, all three only 27; on the extra test, 3 of Model C's 23 COCO false alarms are shared by A and B. Tags show one clear pattern: among the tagged random COCO photos, Model C's false alarms are mostly black-and-white or visibly edited photos (15 of its 23 false alarms, against 1 of 37 other photos). On GenImage the same direction appears for the photos all three models call fake, but on 30 tagged photos it is not significant, and no tag separates the fakes all three miss.

**2. What the papers say.** A study of which images detectors get wrong, or of edited (black-and-white, filtered) or studio photos as false alarms: not found in the papers we read (Kuturin et al. 2026, CausalCLIP, DeeCLIP, our proposal).

**3. Our evidence.** Table `T8_error_analysis`, `results/error_analysis/` (lists of errors, tag sheets, 28 contact sheets, occlusion maps of Model C), write-up `docs/experiments/E_error_analysis.md`. Thresholds: A -4.10, B -0.87, C -7.59 (real holdout only).

| | Midjourney | SD v1.4 | SD v1.5 | ADM | GLIDE | Wukong | VQDM | BigGAN | all 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fakes missed by C | 87 | 0 | 0 | 866 | 322 | 0 | 703 | 334 | 2,312 |
| Fakes missed by A, B and C | 39 | 0 | 0 | 631 | 137 | 0 | 581 | 301 | 1,689 |
| Real photos called fake by C | 38 | 43 | 42 | 50 | 44 | 51 | 49 | 47 | 364 |
| Real photos called fake by A, B and C | 3 | 1 | 4 | 10 | 3 | 0 | 3 | 3 | 27 |

(out of 1,000 fakes and 1,000 real photos per generator)

- Extra test (2a): Model C misses none of the 100 ChatGPT and Gemini images and calls 23 of 200 COCO photos fake; A also calls 7 of these 23 fake, B 10, all three 3. On the 200 object-centred COCO photos (added in place of the phone photos) Model C has 15 false alarms, A 13, B 10, and none is shared by all three (hypothesis O5, fewer than a third shared, holds). C's 15 are spread over 11 categories, at most 3 in one.
- Tags (60-row samples, seed 42; proposed by a vision-language model that saw only the images and their row numbers, 10 rows per sample checked by eye, none corrected; table T8 parts c and d):

| Sample | Tag | Errors with tag | Comparison rows with tag | Weighted error rate (95% CI) | Rate without the tag |
|---|---|---:|---:|---:|---:|
| 2a, Model C's false alarms, random COCO | black-and-white or edited | 15 of 23 | 1 of 37 | 75.8% (45.5-92.2) | 4.4% (1.1-15.9) |
| 2a | black_and_white | 5 of 23 | 0 of 37 | 100% (56.5-100) | |
| 2a | filter_or_edit | 11 of 23 | 1 of 37 | 69.7% (35.2-90.7) | |
| 2a | text_or_document or night_or_low_light | 4 of 23 | 4 of 37 | 17.3% (3.1-58.1) | |
| 2b, real photos called fake by A, B and C | black-and-white or edited | 8 of 15 | 3 of 15 | 0.89% | 0.20% |
| 2b | close_up_or_pattern | 7 of 15 | 4 of 15 | 0.59% | |
| 2b, fakes missed by A, B and C | smooth_or_low_detail | 9 of 15 | 6 of 15 | 28.9% (10.0-59.8) | |
| 2b | visible_artifacts | 4 of 15 | 5 of 15 | 22.1% (5.3-59.2) | |

  Overall rates for comparison: Model C calls 11.5% of the random COCO photos fake; 0.34% of the 8,000 GenImage real photos are called fake by all three models and 21.1% of the 8,000 fakes are missed by all three. Fisher's exact test on errors against comparison rows: 2a black-and-white or edited p = 1e-7; 2b real black-and-white or edited p = 0.13, close-up p = 0.45; 2b fakes smooth p = 0.47. The 2b intervals of the real photos are 0% to 50% or wider (a few comparison rows carry weights of about 530), so only the counts are given above.

**4. Verdict.** No claim found in the papers we read; our own result. Hypotheses (written before the export): fewer than half of C's COCO false alarms shared with A and B, holds (3 of 23); at least 80% of the shared misses from ADM, VQDM and BigGAN, holds (90%); shared false alarms under 1%, holds (0.34%); Model C's false-alarm rate above 12% for COCO photos tagged `text_or_document`, `screenshot` or `night_or_low_light`: not shown. The 8 photos with either of the two tags kept give 17.3%, but the interval is 3% to 58%; `screenshot` was dropped from the list. Not hypothesised, so exploratory but large: black-and-white or edited COCO photos, 75.8% against 4.4%.

**5. Explanation.** The shared misses agree with F7 and F11: on ADM, VQDM and BigGAN the fakes lie inside the band of real photos for every model, so no threshold of any of the three separates them. False alarms sit at the upper edge of each model's real band, and which photos land there depends on the model. Black-and-white and edited COCO photos land above Model C's `t_95` far more often than other COCO photos. Why they look fake to Model C (lost colour statistics, smoothing or added grain from the edit, or a style the model links to generated images) was not tested. Studio photos did not appear in the tagged COCO sample, so that part of the first impression is not checked on COCO.

**6. Caveats.**
- The tags come from one tagger, a vision-language model in a separate session that saw only the numbered images and the real or fake label; we checked 20 of its 120 rows by eye (none corrected), not all of them, and there is no second rater.
- In 2b the images keep their original size, and the fakes of each generator have their own size (BigGAN 128 px, ADM, GLIDE and VQDM 256 px). Most shared misses come from these generators, so the size can hint at the group, and `smooth_or_low_detail` may partly describe low resolution.
- The 2b tag sheet is a sample (20 errors and 20 other images per generator and class), re-weighted to the group sizes. For tagging by hand both sheets were cut again to 60 rows each, seed 42 (`tags_sample.csv`: 2a all 23 of C's COCO false alarms and 37 other COCO photos; 2b 15 per stratum), re-weighted in the count. The tagging is blind to the group: the 60 rows are shuffled (seed 42), and the sheet and CSV handed to the tagger show only a row number, real or fake and the tag columns; the group, path, generator, logits and weights are in `tags_sample_key.csv`, which `count` joins back in.
- The tag list was changed to a short fixed list after the export (`docs/experiments/E_error_analysis.md`, Section 4). The black-and-white and edited pattern was first seen by eye on the same 23 COCO false alarms, so the 2a count confirms, with blind tags, a pattern found in these photos; it was not tested on new photos. Only `night_or_low_light` and `text_or_document` were named before; the rates of the other tags are exploratory.
- One threshold (`t_95`); 2a has no misses, and its real photos are COCO photos (random and object-centred; the planned phone photos were replaced for lack of time). The tagging sample of 2a holds only random COCO photos; the 15 false alarms of Model C on the object-centred photos are listed and shown in a contact sheet, not tagged.

## F14. How much training data Model B needs

**1. Finding.** Model B (one linear layer on frozen CLIP features) reaches 95.2% on the SD v1.4 holdout with only 1,000 real + 1,000 fake training images; 18 times more data adds 2.5 points. More SD v1.4 data still helps the 7 unseen generators: accuracy at `t_95` +5.1 points (71.9% -> 77.0%), AP +6.5 points (79.8% -> 86.3%), most of it on VQDM, BigGAN and GLIDE. Accuracy at 0.5 shows almost none of this: it is flat at about 75% from 5,000 images per class on.

**2. What the papers say.**
- A study of the training set size: not found in the four papers we have as PDFs (Kuturin et al. 2026, CausalCLIP, DeeCLIP, our proposal).
- Liu et al. (CausalCLIP), p. 2, cites Cozzolino et al. 2024 for the "strong zero- and few-shot generalization" of frozen CLIP features. We did not read Cozzolino et al.; this is second hand.
- Ojha et al., Wang et al. and GenImage were not searched for this question.

**3. Our evidence.** Table `T10_data_size`, figure `results/figures_report/E4_data_size.png`, run folder `runs/E4_data_size/`, write-up `docs/experiments/E_data_size.md`. Model B retrained 15 times: 1,000, 2,500, 5,000, 10,000 and 18,000 images per class, seeds 42, 43, 44, everything else as Model B. Same holdout in every run; `t_95` from each run's own real holdout logits. Seed 42 at 18,000 gives back Model B exactly. Mean of 3 seeds (lowest-highest), in %:

| Images per class | Holdout accuracy | 7 unseen: accuracy at 0.5 | 7 unseen: accuracy at `t_95` | 7 unseen: AP | 7 unseen: TPR at 5% FPR |
|---|---:|---:|---:|---:|---:|
| 1,000 | 95.2 (95.0-95.5) | 72.5 (72.4-72.6) | 71.9 (71.7-72.3) | 79.8 (79.6-80.2) | 46.6 (46.1-47.7) |
| 2,500 | 96.4 (96.1-96.5) | 73.8 (73.3-74.6) | 73.9 (73.2-74.7) | 82.7 (82.0-83.7) | 50.7 (49.9-51.8) |
| 5,000 | 97.1 (97.0-97.2) | 74.7 (74.0-75.1) | 75.3 (74.5-76.0) | 84.7 (83.9-85.3) | 53.3 (51.9-54.4) |
| 10,000 | 97.5 (97.5-97.5) | 74.9 (74.4-75.6) | 76.5 (76.2-77.0) | 85.9 (85.5-86.5) | 55.2 (54.4-56.7) |
| 18,000 | 97.7 (97.7-97.8) | 74.8 (74.5-75.1) | 77.0 (76.8-77.3) | 86.3 (86.1-86.8) | 55.4 (55.1-55.9) |

- Per generator, accuracy at `t_95` from 1,000 to 18,000: VQDM 51.5 -> 58.9, BigGAN 50.7 -> 59.0, GLIDE 76.8 -> 83.1, Wukong 86.4 -> 92.0, ADM 58.1 -> 62.3, Midjourney 86.1 -> 87.5 (flat). AP: VQDM +14.3, BigGAN +16.4, ADM +6.3 points.
- The seed spread is at most 1.5 points everywhere; it is largest at 2,500 and 5,000, not at 1,000.

**4. Verdict.** No claim found in the papers we read; our own result. Of our four hypotheses (written before the run, `EXPERIMENTS_LOG.md`), one holds (holdout above 95% at 1,000, less than 3 points gain), one is not supported (we expected the unseen generators to gain less than the holdout; they gain as much at 0.5 and more at `t_95` and in AP), one is wrong (seed spread largest at 1,000) and one holds in part (VQDM and BigGAN stay below 60%, ADM goes just above).

**5. Explanation.** Why accuracy at 0.5 stops improving: with more data, the logits of the real holdout images move down, and `t_95` moves with them (mean logit +0.21 at 1,000, -0.86 at 18,000). The fixed threshold 0.5 (logit 0) stays where it is, so it becomes stricter as the data grows and misses more of the unseen fakes, which lie just above the real images. The ranking of fakes keeps improving (AP), and a threshold that follows the real images (`t_95`) shows it. This is the effect of F11 in a milder form. Why the hard generators gain most: not tested.

**6. Caveats.**
- One model on frozen features, one training generator. Models A and C were not tested and may need much more data.
- 3 seeds; the spread is a range of 3 values. The smaller sets are inside the larger ones and the test images are the same, so differences under about 1 point between sizes should not be read.
- `t_95` calls 6.6% to 7.1% of the real test images fake at every size, not 5% (as in F11). TPR at 5% FPR, which has exactly 5% false alarms, shows the same trend (+8.8 points).
- With 1,000 images per class the holdout (4,000 images) is larger than the training set, because the holdout stays fixed by design.

---

## Papers

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B. "Sanity Checks for Saliency Maps." Advances in Neural Information Processing Systems 31 (NeurIPS 2018). arXiv:1810.03292. https://arxiv.org/abs/1810.03292 (page numbers not found)
- Kuturin, L., Sotnikov, I., Khusnutdinov, M., Potemkin, M., Baranas, P., Korepanova, A., Kalashnikov, A. "Explaining AI-Image Detection: What the Heatmap Actually Shows." arXiv preprint arXiv:2607.29581, 2026. https://arxiv.org/abs/2607.29581
- Liu, B., Qin, Q., He, Q. "CausalCLIP: Causally-Informed Feature Disentanglement and Filtering for Generalizable Detection of Generated Images." AAAI 2026 (the PDF carries the AAAI 2026 copyright line). arXiv:2512.13285. https://arxiv.org/abs/2512.13285
- Keita, M., Hamidouche, W., Bougueffa Eutamene, H., Taleb-Ahmed, A., Hadid, A. "DeeCLIP: A Robust and Generalizable Transformer-Based Framework for Detecting AI-Generated Images." arXiv preprint arXiv:2504.19876, 2025. https://arxiv.org/abs/2504.19876
- Ojha, U., Li, Y., Lee, Y. J. "Towards Universal Fake Image Detectors that Generalize Across Generative Models." CVPR 2023, pp. 24480-24489 (venue and pages as cited in the CausalCLIP reference list; the arXiv page does not name the venue). arXiv:2302.10174. https://arxiv.org/abs/2302.10174
- Wang, S.-Y., Wang, O., Zhang, R., Owens, A., Efros, A. A. "CNN-generated images are surprisingly easy to spot... for now." CVPR 2020, pp. 8695-8704 (the arXiv page says "Accepted to CVPR 2020"; pages as cited in the CausalCLIP reference list). arXiv:1912.11035. https://arxiv.org/abs/1912.11035
- Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., Wang, Y. "GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image." Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pp. 77771-77782 (venue and pages as cited in the CausalCLIP reference list; the arXiv page does not name the venue). arXiv:2306.08571. https://arxiv.org/abs/2306.08571
