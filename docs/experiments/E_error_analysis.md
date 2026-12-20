# Experiment 2: error analysis (2a extra test, 2b GenImage)

Table: [`results/tables/T8_error_analysis.md`](../../results/tables/T8_error_analysis.md). Finding: F13 in [`results/FINDINGS.md`](../../results/FINDINGS.md). Output folder: `results/error_analysis/` (`extra/` for 2a, `genimage/` for 2b); pictures that show real photos of the extra test: `extra_test/Real_private/error_analysis/` (not in git). Script: [`scripts/error_analysis.py`](../../scripts/error_analysis.py).

**Status (2026-12-20):** done. Both tag sheets have more than 60 rows (2a: 300, 2b: 447), so each was cut to a sample of 60 rows drawn with seed 42 (`tags_sample.csv`, see Section 4). The tags were proposed by a vision-language model in a separate session and spot-checked by hand (Section 4, "Who tagged"); the error rate per tag is in T8, parts c and d, and in Section 6.

**Phone photos replaced (2026-12-20):** there was no time to take the planned phone photos. Experiment 1 now uses, as a third real set, 200 object-centred COCO photos of the same subjects as the fakes (`extra_test/RealCOCO_object`, see `E_extra_test.md`). Part a of this experiment was re-run with it (`error_analysis.py export --part extra`); results in Section 6. The tagging sample (`tags_sample.csv`) was not changed: it still holds only the random COCO photos, because it was drawn before the new set existed and no tag depends on it. Part b does not use the extra test and was not re-run.

## 1. Purpose

The numbers in T5 and T7 say how often the models are wrong, not on which images. This experiment collects the errors so they can be looked at and tagged:
- **2a:** which extra-test images does Model C get wrong at its real-only threshold `t_95`, and do Models A and B get the same images wrong?
- **2b:** which GenImage test images do all three of Models A, B and C get wrong at their own `t_95`? Errors shared by three different models point to images that are hard in general, not to a weakness of one model.

## 2. Hypotheses

Copied from `results/EXPERIMENTS_LOG.md`, entry "2026-12-20: Error analysis (Experiments 2a and 2b), plan and hypotheses written before the export". Written on 2026-12-20, before the export. Known before (from Experiment 1): Model C misses none of the 100 extra-test fakes and calls 23 of the 200 COCO photos fake at `t_95`.

- 2a: the 23 false alarms of Model C overlap little with those of A and B: fewer than half of them are also called fake by both A and B at their own `t_95`.
- 2a, after tagging: Model C's false-alarm rate is higher than its overall 12% among COCO photos tagged `text_or_document`, `screenshot` or `night_or_low_light`.
- 2b: at least 80% of the fakes that all three models miss come from ADM, VQDM and BigGAN (the generators where all three are weakest in T5).
- 2b: real photos that all three call fake are rare: fewer than 1% of the 8,000 real test images, because each model calls only about 4% to 8% fake at `t_95` and the three models are different.

## 3. Data

- **2a:** the extra-test images of Experiment 1 and their saved logits (`runs/E1_extra_test/logits_as_is.csv`): 50 ChatGPT and 50 Gemini images, 200 random COCO photos, and (since 2026-12-20, in place of the phone photos) 200 object-centred COCO photos. The ImageNet photos of the content control are not part of the extra test and are left out.
- **2b:** the 8 GenImage test sets (1,000 real + 1,000 fake each) and the saved logits of Models A, B and C (`runs/<run>/logits/<generator>.csv`, from `scripts/threshold_analysis.py`).
- All images went through the `jpeg` protocol before the models saw them. No image is scored again except for the occlusion maps (their logits are checked against the saved ones).

## 4. Method

- **Thresholds:** each model's `t_95` from its 2,000 real holdout logits (`src/thresholds.py`): A -4.10, B -0.87, C -7.59. A false alarm is a real photo with a logit above `t_95`; a miss is a fake image at or below it.
- **2a:** every error of Model C, with the logits and decisions of A, B and C (`extra/errors.csv`); a tag sheet with all 300 images (`extra/tags.csv`), so that an error rate per tag can be counted, not only the tags of the errors; contact sheets of the errors per set and type; occlusion maps of Model C for up to 10 errors of each type, the ones farthest from `t_95` first.
- **2b:** every image that all three models get wrong (`genimage/errors.csv`). There are 1,716, too many to tag, so the tag sheet (`genimage/tags.csv`) holds, for each generator and class, a random sample (seed 42) of 20 of these errors and 20 of the other images of the same group as the comparison, with a weight (group size / sample size) to scale the sample back. Groups with fewer than 20 errors are taken whole. Contact sheets per generator, class and sample; occlusion maps of Model C for at most one error per generator and type (the one farthest from C's `t_95`).
- **Occlusion maps:** the method that passed the deletion test (T6, F9): a gray 28 x 28 patch at 225 positions, Model C, same preprocessing as in testing. The batch of masked copies is lowered automatically if the GPU is full (speed only).
- **Tags, changed on 2026-12-20 after the export to a short fixed list:** real photos: `black_and_white`, `filter_or_edit`, `studio_or_product`, `close_up_or_pattern`, `night_or_low_light`, `text_or_document`, `other`; fakes: `illustration_or_art`, `smooth_or_low_detail`, `visible_artifacts`, `faces`, `text_in_image`, `other`. `night_or_low_light` and `text_or_document` come from the first list and are kept because the 2a hypothesis names them. The other real tags were chosen after looking at the contact sheets (Section 6, first impressions), so their error rates are exploratory, not a test. `portrait_blur` and `screenshot` (first list, for phone photos; the hypothesis also names `screenshot`) were left out; since the phone photos were replaced by COCO photos (see the status note), they will not come back; `zoom`, `filter`, `watermark` and `photo_style_or_illustration` were dropped or merged (`filter` into `filter_or_edit`, `photo_style_or_illustration` into `illustration_or_art`). No tag had been filled in when the list changed.
- **Sample of 60 for tagging (`error_analysis.py sample`, seed 42):** 2a: only the COCO photos, because Model C has no miss on the fakes: all 23 of C's false alarms and 37 of its 177 other COCO photos (weight 177/37). 2b: 15 rows from each of shared false alarms, shared misses, real comparison and fake comparison, each row weighted by its `tags.csv` weight times stratum size / 15. Written to `extra/tags_sample.csv` and `genimage/tags_sample.csv`; `tags.csv` keeps every row. In `tags_sample.csv`, set `reviewed` to 1 for every row looked at and put 1 in each tag column that applies (`notes` is free text).
- **Blind tagging (changed on 2026-12-20, before any tag was filled in):** the first version of `tags_sample.csv` was ordered by stratum and showed the group, the logits and the weights, so the row order alone gave away which images were errors. The same 60 rows per part (checked: same paths, same weights) are now shuffled with seed 42 and numbered in a column `row`. `tags_sample.csv` shows only `row`, `kind` (real or fake, which tells which tag columns apply) and the tag columns. Everything that reveals the group goes to a key file next to it, `tags_sample_key.csv`. That includes the path, which in 2b names the generator folder (most shared misses come from ADM, VQDM and BigGAN). It also holds the generator, `error_C` / `sample`, the logits, the stratum sizes and the weights. `error_analysis.py count` joins the key back in by `row`, so the tagger must not change that column; sorting or reordering rows is fine. Re-running `sample` keeps filled tags, matched by path through the key. The tagging is therefore blind to the group: neither the sheet nor the CSV handed to the tagger shows whether an image is an error or a comparison image.
- **Numbered contact sheets for tagging (`error_analysis.py sheets`):** one picture per sample with all 60 images in the shuffled order; the number above each image is its `row` in `tags_sample.csv`. Each image is labelled only with its number and with real or fake, not with the generator or the group. The 2a sheet shows real photos and is saved in `extra_test/Real_private/error_analysis/extra/tags_sample_sheet.jpg` (not in git); the 2b sheet is `results/error_analysis/genimage/tags_sample_sheet.jpg`. They were made for tagging by the authors (Nadeen 2a, Ali 2b); in the end the tags came from the separate session described under "Who tagged", which saw single numbered images instead of the sheets.
- **Who tagged (2026-12-20):** the tags were proposed by a vision-language model in a separate session. That session saw only the images and their row numbers: the 60 images of each sample were copied to a git-ignored folder `tag_images/<part>/001.jpg` ... `060.jpg` (JPEG files copied without re-encoding, metadata removed, pixels checked unchanged; the PNG fakes of 2b saved as JPEG quality 95, as the models saw them), with a blank sheet holding only `row`, `kind`, `reviewed` and the tag columns, and a guide with a one-line definition of each tag and the rule "1 if the tag clearly applies, empty otherwise, several tags allowed, none is fine" (`tag_images/TAGGING_GUIDE.md`). It did not see paths, generators, groups, logits or weights, and was not shown this repository, so the tagging was blind to the group. Its sheets were checked before use: every row present once, `kind` equal to the sample, every row reviewed, only `1` or empty, no tag of the wrong class; 2b has 30 real and 30 fake rows. The tags were copied into `tags_sample.csv` by row. Nadeen then checked 10 rows per sample by eye (drawn at random, seed 7: rows 4, 14, 19, 32, 33, 37, 44, 48, 49, 54 in both): **0 of the 20 rows were corrected.**
- **Count:** `error_analysis.py count` gives, for each tag, the share of reviewed images with that tag that are errors, re-weighted with `sample_weight` (it uses `tags_sample.csv` where it exists; without a sample it would use `tags.csv`). Each class also gets two reference rows, "(all reviewed)" and "(no tag)". The 95% Wilson interval of a weighted rate uses the effective sample size (sum of weights squared / sum of squared weights), so rows with large weights count for less. For the comparison of errors against comparison rows, Fisher's exact test on the unweighted counts.
- **Privacy:** pictures that show real photos of the extra test (both COCO sets) are written to `extra_test/Real_private/` only. The tag sheet lists their file names. GenImage pictures are treated like the heatmap figures of the report.

## 5. How to reproduce

```
.venv\Scripts\python scripts\extra_test.py                     # Experiment 1 first (logits of the extra test)
.venv\Scripts\python scripts\error_analysis.py export          # parts a and b, with occlusion maps (about 2 minutes)
.venv\Scripts\python scripts\error_analysis.py sample          # 60-row samples to tag (seed 42), shuffled, group in tags_sample_key.csv
.venv\Scripts\python scripts\error_analysis.py sheets          # numbered contact sheet per sample (about 20 seconds)
   ... copy the 60 images of each sample to tag_images\<part>\NNN.jpg with a blank sheet (git-ignored; Section 4, "Who tagged"),
   ... tag them blind, check the filled sheets and copy the tags into results\error_analysis\<part>\tags_sample.csv by row ...
.venv\Scripts\python scripts\error_analysis.py count           # error rate per tag
.venv\Scripts\python scripts\make_report.py                    # table T8
```

`--part extra` or `--part genimage` runs one part; `--no-heatmaps` skips the maps (no GPU needed). Running `export` again never overwrites a filled tag: tags are matched by path, and tagged rows that are no longer in the list are kept at the end. Contact sheets are JPEG (quality 85) to keep the repository small. Time on an RTX 3050 Ti Laptop GPU: 2 minutes 13 seconds with the maps.

Files: `tag_counts.csv` (error rate per tag, both parts); `extra/errors.csv`, `extra/tags.csv`, `extra/tags_sample.csv`, `extra/tags_sample_key.csv`, `extra/summary.csv`; `genimage/errors.csv`, `genimage/tags.csv`, `genimage/tags_sample.csv`, `genimage/tags_sample_key.csv`, `genimage/tags_sample_sheet.jpg`, `genimage/summary.csv`, `genimage/thresholds.csv`, `genimage/sheets/*.jpg` (28 sheets), `genimage/heatmaps_misses.png`, `genimage/heatmaps_false_alarms.png` with their `occlusion_*.npy` and `.csv`. In `extra_test/Real_private/error_analysis/extra/`: the contact sheets of the 23 random COCO and the 15 object-centred COCO false alarms (`contact_RealCOCO_object_false_alarms.jpg`), the occlusion maps of the 10 farthest from `t_95`, and the numbered sheet of the 2a sample (`tags_sample_sheet.jpg`).

## 6. Results

Export run on 2026-12-20, `.venv` (Python 3.12.10, torch 2.5.1+cu121), RTX 3050 Ti Laptop GPU; code at commit `4d774e8`, then the contact sheets changed to JPEG and the figure titles fixed (no number changed). The occlusion maps reproduce the saved logits of Model C (largest difference 0.008).

**2a, extra test (Model C at `t_95`).**

| Set | Images | Errors of C | Also wrong for A | Also wrong for B | Wrong for A, B and C |
|---|---:|---:|---:|---:|---:|
| COCO photos (false alarms) | 200 | 23 | 7 | 10 | 3 |
| ChatGPT (misses) | 50 | 0 | | | 0 |
| Gemini (misses) | 50 | 0 | | | 0 |

On the whole sets: A calls 16 COCO photos fake and misses 11 ChatGPT and 12 Gemini images; B calls 22 COCO photos fake and misses 2 Gemini images (T8, part a). Model C has no miss, so there are no occlusion maps of misses; the maps of its 10 clearest false alarms are in the private folder.

**2a, object-centred COCO photos (added 2026-12-20, replacing the phone photos).** Re-run of part a with the third real set of Experiment 1 (200 COCO val2017 photos where one object of a subject of our prompts fills at least 25% of the image).

| Set | Images | Errors of C | Also wrong for A | Also wrong for B | Wrong for A, B and C |
|---|---:|---:|---:|---:|---:|
| Object-centred COCO (false alarms) | 200 | 15 | 2 | 2 | 0 |

On the whole set: A calls 13 photos fake and B 10. C's 15 false alarms are spread over 11 of the 25 categories (at most 3 in one, bench). The occlusion maps of the 10 false alarms farthest from `t_95` now come from both COCO sets: 7 random COCO, 3 object-centred (same private folder). The earlier maps of random COCO photos that dropped out of the 10 were overwritten.

**2b, GenImage (wrong for all three at their own `t_95`).**

| Generator | Fakes missed by A / B / C | Missed by all three | Share of C's misses | Real photos called fake by A / B / C | By all three |
|---|---|---:|---:|---|---:|
| Midjourney | 437 / 189 / 87 | 39 | 45% | 44 / 67 / 38 | 3 |
| SD v1.4 | 2 / 8 / 0 | 0 | | 36 / 62 / 43 | 1 |
| SD v1.5 | 2 / 7 / 0 | 0 | | 47 / 66 / 42 | 4 |
| ADM | 979 / 687 / 866 | 631 | 73% | 47 / 70 / 50 | 10 |
| GLIDE | 926 / 252 / 322 | 137 | 43% | 50 / 76 / 44 | 3 |
| Wukong | 12 / 82 / 0 | 0 | | 54 / 75 / 51 | 0 |
| VQDM | 983 / 739 / 703 | 581 | 83% | 40 / 65 / 49 | 3 |
| BigGAN | 995 / 744 / 334 | 301 | 90% | 34 / 61 / 47 | 3 |
| **All 8** | 4,336 / 2,708 / 2,312 | **1,689** | 73% | 352 / 542 / 364 | **27** |

(out of 1,000 fakes and 1,000 real photos per generator)

**Hypotheses, checked.**
- 2a, fewer than half of C's false alarms shared with both A and B: **holds** (3 of 23). A shares 7 of them, B 10. On the object-centred COCO photos (added later, not part of the hypothesis): 0 of 15.
- 2a, Model C's false-alarm rate above its overall 12% among COCO photos tagged `text_or_document`, `screenshot` or `night_or_low_light`: **not shown**. `screenshot` was dropped from the list; the 8 photos with either of the two others give 17.3% (95% CI 3.1-58.1), text 21.8% (4.0-65.2, 7 photos), night 29.5% (3.4-83.3, 3 photos). The point estimates are above 12%, but with 8 photos the intervals include it.
- 2b, at least 80% of the shared misses from ADM, VQDM and BigGAN: **holds** (1,513 of 1,689, 90%).
- 2b, shared false alarms under 1% of the 8,000 real test photos: **holds** (27, 0.34%).

**Error rate per tag (T8, parts c and d).** Rates are re-weighted to the full sets; in brackets the 95% interval.

2a, Model C's false alarms among the random COCO photos (sample: all 23 false alarms and 37 of the other 177):

| Tag | Tagged photos | False alarms among them | Rate (95% CI) |
|---|---:|---:|---:|
| (all reviewed) | 60 | 23 | 11.5% (5.1-23.8) |
| black_and_white | 5 | 5 | 100% (56.5-100) |
| filter_or_edit | 12 | 11 | 69.7% (35.2-90.7) |
| black-and-white or edited | 16 | 15 | 75.8% (45.5-92.2) |
| neither | 44 | 8 | 4.4% (1.1-15.9) |
| text_or_document | 7 | 4 | 21.8% (4.0-65.2) |
| night_or_low_light | 3 | 2 | 29.5% (3.4-83.3) |
| close_up_or_pattern | 4 | 1 | 6.5% (0.3-58.9) |
| studio_or_product, other | 0 | | |
| (no tag) | 36 | 7 | 4.8% (1.1-18.3) |

15 of C's 23 false alarms are black-and-white or edited, against 1 of the 37 other photos (Fisher's exact test p = 1e-7).

2b, images wrong for all three models (sample: 15 errors and 15 comparison images per class):

| Class | Tag | Errors with tag (of 15) | Comparison images with tag (of 15) | Fisher p |
|---|---|---:|---:|---:|
| real | black-and-white or edited | 8 | 3 | 0.13 |
| real | close_up_or_pattern | 7 | 4 | 0.45 |
| real | studio_or_product | 2 | 1 | |
| real | night, text, other | 0 | 4 | |
| real | (no tag) | 1 | 6 | |
| fake | smooth_or_low_detail | 9 | 6 | 0.47 |
| fake | visible_artifacts | 4 | 5 | 1.0 |
| fake | text_in_image | 2 | 4 | |
| fake | faces | 0 | 2 | |
| fake | illustration_or_art | 0 | 0 | |
| fake | (no tag) | 3 | 2 | |

Re-weighted, 0.89% of black-and-white or edited GenImage real photos are called fake by all three against 0.20% of the others (overall 0.34%), but the intervals run from 0% to 50% or more, because a few comparison rows carry weights of about 530. The 15 shared misses in the sample come from ADM and GLIDE (4 each), BigGAN (3), Midjourney and VQDM (2 each); the comparison fakes from all 8 generators, so tag differences among the fakes are mixed with generator differences.

**First impressions by eye (before tagging; the tags above test them).**
- Of the 23 COCO photos Model C calls fake, 5 are black-and-white and about 5 more look edited: faded colours, a dark vignette, a white frame, or strong HDR.
- The 27 GenImage real photos that all three call fake look similar: black-and-white or faded "vintage" photos, a Polaroid frame, studio product shots on a plain background, macro shots with a blurred background, and repeating patterns (balconies, a honeycomb, straw).
- The fakes all three miss on Midjourney look like ordinary, slightly soft photos of animals and objects (20 of 39 seen). The occlusion maps of the missed fakes are spread over the whole image, with no single region.

## 7. What it means

- **Most errors on the hard generators are shared.** 73% of Model C's misses are also missed by A and B, up to 90% on BigGAN. Three models that differ (a fine-tuned CNN, a linear probe on frozen CLIP, CLIP with LoRA) fail on mostly the same fakes. This fits the explanation of F7 and F11: on ADM, VQDM and BigGAN the fakes lie inside the band of real photos for every model, so no threshold separates them.
- **False alarms are mostly model-specific.** Each model calls 352 to 542 of the 8,000 real test photos fake at `t_95`, but only 27 photos are called fake by all three; on COCO 3 of Model C's 23. So false alarms depend on the model, not mainly on the photo. A combination of models (for example "fake only if two of three agree") could lower false alarms; we did not test it, and choosing such a rule would need the holdout, not these numbers.
- **Black-and-white and edited photos are a weak spot of Model C on COCO.** With blind tags, 15 of its 23 COCO false alarms are such photos, and 76% of such photos are called fake against 4% of the others. For a user this means that, at least on photos like COCO's, an old-looking or filtered photo is much more likely to be flagged than an ordinary one. On GenImage the shared false alarms lean the same way (8 of 15 against 3 of 15) but the sample is too small to tell. Studio and macro photos, part of the first impression, are not confirmed: no tagged COCO photo was a studio shot, and close-ups are not more common among the GenImage errors than among the comparison photos beyond chance.
- **No tag explains the shared misses.** The fakes all three models miss look like the others by tag: `smooth_or_low_detail` 9 of 15 against 6 of 15, `visible_artifacts` 4 against 5. What makes them hard is not visible to the tagger as a style; it fits F7 and F11, where these fakes lie inside the real band for every model.
- **What the papers say.** A study of which images are misclassified, or of black-and-white, filtered or studio photos as false alarms: not found in the papers we read (Kuturin et al. 2026, CausalCLIP, DeeCLIP, our proposal; searched for "failure", "false positive", "grayscale", "black-and-white", "filter", "misclassif").

## 8. Limits

- **One tagger, a model:** the tags come from one vision-language model, with no second rater. We checked 20 of its 120 rows by eye (none corrected), not all of them; tags we did not check may be wrong in ways the 20 do not show. The spot-check was not blind: Nadeen had seen the export's contact sheet of the 23 COCO false alarms.
- **Image size in 2b:** the images keep their original pixels and so their size, and each generator's fakes have their own size (BigGAN 128 px, ADM, GLIDE and VQDM 256 px, SD and Wukong 512 px, Midjourney 1024 px). Most shared misses come from the small-image generators, so the size can hint at the group even though nothing else does, and `smooth_or_low_detail` may partly describe low resolution. In 2a all images are COCO photos of similar size, so this does not apply.
- **The 2a pattern was found in the same photos:** black-and-white and edited photos were first noticed by eye on the 23 COCO false alarms, and the `filter_or_edit` tag was added after that. The blind count confirms the pattern in these photos; it was not tested on new photos.
- **2a has only one kind of error** (false alarms on COCO, no misses). The planned phone photos were replaced by object-centred COCO photos, so all real photos in 2a are web photos from one source, not photos taken by us.
- **The tagged rows are samples:** 2b's sheet is already a sample (20 errors and 20 other images per generator and class, 447 rows), and only 60 rows of each sheet are tagged (15 per stratum in 2b; 23 false alarms and 37 other COCO photos in 2a). Rates per tag are re-weighted but rest on small numbers; the GenImage rates mix generators.
- **One threshold (`t_95`)** for every model; at 0.5 the errors of Model C would be very different (F8).
- The occlusion maps show where hiding a patch changes Model C's logit; for the missed fakes (logits far below `t_95`) they show little (F9 caveats).

## 9. Surprises

- How strong the black-and-white and edit effect is on COCO: 15 of 16 such photos in the sample are Model C false alarms. In GenImage it points the same way but is not significant.
- Studio photos, part of the first impression, did not appear among the tagged COCO photos at all, and in 2b only 3 real photos got the tag.
- Only 3 of Model C's 23 COCO false alarms are shared by all three models, and none of its 15 on the object-centred COCO photos, so even on the same new kind of photo the models fail on different photos.
- Model A misses 11 ChatGPT and 12 Gemini images that Model C catches; on GenImage, A misses almost all fakes of ADM, GLIDE, VQDM and BigGAN (926 to 995 of 1,000) at `t_95`.
