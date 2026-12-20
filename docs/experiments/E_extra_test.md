# Experiment 1: extra test on ChatGPT and Gemini images, with COCO photos as the real images

Table: [`results/tables/T7_extra_test.md`](../../results/tables/T7_extra_test.md). Figure: [`results/figures_report/E1_extra_test.png`](../../results/figures_report/E1_extra_test.png). Finding: F12 in [`results/FINDINGS.md`](../../results/FINDINGS.md). Run folder: `runs/E1_extra_test/`. Scripts: [`scripts/sample_coco.py`](../../scripts/sample_coco.py), [`scripts/sample_coco_object.py`](../../scripts/sample_coco_object.py), [`scripts/extra_test.py`](../../scripts/extra_test.py).

## 1. Purpose

Every number so far comes from GenImage: fakes from 8 older generators, real photos from ImageNet, and thresholds set on ImageNet photos. This experiment asks two things with images from outside GenImage:
1. Does the real-only threshold `t_95` still call about 5% of real photos fake when the photos are not from ImageNet? (Point 3 of K7 and the main limit of F11.)
2. Do our seven models catch fakes from two current tools, ChatGPT and Gemini?

The plan was to use our own phone photos of the same 50 subjects as the real images.

**The phone photos were replaced (2026-12-20).** There was no time to collect them. In their place there are two sets of COCO photos:
- 200 COCO photos drawn at random. These are mostly everyday scenes.
- 200 object-centred COCO photos of the subjects of our fakes (`RealCOCO_object`).

The object-centred set keeps what the phone photos were meant to give on content: real photos of the same kinds of subjects as the fakes, from a source other than ImageNet. It cannot give what is special about phone photos: our cameras, phone processing and phone-style compression. COCO photos are web photos from Flickr, like the ImageNet photos the thresholds were set on, so they are a milder test of question 1 than phone photos would have been.

A set of 200 ImageNet photos is added as a content control (section 4). The `extra_test/Real` folder for phone photos is no longer in the default list of `extra_test.py`.

## 2. Hypotheses

Copied from `results/EXPERIMENTS_LOG.md`.

From the entry "2026-12-11: Extra test set, plan and hypotheses written before any image exists", written on 2026-12-11, word for word:
- False alarms: the thresholds were set on ImageNet-style photos, so the 5% rate may not hold on phone photos. This is the first test of it on a different kind of real image.
- Newer tools: we expect fewer fakes caught than on the SD-like generators, as with the other unseen generators in the main table.
- Sample size: with 50 images per tool the intervals are wide (about ±14 points near 50%), so only large differences between tools or models will count.

From the entry "2026-12-20: Extra test with COCO photos as the real images, hypotheses written before the run", written on 2026-12-20, before the run:
- False alarms on COCO at `t_95`: close to what `t_95` gives on the GenImage real test images, so about 4% to 6% for Models A and C and about 6% to 9% for the five models on frozen features; every model between 3% and 12%.
- Fakes caught: the two tools are far from SD v1.4, so we expect them to be caught less often than SD v1.4, SD v1.5 and Wukong. At `t_95` no model catches more than 80% of either tool, and Model A (the ResNet-50) catches the fewest.
- Model C against Model B: at `t_95`, Model C catches more fakes than Model B, as on the unseen GenImage generators (F11), but with 50 images per tool the difference only counts if the Wilson intervals do not overlap.
- Size-matched control: CLIP and the ResNet-50 both shrink every image to 224 pixels anyway, so reducing the shorter side to 1024 first changes the share of fakes caught by less than 10 points for every model and tool. The COCO photos (about 640 x 480) are not changed by this step.

From the entry "2026-12-20: Experiment 1 and 2a with object-centred COCO photos, plan and hypotheses, written before the run", written on 2026-12-20, before the selection and the run (numbered O1 to O5 here):
- O1. `t_95` does not hold on the object-centred COCO photos either: for at least 5 of the 7 models the 95% Wilson interval of the FPR at `t_95` lies above 5%.
- O2. Content explains little of the COCO false alarms: for every model, the FPR at `t_95` on RealCOCO_object is within 5 points of that on RealCOCO.
- O3. Model C: FPR at `t_95` on RealCOCO_object at least 8% (ImageNet control: 3%), because the photos come from another source with another size (COCO about 640 x 480, ImageNet holdout about 500 x 375).
- O4. TPR at 5% FPR against RealCOCO_object is within 10 points of that against RealCOCO for every model and tool, and Model A stays the lowest.
- O5. (2a) Fewer than a third of Model C's false alarms on RealCOCO_object are also false alarms of A and B (on RealCOCO: 3 of 23).

## 3. Data

- **Fakes:** `extra_test/fakeChatgpt` (50 PNG files, median size 1536 x 1024) and `extra_test/fakeGemini` (50 JPEG files, median 1752 x 2336), made by us in December 2026. Both folders are in git. The collection guide (`results/EXTRA_TEST_GUIDE.md`) asks for the prompt "a photo of a <ImageNet class>" from its list of 50 classes, and for the first image each tool gives. The file names show that not every image follows that list (for example "Happy Golden Retriever on the Grass"), and we cannot check afterwards whether only the first image was kept. Looked at as a contact sheet: all 100 images show one centred animal or object, the same 50 subjects for both tools. Most ChatGPT images look like studio shots on a plain or marble background; the Gemini images look like casual photos on a table or outdoors. No visible watermark in the contact sheet (thumbnails of 156 px, so a small mark could be missed; the error analysis of Experiment 2a tags watermarks image by image).
- **Real photos:** `extra_test/RealCOCO`, 200 photos drawn by `scripts/sample_coco.py` from the 5,000 photos of COCO val2017 in `Real.zip` (file names sorted, then `numpy.random.default_rng(42).choice`). The list with sizes and SHA-256 is in `results/extra_test/realcoco_files.csv`. Median size 640 x 480 (shorter side 428 px). COCO photos are everyday scenes, often with several objects and people. The folder is not in git (`extra_test/Real*/` is ignored).
- **Content control:** `extra_test/RealImageNet`, 200 real ImageNet photos, 25 drawn with seed 42 from the real ("nature") val images of each of the 8 GenImage test folders (`scripts/sample_imagenet.py`; list with sources and SHA-256 in `results/extra_test/realimagenet_files.csv`; the 8,000 file names are all different, so no photo can be drawn twice). Median size 500 x 375. ImageNet photos are mostly centred on one object, like our fakes. They come from the same source as the real holdout photos that set `t_95`, and they are part of the GenImage test sets of T5. Not in git.
- **Object-centred COCO photos (replace the phone photos):** `extra_test/RealCOCO_object`, 200 photos from COCO val2017 chosen by `scripts/sample_coco_object.py` with the COCO 2017 annotations (`instances_val2017.json` from `annotations_trainval2017.zip`, kept in `extra_test/RealCOCO_annotations/`, not in git).
  - Mapping: our 50 subjects are those the fakes show (the ChatGPT file names; the Gemini images follow the same numbers, checked by eye, with two swaps inside the list: 03/04 are both dogs, 10/11 are espresso cup and teapot). They are mapped to COCO categories in `results/extra_test/coco_subject_mapping.csv`. 32 subjects match one of 28 categories, for example hen and goose to bird, cheeseburger to sandwich (closest category), scooter to motorcycle, taxi to car, minibus to bus. 18 are unmatched: goldfish, teapot, lemon, pomegranate, strawberry, pineapple, bell pepper, cucumber, cabbage, cauliflower, baguette, frying pan, washing machine, sunglasses, running shoe, lamp, mosque, fountain. So 32 of each tool's 50 fakes show a subject that the real set can contain.
  - Selection: a photo is a candidate when its largest annotated object (by mask area, any category, no tie) is of a mapped category, is not a crowd region and covers at least 25% of the photo. Photos already in RealCOCO are left out, so the two COCO sets do not overlap. 366 candidates in 25 categories; backpack, bottle and mouse have none.
  - Draw: equal quota per category, all candidates of the small categories, seed 42. Drawn per category: 13 or 14 for car, motorcycle, bus, bench, cat, dog, pizza, chair, laptop and refrigerator; fewer for the rest (sandwich 12, umbrella 8, banana 7, cell phone 7, bicycle 6, horse 5, microwave 5, clock 5, orange 4, keyboard 3, bird 2, cup 2, traffic light 1, remote 1, toaster 1). Lists: `results/extra_test/realcoco_object_categories.csv`, `results/extra_test/realcoco_object_files.csv` (file, category, object share, SHA-256).
  - Median size 640 x 480 (shorter side 428 px), the same as RealCOCO. The object covers 25% to 93% of the photo (a quarter of the photos above 50%). By eye: one large subject per photo, but often with other things in the frame (a cat on a car or a chair, a rider on a motorcycle), and mostly amateur photos, not studio shots. Not in git.
- No file was skipped: there is no HEIC file. None of the 700 images has an EXIF rotation note.

## 4. Method

- **Steps for every image:** open, turn upright with `PIL.ImageOps.exif_transpose` (the web app does the same; decision of 2026-12-19), convert to RGB, then the `jpeg` protocol (re-encode to JPEG quality 95 in memory), then each model's own preprocessing. This is the same chain as for every GenImage test image, plus the upright step.
- **Models:** the seven main-table runs, from their saved `best.pt` (SHA-256 checked against `MANIFEST.csv` on 2026-12-20, all 7 match). No training. Models B, D v1, D v2, D v2 + aug and B + aug get the CLIP ViT-L/14 image embedding (half precision, as when the features were saved); Model C runs CLIP with its LoRA weights; Model A is the ResNet-50.
- **Thresholds:** 0.5 (logit 0), and `t_95` and `t_99` of each model, from the logits of its 2,000 real ImageNet holdout images (`runs/<run>/logits/holdout.csv`, `src/thresholds.py`). They are in `thresholds.csv`. Nothing is set or chosen on the extra-test images.
- **Numbers:** for each model and threshold, the false-alarm rate on each real set and the share of fakes caught per tool, each with a 95% Wilson interval (`src/metrics.wilson_interval`); AP of each tool's 50 fakes against each real set (no threshold; a random ranking gives the share of fakes, 50 / 250 = 20%).
- **Added after the first look at the numbers, as a comparison only:** the share of fakes caught when the threshold is set on the real set itself so that exactly 5% of it is called fake ("TPR at 5% FPR", as in F11). It was added because `t_95` calls 8% to 14% of the COCO photos fake, which raises the share of fakes caught; this yardstick puts every model at the same false-alarm rate. It uses the real extra-test photos, so it is not a result of our rule and chooses nothing. File: `tpr_at_5pct_fpr.csv`.
- **Content control (asked for after the first results, comparison only):** the ImageNet photos are scored like the COCO photos. Reported per model: false alarms at `t_95` on them, and the share of fakes caught at exactly 5% false alarms against them, next to the COCO numbers. Hypotheses were written in the log before this run (entry "2026-12-20: Extra test, content control with ImageNet photos"). Because the photos come from the same source as the holdout, their false-alarm rate is expected near 5% and says nothing about whether the threshold carries over. The control chooses nothing.
- **Object-centred COCO photos (added on 2026-12-20, in place of the phone photos):** scored like the other real sets, with the same thresholds and the same numbers (false alarms at 0.5, `t_95`, `t_99`; TPR at 5% FPR and AP of each tool against this set). Unlike the ImageNet control, this set is not from the holdout's source, so its false-alarm rate is a test of whether `t_95` carries over. It has the same source and size as RealCOCO, so the two COCO sets differ mainly in content (scenes against one large subject). Hypotheses O1 to O5 were logged before the photos were selected.
- **Control (size-matched pass):** every image is first reduced so that its shorter side is 1024 px (never enlarged), then the same steps. It changes the Gemini images (shorter side 1752) and the few ChatGPT images above 1024 px; it changes no COCO photo.

## 5. How to reproduce

```
.venv\Scripts\python scripts\sample_coco.py        # once: 200 COCO photos into extra_test\RealCOCO
.venv\Scripts\python scripts\sample_imagenet.py    # once: 200 ImageNet photos into extra_test\RealImageNet
   ... download http://images.cocodataset.org/annotations/annotations_trainval2017.zip (253 MB)
       into extra_test\RealCOCO_annotations\ (not in git) ...
.venv\Scripts\python scripts\sample_coco_object.py # once: 200 object-centred COCO photos into extra_test\RealCOCO_object
.venv\Scripts\python scripts\extra_test.py
.venv\Scripts\python scripts\make_report.py
```

`sample_coco.py` needs `extra_test\Real.zip` (the 5,000 photos of COCO val2017); `sample_imagenet.py` needs the GenImage test folders in `dataset\` and `results\index.csv`. `extra_test.py` scores every image once per condition and saves the logits in `runs\E1_extra_test\logits_<condition>.csv`, keyed by path and SHA-1 of the file; a later run scores only new or changed images. `sample_coco_object.py` reads the annotations straight from the zip (only `instances_val2017.json`) and the photos from `extra_test\Real.zip`, and takes a few seconds. Options: `--real-folders` (default `extra_test/RealCOCO extra_test/RealCOCO_object extra_test/RealImageNet`), `--conditions`, `--batch-size` (speed only, halved automatically if the GPU is full). About 1 minute 45 seconds for the 300 images and both conditions on an RTX 3050 Ti Laptop GPU, most of it for loading the models.

Files in `runs\E1_extra_test\`: `experiment.yaml`, `images.csv` (every file with its size, format, rotation note and SHA-1), `thresholds.csv`, `logits_as_is.csv`, `logits_size_matched.csv`, `rates.csv`, `average_precision.csv`, `tpr_at_5pct_fpr.csv`, `figures\extra_test.png`, `run_log.txt`.

## 6. Results

Run on 2026-12-20, `.venv` (Python 3.12.10, torch 2.5.1+cu121), RTX 3050 Ti Laptop GPU. The logits were computed at commit `3aeced3`. The first start stopped after saving them, while drawing the figure (a Wilson bound of about 1e-17 instead of 0 made an error bar negative); the bound and the figure layout were fixed and the comparison table was added (commits `b910fff`, `df25be2`), and the script was run again from the saved logits. No logit was computed twice.

All numbers in %, 95% Wilson interval in brackets. Full table: T7.

**False alarms on the 200 COCO photos.**

| Model | at 0.5 | at `t_95` (target 5) | at `t_99` (target 1) |
|---|---:|---:|---:|
| A | 1 (0-4) | 8 (5-13) | 1 (0-4) |
| B | 8 (5-13) | 11 (7-16) | 4 (2-7) |
| C | 0 (0-3) | 12 (8-17) | 5 (3-9) |
| D v1 | 8 (5-12) | 11 (7-16) | 3 (1-6) |
| D v2 | 8 (5-12) | 14 (10-19) | 3 (1-6) |
| D v2 + aug | 4 (2-7) | 14 (9-19) | 2 (1-6) |
| B + aug | 6 (3-10) | 12 (8-17) | 2 (1-4) |

For comparison, on the GenImage real test images (ImageNet val photos) `t_95` calls 3.8% to 5.1% fake for Model C, 3.4% to 5.4% for Model A and 5.5% to 8.8% for the five models on frozen features (F11).

**Fakes caught, per tool (50 each).**

| Model | ChatGPT at 0.5 | ChatGPT at `t_95` | Gemini at 0.5 | Gemini at `t_95` | ChatGPT at 5% FPR on COCO (comparison) | Gemini at 5% FPR on COCO (comparison) |
|---|---:|---:|---:|---:|---:|---:|
| A | 52 (39-65) | 78 (65-87) | 46 (33-60) | 76 (63-86) | 64 (50-76) | 62 (48-74) |
| B | 98 (90-100) | 100 (93-100) | 92 (81-97) | 96 (87-99) | 98 (90-100) | 86 (74-93) |
| C | 18 (10-31) | 100 (93-100) | 20 (11-33) | 100 (93-100) | 94 (84-98) | 96 (87-99) |
| D v1 | 100 (93-100) | 100 (93-100) | 88 (76-94) | 96 (87-99) | 98 (90-100) | 78 (65-87) |
| D v2 | 96 (87-99) | 96 (87-99) | 86 (74-93) | 92 (81-97) | 96 (87-99) | 78 (65-87) |
| D v2 + aug | 94 (84-98) | 98 (90-100) | 90 (79-96) | 96 (87-99) | 96 (87-99) | 92 (81-97) |
| B + aug | 96 (87-99) | 100 (93-100) | 98 (90-100) | 100 (93-100) | 96 (87-99) | 94 (84-98) |

At `t_99` the CLIP models catch 90% to 96% of the ChatGPT images and 72% to 94% of the Gemini images; Model A 46% and 38% (T7).

**AP against the COCO photos** (random ranking: 20): ChatGPT / Gemini: A 81.6 / 74.9, B 96.1 / 90.0, C 91.2 / 92.2, D v1 95.7 / 85.9, D v2 93.5 / 88.4, D v2 + aug 96.0 / 92.5, B + aug 96.3 / 94.0.

**Size-matched control.** No COCO photo is changed, so the false alarms are the same. At `t_95` one image changes in the whole table (Model A, Gemini, 38 -> 37 of 50); at `t_99` at most 2 images per cell (D v2, Gemini, 36 -> 38). At 0.5 Model C catches 17 instead of 10 of the 50 Gemini images (20% -> 34%); the other cells at 0.5 change by 0 to 3 images. AP changes by at most 1.4 points (Model C, Gemini, 92.2 -> 93.7).

**Content control: 200 ImageNet photos (comparison only).** Scored on 2026-12-20 at commit `ad078b9` (hypotheses committed before the run); the 300 images above were read from the saved logits and did not change. In %, 95% Wilson interval in brackets:

| Model | Photos called fake at `t_95`: COCO | Photos called fake at `t_95`: ImageNet (control) | ChatGPT caught at 5% FPR vs COCO | ChatGPT caught at 5% FPR vs ImageNet | Gemini caught at 5% FPR vs COCO | Gemini caught at 5% FPR vs ImageNet |
|---|---:|---:|---:|---:|---:|---:|
| A | 8 (5-13) | 6 (3-10) | 64 (50-76) | 74 (60-84) | 62 (48-74) | 70 (56-81) |
| B | 11 (7-16) | 8 (5-12) | 98 (90-100) | 98 (90-100) | 86 (74-93) | 90 (79-96) |
| C | 12 (8-17) | 3 (1-6) | 94 (84-98) | 100 (93-100) | 96 (87-99) | 100 (93-100) |
| D v1 | 11 (7-16) | 8 (5-13) | 98 (90-100) | 100 (93-100) | 78 (65-87) | 90 (79-96) |
| D v2 | 14 (10-19) | 7 (4-11) | 96 (87-99) | 96 (87-99) | 78 (65-87) | 90 (79-96) |
| D v2 + aug | 14 (9-19) | 8 (5-13) | 96 (87-99) | 96 (87-99) | 92 (81-97) | 92 (81-97) |
| B + aug | 12 (8-17) | 10 (6-14) | 96 (87-99) | 96 (87-99) | 94 (84-98) | 96 (87-99) |

- Against the ImageNet photos, every model catches the same number of fakes or more than against the COCO photos (0 to 6 more of 50, per model and tool); none catches fewer. AP against the ImageNet photos is higher than against COCO for all 14 model-and-tool pairs (for example Model B, Gemini: 94.8 against 90.0; Model C, ChatGPT: 94.9 against 91.2). All differences are within the Wilson intervals.
- False alarms at `t_95` on the ImageNet photos: 3% (C) to 10% (B + aug), close to the T5 values, as expected for photos from the holdout's source.
- Model C's median logit: ImageNet photos -8.97, COCO photos -8.70, ChatGPT -4.40, Gemini -3.32.

**Object-centred COCO photos (in place of the phone photos).** Scored on 2026-12-20; `experiment.yaml` says `git_commit: e321a0b-dirty`: the selection script and the new default folder list were not committed yet (they are in the commit that adds these results). The 500 images above were read from the saved logits and did not change. In %, 95% Wilson interval in brackets:

| Model | Called fake at `t_95`: COCO (random) | COCO object-centred | ImageNet (control) | ChatGPT caught at 5% FPR vs COCO | vs COCO object-centred | Gemini caught at 5% FPR vs COCO | vs COCO object-centred |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 8 (5-13) | 6 (4-11) | 6 (3-10) | 64 (50-76) | 62 (48-74) | 62 (48-74) | 54 (40-67) |
| B | 11 (7-16) | 5 (3-9) | 8 (5-12) | 98 (90-100) | 100 (93-100) | 86 (74-93) | 98 (90-100) |
| C | 12 (8-17) | 8 (5-12) | 3 (1-6) | 94 (84-98) | 98 (90-100) | 96 (87-99) | 100 (93-100) |
| D v1 | 11 (7-16) | 6 (3-10) | 8 (5-13) | 98 (90-100) | 100 (93-100) | 78 (65-87) | 96 (87-99) |
| D v2 | 14 (10-19) | 7 (4-11) | 7 (4-11) | 96 (87-99) | 96 (87-99) | 78 (65-87) | 90 (79-96) |
| D v2 + aug | 14 (9-19) | 4 (2-8) | 8 (5-13) | 96 (87-99) | 98 (90-100) | 92 (81-97) | 96 (87-99) |
| B + aug | 12 (8-17) | 5 (3-9) | 10 (6-14) | 96 (87-99) | 100 (93-100) | 94 (84-98) | 100 (93-100) |

- **False alarms at `t_95` on the object-centred photos: 4.5% (D v2 + aug) to 7.5% (C).** Every model's 95% interval includes 5%. On the random COCO photos it was 8% to 14%, with six of seven intervals above 5%. The drop is 1.5 points for Model A, 4 for C and 5.5 to 9 for the five frozen-feature models. The two COCO sets have the same source and the same size (median 640 x 480), so the difference comes from what the photos show: scenes against one large subject. At 0.5 the object-centred photos give 0% (C) to 3% (A, D v1); at `t_99` 0% to 3%.
- **Fakes caught at 5% FPR** against the object-centred photos: the CLIP models catch 96% to 100% of the ChatGPT images and 90% to 100% of the Gemini images, as many as or more than against the random COCO photos; the gain is largest on Gemini (D v1 78 → 96, B 86 → 98, D v2 78 → 90). Model A catches fewer: 62% and 54% (against COCO 64% and 62%).
- **AP against the object-centred photos** (random: 20), ChatGPT / Gemini: A 84.3 / 79.3, B 97.9 / 94.6, C 97.2 / 98.0, D v1 98.4 / 92.8, D v2 96.4 / 93.7, D v2 + aug 97.7 / 96.1, B + aug 97.7 / 96.8. Higher than against the random COCO photos for all 14 pairs.
- **Model C's median logit:** object-centred COCO −8.80, random COCO −8.70, ImageNet −8.97 (`t_95` = −7.59).
- **Experiment 2a:** Model C makes 15 false alarms on the object-centred photos (random COCO: 23), Model A 13, Model B 10; none is shared by all three. They are spread over 11 categories (at most 3 in one: bench), so no single subject explains them.

**Hypotheses, checked.**
- O1, `t_95` fails on the object-centred photos (at least 5 of 7 intervals above 5%): **wrong.** No interval lies above 5%; the rates are 4.5% to 7.5%.
- O2, content explains little (every model within 5 points of random COCO): **wrong** for 5 of 7 models (B −6.0, D v1 −5.5, D v2 −7.0, D v2 + aug −9.0, B + aug −7.0); holds for A (−1.5) and C (−4.0).
- O3, Model C at least 8%: **wrong, just:** 7.5% (4.6-12.0). Its interval overlaps with the ImageNet control (3.0%, 1.4-6.4) and with random COCO (11.5%, 7.8-16.7).
- O4, TPR at 5% FPR within 10 points of random COCO, A lowest: **wrong as written** for 3 of 14 pairs, all upward on Gemini (D v1 +18, B +12, D v2 +12); Model A stays the lowest: **holds**.
- O5, fewer than a third of C's false alarms shared by A and B: **holds** (0 of 15).
- Control, false alarms on ImageNet photos near T5: **holds** (C 3%, A 6%, frozen-feature models 7% to 10%; T5: 3.8% to 5.1%, 3.4% to 5.4%, 5.5% to 8.8%). B + aug at 10% is a little above its T5 range.
- Control, fewer fakes caught against ImageNet than against COCO: **wrong.** Against the ImageNet photos the fakes are caught as often or more often, for all 14 pairs. So the separation from COCO does not come from COCO's scene content.
- 2026-12-11, false alarms on phone photos: not tested; the phone photos were replaced by object-centred COCO photos (O1 to O5). On random COCO the 5% rate does not hold (next point); on object-centred COCO it is not rejected.
- 2026-12-20, false alarms on COCO at `t_95`: **wrong.** They are 8% (A), 12% (C) and 11% to 14% (the five frozen-feature models), not 4% to 6% and 6% to 9%; two models are above the 3% to 12% band. For six of the seven models the whole Wilson interval is above 5% (lowest bound 7%); only Model A's interval (5-13) reaches 5%. At `t_99` the rates are 1% to 5% against a target of 1%; for Model C the interval (3-9) is above 1%.
- 2026-12-11, newer tools caught less often than the SD-like generators: **not supported for the CLIP models.** At 5% false alarms on COCO they catch 78% to 98% of the fakes, near their rates on SD v1.4, SD v1.5 and Wukong (Model C 100%, 100%, 100% at 5% FPR, F11), and far above their rates on ADM, VQDM and BigGAN. For Model A it holds (62% to 64% at 5% FPR, against 99.8% on SD v1.4). For comparison, Model B at 5% FPR on the GenImage test sets: SD v1.4 98.9%, SD v1.5 98.8%, Wukong 86.7%, ADM 24.7%, VQDM 18.7%, BigGAN 21.9% (T5).
- 2026-12-20, no model above 80% at `t_95`: **wrong**; six models catch 92% to 100% of both tools. Model A catches the fewest: **holds** (76% to 78%); its interval overlaps only with D v2's on Gemini (on ChatGPT the two touch at 87).
- 2026-12-20, Model C above Model B at `t_95`: **not shown.** Both catch 100% of the ChatGPT images; on Gemini 100% against 96%, with overlapping intervals. Also at 5% FPR on COCO the intervals overlap (Gemini 96 against 86).
- 2026-12-20, size-matched control changes the share caught by less than 10 points: **holds at `t_95` and `t_99`**, **not at 0.5** for Model C on Gemini (+14 points, 7 images).
- 2026-12-11, sample size: **holds**; the intervals of the fakes caught are 7 points wide near 100% and up to 27 points near 50%.

## 7. What it means

- **The real-only threshold carries over to object-centred COCO photos, not to COCO scenes.** `t_95` was meant to call 5% of real photos fake.
  - On random COCO photos, mostly everyday scenes, it calls 8% to 14% fake, about twice the rate on the ImageNet test photos.
  - On object-centred COCO photos of the subjects of our fakes it calls 4.5% to 7.5% fake, and every interval includes 5%.
  - The two COCO sets share source, camera mix, compression history and size, so what moves the false-alarm rate is the content. Photos like the holdout photos (one large subject) stay near 5%; cluttered scenes do not.
  - So the main limit of F11 and K7 (point 3) becomes more specific: the threshold holds for real photos of the kind it was set on, from another web source, but not for photos of another kind of content.
  - With 200 photos, "every interval includes 5%" means only that a rate up to about 8% to 12% cannot be ruled out; it does not show that the rate is exactly 5%. Phone photos were not tested.
- **Model C repeats its pattern from F11 on the new tools.** At 0.5 it catches only 18% and 20% of the fakes; at `t_95` it catches all 100. The same threshold calls 12% of the random COCO photos fake (7.5% of the object-centred ones), so part of that gain is paid for in false alarms. At exactly 5% false alarms on COCO it still catches 94% and 96%.
- **The CLIP models separate these fakes from COCO photos well, the ResNet-50 does not.** At 5% false alarms on COCO, the CLIP-based models catch 78% to 98%, Model A 62% to 64%; AP 86 to 96 against 75 to 82. This matches the main result (F3: frozen CLIP features carry over better than the CNN).
- **Scene content does not explain the separation, but we still cannot say that the models detect ChatGPT and Gemini images in general.** The fakes show one centred subject, the COCO photos cluttered scenes. The content control replaces the scenes by object-centred ImageNet photos, and the fakes are caught as often or more often (all 14 model-and-tool pairs). So the separation does not depend on the COCO scenes. Two things remain open. First, the ImageNet photos come from the same source as the real holdout images the models learned "real" from, so they are the easiest real photos for the models (Model C's median logit -8.97, the lowest of all sets); the control cannot fully separate content from source. Second, style is not controlled: many ChatGPT images look like studio shots, and neither COCO nor ImageNet photos do. The object-centred COCO set now covers the first point: it is not from the holdout's source and shows the same kinds of subjects, and the CLIP models separate the fakes from it as well as or better than from the other two sets (TPR at 5% FPR 90% to 100%, AP 92.8 to 98.4). Style is still not controlled, and only 32 of the 50 subjects have a COCO category. The honest statement is: "the models separate our 100 ChatGPT and Gemini images from 200 random COCO photos, 200 object-centred COCO photos of the same kinds of subjects, and 200 ImageNet photos".
- **The size-matched control rules out the image size only partly.** Reducing the large fakes to 1024 px changed almost nothing at `t_95`. But the COCO photos (shorter side 428 px) are still smaller than every fake after this step, and a control that reduces the fakes to the size of the COCO photos was not run.
- **What the papers say.**
  - Keita et al. (DeeCLIP), p. 8, Table 2: models trained on ProGAN are tested on 3,000 MS COCO and 3,000 Flickr real photos and 10 newer generators. Accuracy on the MS COCO photos is 97.83% for DeeCLIP, 99.80% for RINE and 99.67% for C2P-CLIP, so 0.2% to 2.2% of the COCO photos are called fake; on DALL·E 3 images DeeCLIP reaches 69.33%. Their threshold rule is not stated in the passages we read. Our models at 0.5 are in the same range on COCO (Model A 1%, Model C 0%), but at our real-only threshold `t_95` they are at 8% to 14%. The numbers cannot be compared directly (other training data, other threshold, accuracy instead of our rates); the direction they show is that COCO photos are easy to call real at a strict threshold.
  - Kuturin et al. 2026, p. 2 to 3: each of their synthetic images is generated from a real reference photo and "inherits the product group of its reference", and they split by product group, so real and fake images show the same kind of content. That is the control our COCO comparison lacks. Their Table A6 (p. 17) holds out the Gemini image family ("nano_banana") and reports PR-AUC 0.850 and recall 0.598 at 95% precision for the run with a CLIP-L backbone (their backbones are frozen, p. 3), trained on other current generators (not on SD v1.4) and tested against marketplace product photos. Not comparable with our numbers; we note it only as the closest test of Gemini images in the papers we read.
  - A test of the threshold transfer to other real photos: not found in the papers we read.

## 8. Limits

- **Style confound:** the object-centred COCO photos control content and source, but not the studio style of many fakes; see section 7. The biggest limit of this result.
- **Object-centred COCO is not the phone-photo test:** it replaces the phone photos (no time to collect them) and keeps the web source, so it says nothing about phone cameras, phone processing or messenger compression. COCO's annotations decide what counts as "the subject": the largest object may share the frame with others (a cat on a car), and 3 of the 28 categories (backpack, bottle, mouse) and 18 of our 50 subjects are not represented. The draw is uneven across categories (1 to 14 photos).
- **The control is a comparison only:** its false-alarm rate says nothing about whether `t_95` carries over (same source as the holdout), and the ImageNet photos are part of the GenImage test sets of T5.
- **Size confound:** COCO photos have a shorter side of 428 px (median), the fakes 1024 px (ChatGPT) and 1752 px (Gemini). Every model shrinks the image to 224 px, so the fakes are shrunk far more. The size-matched control (1024 px) does not close this gap.
- **Compression history:** COCO photos were JPEG-compressed by Flickr at unknown quality, the ChatGPT images are PNG and the Gemini images JPEG. The `jpeg` protocol re-encodes all of them at quality 95, but earlier compression leaves traces.
- **Small samples:** 50 images per tool, 200 COCO photos; one random draw of COCO photos. A false-alarm rate of 1% at `t_99` rests on 2 photos.
- **How the fakes were made:** the prompts do not all follow the guide's list, and we cannot check that only the first image was kept. Same 50 subjects for both tools, so the two tools are not independent samples of content.
- **No phone photos:** the planned test of the threshold on phone photos was dropped (section 1).
- One run of each model, one seed; checkpoints of the main table.

## 9. Surprises

- `t_95` calls twice as many COCO photos fake as ImageNet test photos, although both are web photos. For Model C the shift is small but it matters: the median logit of the COCO photos is -8.70, against about -9.0 for the real ImageNet holdout and test photos (F11), and `t_95` = -7.59 sits at the upper edge of that band, so a small upward shift moves many photos across it. The object-centred COCO set points to the cause: with the same source and size but one large subject, the rate falls to 4.5% to 7.5%. So the scenes (many objects, people, indoor rooms), not the COCO source, raise the false alarms.
- We expected the object-centred COCO photos to give about as many false alarms as random COCO (O1, O2). They gave about half as many for the frozen-feature models. Content mattered more than source.
- The CLIP models catch these images about as well as the SD-like generators, far better than ADM, VQDM and BigGAN. We expected the opposite for tools that are far from SD v1.4. The style of the fakes may explain part of it; the scene content of COCO does not (content control).
- The content control went the other way from what we expected: against object-centred ImageNet photos the fakes are caught as often or more often than against COCO scenes, not less often.
- Reducing the Gemini images to 1024 px raises Model C's catch rate at 0.5 from 20% to 34% but changes nothing at `t_95`. Model C's logits for these fakes lie mostly between -7 and 0 (median -4.4 for ChatGPT, -3.3 for Gemini; 75% of the Gemini images below -0.76), so a fair number sit close below 0 (the 0.5 threshold), where a small change moves them across. `t_95` (-7.59) is below almost all of them, so nothing crosses it.
