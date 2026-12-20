**Table T7.** Extra test on images from outside GenImage. Fake: ChatGPT and Gemini images made by us (the collection guide `results/EXTRA_TEST_GUIDE.md` asks for "a photo of a <ImageNet class>" and the first image; the file names show that not every image follows its prompt list). All 100 show one centred animal or object, the same 50 subjects for both tools; most ChatGPT images look like studio shots on a plain background, the Gemini images like casual photos. Real: RealCOCO = 200 photos drawn at random (seed 42) from COCO val2017, mostly everyday scenes with several objects, so content and style differ from the fakes; RealCOCO_object = 200 object-centred COCO val2017 photos of the subjects of our fakes (scripts/sample_coco_object.py: the largest annotated object is of one of the 28 COCO categories our subjects map to and covers at least 25% of the photo; equal quota per category, seed 42; no overlap with RealCOCO). 32 of each tool's 50 images show a subject with a COCO category (results/extra_test/coco_subject_mapping.csv). RealCOCO_object replaces the phone photos of the plan, which there was no time to collect. Both COCO sets have the same source and the same size (median 640 x 480), so they differ mainly in content. Images read: chatgpt 50, gemini 50, RealCOCO 200, RealCOCO_object 200, RealImageNet 200. Every image is turned upright first (EXIF orientation, `PIL.ImageOps.exif_transpose`; real photos with a rotation note: RealCOCO 0, RealCOCO_object 0, RealImageNet 0), then re-encoded to JPEG quality 95 (the `jpeg` protocol) and given to the seven main-table models (saved checkpoints, no training). Thresholds: 0.5 (logit 0), t_95 and t_99, all set on the 2,000 real ImageNet holdout images before this test; nothing is chosen on these images. Rates in %, with the 95% Wilson interval in brackets. COCO photos are web photos, like the ImageNet photos the thresholds were set on, so they are a milder test of the false-alarm rate than phone photos would have been.

False-alarm rate: share of real photos called fake (targets: 5% at t_95, 1% at t_99):

| Model | RealCOCO at 0.5 | RealCOCO at t_95 | RealCOCO at t_99 | RealCOCO_object at 0.5 | RealCOCO_object at t_95 | RealCOCO_object at t_99 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 (0-4) | 8 (5-13) | 1 (0-4) | 3 (1-6) | 6 (4-11) | 2 (1-4) |
| B | 8 (5-13) | 11 (7-16) | 4 (2-7) | 2 (1-6) | 5 (3-9) | 1 (0-4) |
| C | 0 (0-3) | 12 (8-17) | 5 (3-9) | 0 (0-2) | 8 (5-12) | 3 (1-6) |
| D v1 | 8 (5-12) | 11 (7-16) | 3 (1-6) | 3 (1-6) | 6 (3-10) | 2 (1-4) |
| D v2 | 8 (5-12) | 14 (10-19) | 3 (1-6) | 2 (1-6) | 7 (4-11) | 0 (0-3) |
| D v2 + aug | 4 (2-7) | 14 (9-19) | 2 (1-6) | 2 (1-4) | 4 (2-8) | 0 (0-3) |
| B + aug | 6 (3-10) | 12 (8-17) | 2 (1-4) | 2 (1-5) | 5 (3-9) | 1 (0-4) |

Share of fakes caught, per tool:

| Model | chatgpt at 0.5 | chatgpt at t_95 | chatgpt at t_99 | gemini at 0.5 | gemini at t_95 | gemini at t_99 |
|---|---:|---:|---:|---:|---:|---:|
| A | 52 (39-65) | 78 (65-87) | 46 (33-60) | 46 (33-60) | 76 (63-86) | 38 (26-52) |
| B | 98 (90-100) | 100 (93-100) | 92 (81-97) | 92 (81-97) | 96 (87-99) | 76 (63-86) |
| C | 18 (10-31) | 100 (93-100) | 94 (84-98) | 20 (11-33) | 100 (93-100) | 94 (84-98) |
| D v1 | 100 (93-100) | 100 (93-100) | 96 (87-99) | 88 (76-94) | 96 (87-99) | 72 (58-83) |
| D v2 | 96 (87-99) | 96 (87-99) | 90 (79-96) | 86 (74-93) | 92 (81-97) | 72 (58-83) |
| D v2 + aug | 94 (84-98) | 98 (90-100) | 90 (79-96) | 90 (79-96) | 96 (87-99) | 80 (67-89) |
| B + aug | 96 (87-99) | 100 (93-100) | 94 (84-98) | 98 (90-100) | 100 (93-100) | 84 (71-92) |

AP of each tool's fakes against each set of real photos (no threshold; a random ranking gives the share of fakes, 20 for 50 fakes against 200 real photos):

| Model | chatgpt vs RealCOCO | chatgpt vs RealCOCO_object | gemini vs RealCOCO | gemini vs RealCOCO_object |
|---|---:|---:|---:|---:|
| A | 81.6 | 84.3 | 74.9 | 79.3 |
| B | 96.1 | 97.9 | 90.0 | 94.6 |
| C | 91.2 | 97.2 | 92.2 | 98.0 |
| D v1 | 95.7 | 98.4 | 85.9 | 92.8 |
| D v2 | 93.5 | 96.4 | 88.4 | 93.7 |
| D v2 + aug | 96.0 | 97.7 | 92.5 | 96.1 |
| B + aug | 96.3 | 97.7 | 94.0 | 96.8 |

Comparison only: share of fakes caught at 5% false alarms on each real set (threshold set on that real set itself, so every model has the same false-alarm rate; uses the real extra-test photos, so it is not a result of our rule and chooses nothing):

| Model | chatgpt vs RealCOCO | gemini vs RealCOCO | chatgpt vs RealCOCO_object | gemini vs RealCOCO_object |
|---|---:|---:|---:|---:|
| A | 64 (50-76) | 62 (48-74) | 62 (48-74) | 54 (40-67) |
| B | 98 (90-100) | 86 (74-93) | 100 (93-100) | 98 (90-100) |
| C | 94 (84-98) | 96 (87-99) | 98 (90-100) | 100 (93-100) |
| D v1 | 98 (90-100) | 78 (65-87) | 100 (93-100) | 96 (87-99) |
| D v2 | 96 (87-99) | 78 (65-87) | 96 (87-99) | 90 (79-96) |
| D v2 + aug | 96 (87-99) | 92 (81-97) | 98 (90-100) | 96 (87-99) |
| B + aug | 96 (87-99) | 94 (84-98) | 100 (93-100) | 100 (93-100) |

Control, size-matched pass (shorter side reduced to 1024 px first): false-alarm rate at t_95:

| Model | RealCOCO at t_95 | RealCOCO_object at t_95 |
|---|---:|---:|
| A | 8 (5-13) | 6 (4-11) |
| B | 11 (7-16) | 5 (3-9) |
| C | 12 (8-17) | 8 (5-12) |
| D v1 | 11 (7-16) | 6 (3-10) |
| D v2 | 14 (10-19) | 7 (4-11) |
| D v2 + aug | 14 (9-19) | 4 (2-8) |
| B + aug | 12 (8-17) | 5 (3-9) |

Control, size-matched pass: share of fakes caught at t_95:

| Model | chatgpt at t_95 | gemini at t_95 |
|---|---:|---:|
| A | 78 (65-87) | 74 (60-84) |
| B | 100 (93-100) | 96 (87-99) |
| C | 100 (93-100) | 100 (93-100) |
| D v1 | 100 (93-100) | 96 (87-99) |
| D v2 | 96 (87-99) | 92 (81-97) |
| D v2 + aug | 98 (90-100) | 96 (87-99) |
| B + aug | 100 (93-100) | 100 (93-100) |

Content control (comparison only): 200 real ImageNet photos, 25 from each of the 8 GenImage test folders (seed 42). They are centred on one object, like the fakes, so content differs less than with COCO. They come from the same source as the holdout photos that set t_95, so their false-alarm rate is expected near 5% and is no test of the threshold; TPR at 5% FPR uses a threshold set on each real set itself:

| Model | Real photos called fake at t_95: RealCOCO | Real photos called fake at t_95: RealCOCO_object | Real photos called fake at t_95: RealImageNet (control) | chatgpt caught at 5% FPR vs RealCOCO | chatgpt caught at 5% FPR vs RealCOCO_object | chatgpt caught at 5% FPR vs RealImageNet (control) | gemini caught at 5% FPR vs RealCOCO | gemini caught at 5% FPR vs RealCOCO_object | gemini caught at 5% FPR vs RealImageNet (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 8 (5-13) | 6 (4-11) | 6 (3-10) | 64 (50-76) | 62 (48-74) | 74 (60-84) | 62 (48-74) | 54 (40-67) | 70 (56-81) |
| B | 11 (7-16) | 5 (3-9) | 8 (5-12) | 98 (90-100) | 100 (93-100) | 98 (90-100) | 86 (74-93) | 98 (90-100) | 90 (79-96) |
| C | 12 (8-17) | 8 (5-12) | 3 (1-6) | 94 (84-98) | 98 (90-100) | 100 (93-100) | 96 (87-99) | 100 (93-100) | 100 (93-100) |
| D v1 | 11 (7-16) | 6 (3-10) | 8 (5-13) | 98 (90-100) | 100 (93-100) | 100 (93-100) | 78 (65-87) | 96 (87-99) | 90 (79-96) |
| D v2 | 14 (10-19) | 7 (4-11) | 7 (4-11) | 96 (87-99) | 96 (87-99) | 96 (87-99) | 78 (65-87) | 90 (79-96) | 90 (79-96) |
| D v2 + aug | 14 (9-19) | 4 (2-8) | 8 (5-13) | 96 (87-99) | 98 (90-100) | 96 (87-99) | 92 (81-97) | 96 (87-99) | 92 (81-97) |
| B + aug | 12 (8-17) | 5 (3-9) | 10 (6-14) | 96 (87-99) | 100 (93-100) | 96 (87-99) | 94 (84-98) | 100 (93-100) | 96 (87-99) |
