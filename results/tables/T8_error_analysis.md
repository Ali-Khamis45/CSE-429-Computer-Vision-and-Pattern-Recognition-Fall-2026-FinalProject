**Table T8.** Error analysis. Part a: Model C on the extra test at its holdout threshold t_95 (false alarm = real photo called fake, miss = fake called real), with the decisions of Models A and B at their own t_95. Part b: the GenImage test images that all three of Models A, B and C get wrong at their own t_95, per generator (1,000 real + 1,000 fake each). Lists of every error, the tag sheets and the contact sheets are in `results/error_analysis/`; pictures that show real photos of the extra test are kept out of git (`extra_test/Real_private/`). Parts c and d: error rate per tag on the 60-row tagging samples (`tags_sample.csv`). The tags were proposed by a vision-language model in a separate session that saw only the images and their row numbers, blind to the group (error or comparison); 10 rows per sample were checked by eye and none was corrected. Error rate = weighted share of the tagged images that are errors, re-weighted to the full sets (part c: Model C's false alarms among the 200 random COCO photos; part d: images wrong for all three models among the 8,000 real or 8,000 fake GenImage test images); in brackets a 95% Wilson interval on the effective sample size of the weighted rows. (all reviewed) = every tagged row of that class, (no tag) = rows with none of the tags. The samples are small: read only large differences.

Part a, extra test: errors at t_95 (Model C; and how many of the same images A and B get wrong at their own t_95):

| Set | Class | Images | Errors of C | Errors of C (%) | Errors of A | Errors of B | Wrong for A, B and C |
|---|---|---:|---:|---:|---:|---:|---:|
| RealCOCO | real | 200 | 23 | 11.5 | 16 | 22 | 3 |
| RealCOCO_object | real | 200 | 15 | 7.5 | 13 | 10 | 0 |
| chatgpt | fake | 50 | 0 | 0.0 | 11 | 0 | 0 |
| gemini | fake | 50 | 0 | 0.0 | 12 | 2 | 0 |

Part b, GenImage test: images wrong at t_95, out of 1,000 fakes and 1,000 reals per generator (A+B+C = wrong for all three):

| Generator | fakes: wrong A | fakes: wrong B | fakes: wrong C | fakes: wrong A+B+C | reals: wrong A | reals: wrong B | reals: wrong C | reals: wrong A+B+C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| midjourney | 437 | 189 | 87 | 39 | 44 | 67 | 38 | 3 |
| sdv14 | 2 | 8 | 0 | 0 | 36 | 62 | 43 | 1 |
| sdv15 | 2 | 7 | 0 | 0 | 47 | 66 | 42 | 4 |
| adm | 979 | 687 | 866 | 631 | 47 | 70 | 50 | 10 |
| glide | 926 | 252 | 322 | 137 | 50 | 76 | 44 | 3 |
| wukong | 12 | 82 | 0 | 0 | 54 | 75 | 51 | 0 |
| vqdm | 983 | 739 | 703 | 581 | 40 | 65 | 49 | 3 |
| biggan | 995 | 744 | 334 | 301 | 34 | 61 | 47 | 3 |

Part c, extra test: Model C's false-alarm rate at t_95 per tag (random COCO photos):

| Class | Tag | Tagged rows | Errors among them | Error rate (%), 95% CI |
|---|---|---:|---:|---:|
| real | (all reviewed) | 60 | 23 | 11.5 (5.1-23.8) |
| real | black_and_white | 5 | 5 | 100.0 (56.5-100.0) |
| real | filter_or_edit | 12 | 11 | 69.7 (35.2-90.7) |
| real | close_up_or_pattern | 4 | 1 | 6.5 (0.34-58.9) |
| real | night_or_low_light | 3 | 2 | 29.5 (3.4-83.3) |
| real | text_or_document | 7 | 4 | 21.8 (4.0-65.2) |
| real | (no tag) | 36 | 7 | 4.8 (1.1-18.3) |

Part d, GenImage test: rate of images wrong for all three models at t_95 per tag:

| Class | Tag | Tagged rows | Errors among them | Error rate (%), 95% CI |
|---|---|---:|---:|---:|
| real | (all reviewed) | 30 | 15 | 0.34 (0.0-20.8) |
| real | black_and_white | 4 | 3 | 1.0 (0.0-79.4) |
| real | filter_or_edit | 9 | 7 | 1.2 (0.01-66.0) |
| real | studio_or_product | 3 | 2 | 0.68 (0.0-79.4) |
| real | close_up_or_pattern | 11 | 7 | 0.59 (0.0-49.3) |
| real | night_or_low_light | 2 | 0 | 0.0 (0.0-65.8) |
| real | text_or_document | 1 | 0 | 0.0 (0.0-79.3) |
| real | other | 1 | 0 | 0.0 (0.0-79.3) |
| real | (no tag) | 7 | 1 | 0.06 (0.0-39.1) |
| fake | (all reviewed) | 30 | 15 | 22.0 (9.3-43.7) |
| fake | smooth_or_low_detail | 15 | 9 | 28.9 (10.0-59.8) |
| fake | visible_artifacts | 9 | 4 | 22.1 (5.3-59.2) |
| fake | faces | 2 | 0 | 0.0 (0.0-65.8) |
| fake | text_in_image | 6 | 2 | 16.7 (2.8-58.5) |
| fake | (no tag) | 5 | 3 | 45.1 (12.4-82.7) |
