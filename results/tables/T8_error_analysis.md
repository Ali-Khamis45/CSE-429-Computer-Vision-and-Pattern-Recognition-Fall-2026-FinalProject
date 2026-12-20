**Table T8.** Error analysis. Part a: Model C on the extra test at its holdout threshold t_95 (false alarm = real photo called fake, miss = fake called real), with the decisions of Models A and B at their own t_95. Part b: the GenImage test images that all three of Models A, B and C get wrong at their own t_95, per generator (1,000 real + 1,000 fake each). Lists of every error, the tag sheets and the contact sheets are in `results/error_analysis/`; pictures that show real photos of the extra test are kept out of git (`extra_test/Real_private/`). Tags are given by hand; the error rate per tag is the share of the tagged images with that tag that are errors (part b: the tag sheet is a random sample of 20 errors and 20 other images per generator and class, re-weighted to the group sizes).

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
