**Table T9.** Robustness to everyday image changes. Models A, B and C on the GenImage test images of all 8 generators (1,000 real + 1,000 fake each). The change is made to the original file, then the normal `jpeg` protocol (JPEG quality 95) and the model's own preprocess follow. clean = no change; jpeg90/75/50 = JPEG quality 90, 75, 50; down50 = width and height halved (bicubic); blur1/blur2 = Gaussian blur with sigma 1 and 2 pixels; whatsapp = longest side reduced to 1600 px if longer, then JPEG quality 75. t_95 is set once from the clean real holdout images and kept for every condition. TPR at 5% FPR is for comparison only (threshold set on each generator's own real test images under the same change). 7 unseen = mean over the 7 generators that are not SD v1.4. All numbers in %. Size test (runs/E3_robustness/size_test/, Models B and C): arm R = the 1,000 real test photos of each generator resized (bicubic, shape kept) so that their shorter side equals the median shorter side of that generator's fakes (sizes in px in the column headers), scored against the fakes at their own size; arm F = the 1,000 fakes of each generator resized to a shorter side of 375 px (median of the real photos), scored against the real photos at their own size. Order: resize, then the condition (clean or jpeg50), then the `jpeg` protocol and the model's preprocess. Cells: own size -> resized; the own-size numbers are those of the robustness run on the same images. Same t_95 as above.

Accuracy at t_95, mean over the 7 unseen generators:

| Model | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 66.8 | 66.2 | 66.3 | 65.5 | 66.7 | 63.9 | 63.7 | 66.3 |
| B | 77.3 | 75.1 | 76.3 | 69.5 | 73.5 | 65.4 | 62.6 | 76.3 |
| C | 81.2 | 82.8 | 85.9 | 91.9 | 83.8 | 85.6 | 82.7 | 85.9 |

Accuracy at 0.5, mean over the 7 unseen generators:

| Model | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 65.8 | 65.8 | 65.1 | 63.3 | 64.8 | 65.1 | 63.9 | 65.1 |
| B | 75.1 | 73.0 | 73.9 | 67.4 | 70.6 | 66.4 | 63.7 | 73.9 |
| C | 66.6 | 68.1 | 64.9 | 60.1 | 58.0 | 67.3 | 68.1 | 64.9 |

TPR at 5% FPR (comparison only), mean over the 7 unseen generators:

| Model | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 38.4 | 37.4 | 37.1 | 36.6 | 38.7 | 35.1 | 33.5 | 37.1 |
| B | 55.9 | 56.6 | 59.9 | 55.9 | 50.9 | 36.9 | 34.1 | 59.8 |
| C | 68.2 | 76.1 | 76.2 | 87.7 | 71.2 | 53.5 | 49.7 | 76.8 |

AP, mean over the 7 unseen generators:

| Model | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 69.7 | 66.9 | 66.7 | 66.9 | 70.7 | 66.1 | 66.0 | 66.7 |
| B | 86.8 | 86.4 | 89.3 | 87.1 | 86.0 | 72.1 | 68.6 | 89.3 |
| C | 90.9 | 94.2 | 94.5 | 97.1 | 93.8 | 88.1 | 86.8 | 94.6 |

FPR that t_95 gives on the real test images, mean over the 7 unseen generators (5 on the clean holdout):

| Model | clean | jpeg90 | jpeg75 | jpeg50 | down50 | blur1 | blur2 | whatsapp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4.5 | 4.7 | 2.8 | 1.5 | 3.9 | 13.2 | 11.3 | 2.8 |
| B | 6.9 | 4.4 | 4.1 | 1.4 | 5.2 | 34.0 | 35.0 | 4.2 |
| C | 4.6 | 2.9 | 5.0 | 5.2 | 5.4 | 16.4 | 32.5 | 4.8 |

Model A: accuracy at t_95 per generator:

| Condition | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 75.9 | 98.1 | 97.5 | 48.7 | 51.2 | 96.7 | 48.9 | 48.5 | 66.8 |
| jpeg90 | 75.3 | 98.0 | 97.2 | 47.9 | 49.3 | 96.1 | 48.8 | 48.5 | 66.2 |
| jpeg75 | 73.2 | 98.3 | 98.2 | 48.7 | 49.1 | 96.8 | 49.2 | 48.9 | 66.3 |
| jpeg50 | 68.1 | 96.9 | 97.0 | 49.1 | 49.8 | 95.3 | 49.9 | 49.6 | 65.5 |
| down50 | 75.2 | 97.6 | 97.6 | 48.2 | 50.9 | 95.8 | 49.0 | 50.0 | 66.7 |
| blur1 | 74.0 | 94.2 | 91.8 | 44.6 | 48.4 | 92.7 | 46.9 | 48.9 | 63.9 |
| blur2 | 72.0 | 93.8 | 93.2 | 47.5 | 48.1 | 91.6 | 47.2 | 46.2 | 63.7 |
| whatsapp | 73.2 | 98.3 | 98.2 | 48.8 | 49.1 | 96.9 | 49.2 | 48.9 | 66.3 |

Model B: accuracy at t_95 per generator:

| Condition | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 87.2 | 96.5 | 96.4 | 62.2 | 83.6 | 92.2 | 59.8 | 59.8 | 77.3 |
| jpeg90 | 88.9 | 97.5 | 97.0 | 56.8 | 75.8 | 92.7 | 57.1 | 57.2 | 75.1 |
| jpeg75 | 89.5 | 97.0 | 96.9 | 57.0 | 75.1 | 91.8 | 62.4 | 61.5 | 76.3 |
| jpeg50 | 90.5 | 94.5 | 93.1 | 51.6 | 60.5 | 85.9 | 54.1 | 50.6 | 69.5 |
| down50 | 88.4 | 92.2 | 91.8 | 59.1 | 77.1 | 81.7 | 62.0 | 54.6 | 73.5 |
| blur1 | 76.8 | 83.5 | 83.4 | 51.9 | 63.8 | 81.5 | 57.2 | 43.4 | 65.4 |
| blur2 | 78.3 | 81.9 | 83.2 | 42.4 | 55.6 | 80.5 | 52.0 | 46.5 | 62.6 |
| whatsapp | 89.4 | 97.0 | 96.9 | 57.0 | 75.1 | 91.7 | 62.4 | 61.5 | 76.3 |

Model C: accuracy at t_95 per generator:

| Condition | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 93.8 | 97.9 | 97.9 | 54.2 | 81.7 | 97.5 | 62.4 | 81.0 | 81.2 |
| jpeg90 | 97.7 | 98.6 | 98.8 | 57.1 | 83.4 | 98.5 | 63.9 | 80.0 | 82.8 |
| jpeg75 | 97.8 | 97.4 | 97.6 | 61.8 | 81.8 | 97.5 | 77.2 | 87.2 | 85.8 |
| jpeg50 | 97.2 | 97.5 | 97.2 | 75.5 | 94.6 | 96.9 | 93.0 | 88.5 | 91.9 |
| down50 | 97.1 | 95.5 | 95.4 | 64.8 | 86.4 | 91.8 | 77.3 | 74.1 | 83.8 |
| blur1 | 90.2 | 91.1 | 91.5 | 74.0 | 86.8 | 91.5 | 79.1 | 86.4 | 85.6 |
| blur2 | 83.5 | 83.2 | 83.7 | 79.8 | 82.5 | 84.4 | 80.7 | 83.9 | 82.7 |
| whatsapp | 97.8 | 97.5 | 97.6 | 61.9 | 82.0 | 97.5 | 77.3 | 87.3 | 85.9 |

Size test, arm R (real photos resized to the fake size): FPR at t_95 on the real photos, own size -> resized:

| Model | Condition | midjourney (to 1024) | sdv14 (to 512) | sdv15 (to 512) | adm (to 256) | glide (to 256) | wukong (to 512) | vqdm (to 256) | biggan (to 128) | mean unseen (7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | clean | 6.7 -> 15.5 | 6.2 -> 19.6 | 6.6 -> 19.1 | 7.0 -> 6.1 | 7.6 -> 7.0 | 7.5 -> 20.2 | 6.5 -> 6.0 | 6.1 -> 10.0 | 6.9 -> 12.0 |
| B | jpeg50 | 1.3 -> 24.1 | 1.1 -> 8.1 | 1.5 -> 7.8 | 1.7 -> 0.1 | 1.4 -> 0.2 | 1.5 -> 8.7 | 1.5 -> 0.0 | 1.0 -> 0.5 | 1.4 -> 5.9 |
| C | clean | 3.8 -> 26.9 | 4.3 -> 44.2 | 4.2 -> 43.7 | 5.0 -> 11.8 | 4.4 -> 10.3 | 5.1 -> 44.4 | 4.9 -> 10.7 | 4.7 -> 20.8 | 4.6 -> 24.1 |
| C | jpeg50 | 4.7 -> 60.6 | 4.9 -> 35.2 | 5.2 -> 35.4 | 5.9 -> 24.3 | 5.0 -> 24.2 | 5.3 -> 35.1 | 4.3 -> 24.3 | 5.9 -> 47.7 | 5.2 -> 35.9 |

Size test, arm F (fakes resized to 375 px): TPR at t_95 on the fakes, own size -> resized:

| Model | Condition | midjourney (1024 to 375) | sdv14 (512 to 375) | sdv15 (512 to 375) | adm (256 to 375) | glide (256 to 375) | wukong (512 to 375) | vqdm (256 to 375) | biggan (128 to 375) | mean unseen (7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | clean | 81.1 -> 68.2 | 99.2 -> 94.7 | 99.3 -> 93.6 | 31.3 -> 47.5 | 74.8 -> 81.2 | 91.8 -> 79.5 | 26.1 -> 46.3 | 25.6 -> 67.6 | 61.4 -> 69.1 |
| B | jpeg50 | 82.2 -> 20.5 | 90.1 -> 42.8 | 87.7 -> 43.9 | 4.9 -> 5.4 | 22.4 -> 15.8 | 73.2 -> 27.1 | 9.7 -> 3.6 | 2.3 -> 1.0 | 40.3 -> 16.8 |
| C | clean | 91.3 -> 30.1 | 100.0 -> 56.6 | 100.0 -> 53.5 | 13.4 -> 8.2 | 67.8 -> 15.5 | 100.0 -> 40.8 | 29.7 -> 9.1 | 66.6 -> 62.5 | 67.0 -> 31.4 |
| C | jpeg50 | 99.1 -> 28.7 | 99.9 -> 45.3 | 99.7 -> 42.2 | 56.9 -> 2.9 | 94.2 -> 9.6 | 99.1 -> 32.5 | 90.4 -> 5.2 | 82.9 -> 13.6 | 88.9 -> 19.2 |

Size test, arm R (real photos resized to the fake size): accuracy at t_95, own size -> resized:

| Model | Condition | midjourney (to 1024) | sdv14 (to 512) | sdv15 (to 512) | adm (to 256) | glide (to 256) | wukong (to 512) | vqdm (to 256) | biggan (to 128) | mean unseen (7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | clean | 87.2 -> 82.8 | 96.5 -> 89.8 | 96.4 -> 90.1 | 62.2 -> 62.6 | 83.6 -> 83.9 | 92.2 -> 85.8 | 59.8 -> 60.1 | 59.8 -> 57.8 | 77.3 -> 74.7 |
| B | jpeg50 | 90.5 -> 79.0 | 94.5 -> 91.0 | 93.1 -> 90.0 | 51.6 -> 52.4 | 60.5 -> 61.1 | 85.9 -> 82.2 | 54.1 -> 54.9 | 50.6 -> 50.9 | 69.5 -> 67.2 |
| C | clean | 93.8 -> 82.2 | 97.9 -> 77.9 | 97.9 -> 78.1 | 54.2 -> 50.8 | 81.7 -> 78.8 | 97.5 -> 77.8 | 62.4 -> 59.5 | 81.0 -> 72.9 | 81.2 -> 71.4 |
| C | jpeg50 | 97.2 -> 69.2 | 97.5 -> 82.3 | 97.2 -> 82.2 | 75.5 -> 66.3 | 94.6 -> 85.0 | 96.9 -> 82.0 | 93.0 -> 83.0 | 88.5 -> 67.6 | 91.9 -> 76.5 |

Size test, arm F (fakes resized to 375 px): accuracy at t_95, own size -> resized:

| Model | Condition | midjourney (1024 to 375) | sdv14 (512 to 375) | sdv15 (512 to 375) | adm (256 to 375) | glide (256 to 375) | wukong (512 to 375) | vqdm (256 to 375) | biggan (128 to 375) | mean unseen (7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | clean | 87.2 -> 80.8 | 96.5 -> 94.2 | 96.4 -> 93.5 | 62.2 -> 70.2 | 83.6 -> 86.8 | 92.2 -> 86.0 | 59.8 -> 69.9 | 59.8 -> 80.8 | 77.3 -> 81.1 |
| B | jpeg50 | 90.5 -> 59.6 | 94.5 -> 70.9 | 93.1 -> 71.2 | 51.6 -> 51.8 | 60.5 -> 57.2 | 85.9 -> 62.8 | 54.1 -> 51.0 | 50.6 -> 50.0 | 69.5 -> 57.7 |
| C | clean | 93.8 -> 63.1 | 97.9 -> 76.1 | 97.9 -> 74.7 | 54.2 -> 51.6 | 81.7 -> 55.5 | 97.5 -> 67.8 | 62.4 -> 52.1 | 81.0 -> 78.9 | 81.2 -> 63.4 |
| C | jpeg50 | 97.2 -> 62.0 | 97.5 -> 70.2 | 97.2 -> 68.5 | 75.5 -> 48.5 | 94.6 -> 52.3 | 96.9 -> 63.6 | 93.0 -> 50.4 | 88.5 -> 53.8 | 91.9 -> 57.0 |
