**Table T6.** Deletion test of the heatmaps (after Kuturin et al. 2026): does a map find the parts of the image that the model uses? Images: a fixed random sample of 50 fake + 50 real test images per generator (800 images, seed 42, `results/heatmap_sample.csv`), the same for every model and every map. A map is a 16 x 16 grid of cells (one cell = 14 x 14 pixels of the 224 x 224 model input). The 10%, 20% and 30% of the cells that a map ranks highest are deleted and the drop of the fake logit is measured (positive = the image looks less fake to the model). Mean drop = mean of the three drops. Two controls never look at the model: a random map and a center map (highest in the middle). 'Over random' and 'over best control' = how much larger the mean drop of a map is than the mean drop of that control on the same image, averaged over the images, with a 95% bootstrap interval (2,000 resamples of the images). The best control is the control with the larger mean drop in that part of the table. A map 'beats the best control' only if the lower end of that interval is above zero. Detected fakes = fake images with a logit above the model's t_95 (table T5); flips = share of them that fall to t_95 or below after 30% of the cells are deleted. Occlusion maps are made with a gray patch, so the gray fill favours occlusion; the blur fill is the main test. Model A (a ResNet) has no attention, so it has no attention rollout. All drops are in logit units. Two parts split the detected fakes into SD v1.4, SD v1.5 and Wukong (the training generator and the two generators closest to it) and the other five generators. Models: A, B and C on the `jpeg` protocol (every image, real and fake, re-encoded to JPEG quality 95).

Detected fakes, deleted cells replaced by a blurred copy of the image (main test). Best control: A: random, B: random, C: center:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control | Flips (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 186 | 1.51 | 3.14 | 4.85 | 3.17 | -0.77 [-1.17, -0.39] | -0.77 [-1.17, -0.39] | no | 11.3 |
| A | occlusion | 186 | 3.82 | 5.67 | 6.82 | 5.43 | +1.50 [+1.19, +1.83] | +1.50 [+1.19, +1.83] | yes | 14.5 |
| A | random map (control) | 186 | 2.71 | 4.07 | 5.03 | 3.94 | - | - | (control) | 5.4 |
| A | center map (control) | 186 | 0.40 | 1.45 | 2.39 | 1.41 | -2.52 [-2.91, -2.13] | -2.52 [-2.91, -2.13] | (control) | 3.2 |
| B | Grad-CAM | 274 | 0.90 | 1.54 | 1.94 | 1.46 | -0.09 [-0.23, +0.06] | -0.09 [-0.23, +0.06] | no | 10.9 |
| B | occlusion | 274 | 1.35 | 1.66 | 1.93 | 1.65 | +0.10 [-0.08, +0.28] | +0.10 [-0.08, +0.28] | no | 14.2 |
| B | attention rollout | 274 | 0.57 | 1.14 | 1.47 | 1.06 | -0.49 [-0.65, -0.32] | -0.49 [-0.65, -0.32] | no | 10.9 |
| B | random map (control) | 274 | 1.03 | 1.64 | 1.97 | 1.55 | - | - | (control) | 12.8 |
| B | center map (control) | 274 | 0.02 | 0.11 | 0.30 | 0.14 | -1.40 [-1.59, -1.21] | -1.40 [-1.59, -1.21] | (control) | 4.4 |
| C | Grad-CAM | 296 | 0.19 | 0.36 | 0.53 | 0.36 | +0.13 [+0.02, +0.24] | -0.05 [-0.23, +0.13] | no | 0.3 |
| C | occlusion | 296 | 0.91 | 1.28 | 1.60 | 1.26 | +1.03 [+0.84, +1.22] | +0.86 [+0.70, +1.02] | yes | 9.8 |
| C | attention rollout | 296 | -0.04 | 0.09 | 0.21 | 0.09 | -0.14 [-0.27, -0.01] | -0.32 [-0.50, -0.15] | no | 0.3 |
| C | random map (control) | 296 | 0.09 | 0.26 | 0.34 | 0.23 | - | -0.17 [-0.37, +0.02] | (control) | 0.0 |
| C | center map (control) | 296 | 0.28 | 0.41 | 0.53 | 0.41 | +0.17 [-0.02, +0.37] | - | (control) | 5.4 |

All fakes, deleted cells replaced by a blurred copy of the image (main test). Best control: A: random, B: random, C: center:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 400 | 0.97 | 1.53 | 1.92 | 1.47 | -0.10 [-0.34, +0.13] | -0.10 [-0.34, +0.13] | no |
| A | occlusion | 400 | 2.25 | 2.98 | 3.34 | 2.86 | +1.29 [+1.09, +1.49] | +1.29 [+1.09, +1.49] | yes |
| A | random map (control) | 400 | 1.38 | 1.75 | 1.57 | 1.57 | - | - | (control) |
| A | center map (control) | 400 | -0.60 | -0.23 | -0.15 | -0.33 | -1.89 [-2.14, -1.64] | -1.89 [-2.14, -1.64] | (control) |
| B | Grad-CAM | 400 | -0.21 | 0.22 | 0.45 | 0.16 | -0.05 [-0.17, +0.07] | -0.05 [-0.17, +0.07] | no |
| B | occlusion | 400 | 0.46 | 0.52 | 0.64 | 0.54 | +0.33 [+0.17, +0.48] | +0.33 [+0.17, +0.48] | yes |
| B | attention rollout | 400 | -0.50 | -0.22 | -0.09 | -0.27 | -0.48 [-0.63, -0.33] | -0.48 [-0.63, -0.33] | no |
| B | random map (control) | 400 | -0.11 | 0.28 | 0.45 | 0.21 | - | - | (control) |
| B | center map (control) | 400 | -0.92 | -1.03 | -1.01 | -0.98 | -1.19 [-1.36, -1.03] | -1.19 [-1.36, -1.03] | (control) |
| C | Grad-CAM | 400 | 0.02 | -0.01 | -0.06 | -0.01 | +0.14 [+0.05, +0.22] | -0.24 [-0.37, -0.10] | no |
| C | occlusion | 400 | 0.68 | 0.92 | 1.11 | 0.90 | +1.05 [+0.91, +1.20] | +0.68 [+0.56, +0.80] | yes |
| C | attention rollout | 400 | -0.19 | -0.28 | -0.38 | -0.28 | -0.13 [-0.25, -0.02] | -0.50 [-0.64, -0.36] | no |
| C | random map (control) | 400 | -0.07 | -0.12 | -0.26 | -0.15 | - | -0.37 [-0.53, -0.21] | (control) |
| C | center map (control) | 400 | 0.17 | 0.24 | 0.26 | 0.22 | +0.37 [+0.21, +0.53] | - | (control) |

Real images, deleted cells replaced by a blurred copy of the image (main test). Best control: A: random, B: random, C: center:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 400 | -0.06 | -0.96 | -2.61 | -1.21 | +0.58 [+0.38, +0.79] | +0.58 [+0.38, +0.79] | yes |
| A | occlusion | 400 | 0.87 | 0.29 | -0.55 | 0.20 | +2.00 [+1.77, +2.22] | +2.00 [+1.77, +2.22] | yes |
| A | random map (control) | 400 | -0.08 | -1.54 | -3.75 | -1.79 | - | - | (control) |
| A | center map (control) | 400 | -2.67 | -2.95 | -3.78 | -3.14 | -1.34 [-1.63, -1.07] | -1.34 [-1.63, -1.07] | (control) |
| B | Grad-CAM | 400 | -1.98 | -2.18 | -2.56 | -2.24 | +0.01 [-0.11, +0.13] | +0.01 [-0.11, +0.13] | no |
| B | occlusion | 400 | -1.44 | -1.91 | -2.36 | -1.90 | +0.34 [+0.20, +0.49] | +0.34 [+0.20, +0.49] | yes |
| B | attention rollout | 400 | -2.44 | -2.94 | -3.47 | -2.95 | -0.70 [-0.84, -0.56] | -0.70 [-0.84, -0.56] | no |
| B | random map (control) | 400 | -2.00 | -2.23 | -2.52 | -2.25 | - | - | (control) |
| B | center map (control) | 400 | -2.81 | -3.60 | -4.13 | -3.51 | -1.26 [-1.42, -1.10] | -1.26 [-1.42, -1.10] | (control) |
| C | Grad-CAM | 400 | -0.54 | -1.00 | -1.49 | -1.01 | +0.12 [+0.08, +0.16] | -0.53 [-0.61, -0.45] | no |
| C | occlusion | 400 | -0.15 | -0.34 | -0.57 | -0.35 | +0.78 [+0.70, +0.86] | +0.13 [+0.08, +0.18] | yes |
| C | attention rollout | 400 | -0.59 | -1.13 | -1.72 | -1.15 | -0.01 [-0.08, +0.05] | -0.66 [-0.76, -0.58] | no |
| C | random map (control) | 400 | -0.64 | -1.13 | -1.64 | -1.13 | - | -0.65 [-0.73, -0.58] | (control) |
| C | center map (control) | 400 | -0.26 | -0.46 | -0.73 | -0.48 | +0.65 [+0.58, +0.73] | - | (control) |

Detected fakes, deleted cells replaced by gray (second test). Best control: A: center, B: random, C: random:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control | Flips (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 186 | 3.01 | 6.33 | 9.49 | 6.28 | +2.66 [+2.11, +3.17] | +1.19 [+0.95, +1.43] | yes | 21.5 |
| A | occlusion | 186 | 4.71 | 7.01 | 9.24 | 6.98 | +3.37 [+2.88, +3.80] | +1.90 [+1.56, +2.24] | yes | 24.7 |
| A | random map (control) | 186 | 3.27 | 3.91 | 3.67 | 3.62 | - | -1.47 [-1.97, -0.92] | (control) | 1.1 |
| A | center map (control) | 186 | 1.98 | 5.44 | 7.83 | 5.08 | +1.47 [+0.92, +1.97] | - | (control) | 15.1 |
| B | Grad-CAM | 274 | 2.18 | 2.57 | 2.76 | 2.50 | -0.03 [-0.14, +0.09] | -0.03 [-0.14, +0.09] | no | 22.3 |
| B | occlusion | 274 | 3.36 | 3.38 | 3.48 | 3.41 | +0.88 [+0.71, +1.04] | +0.88 [+0.71, +1.04] | yes | 28.5 |
| B | attention rollout | 274 | 1.86 | 2.24 | 2.40 | 2.17 | -0.36 [-0.52, -0.20] | -0.36 [-0.52, -0.20] | no | 17.2 |
| B | random map (control) | 274 | 2.27 | 2.65 | 2.67 | 2.53 | - | - | (control) | 20.8 |
| B | center map (control) | 274 | 1.41 | 1.86 | 2.05 | 1.77 | -0.76 [-0.92, -0.57] | -0.76 [-0.92, -0.57] | (control) | 10.2 |
| C | Grad-CAM | 296 | 0.49 | 0.38 | 0.30 | 0.39 | +0.18 [+0.09, +0.27] | +0.18 [+0.09, +0.27] | yes | 1.4 |
| C | occlusion | 296 | 1.71 | 1.77 | 1.75 | 1.74 | +1.53 [+1.34, +1.73] | +1.53 [+1.34, +1.73] | yes | 12.2 |
| C | attention rollout | 296 | 0.22 | 0.08 | 0.06 | 0.12 | -0.09 [-0.21, +0.04] | -0.09 [-0.21, +0.04] | no | 0.7 |
| C | random map (control) | 296 | 0.36 | 0.22 | 0.05 | 0.21 | - | - | (control) | 0.3 |
| C | center map (control) | 296 | 0.05 | 0.04 | 0.04 | 0.04 | -0.17 [-0.29, -0.05] | -0.17 [-0.29, -0.05] | (control) | 1.0 |

All fakes, deleted cells replaced by gray (second test). Best control: A: center, B: random, C: random:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 400 | -0.03 | -0.03 | -0.42 | -0.16 | +2.53 [+2.14, +2.92] | -0.95 [-1.40, -0.49] | no |
| A | occlusion | 400 | 2.14 | 2.64 | 3.23 | 2.67 | +5.36 [+4.95, +5.75] | +1.88 [+1.61, +2.14] | yes |
| A | random map (control) | 400 | -0.80 | -2.60 | -4.68 | -2.69 | - | -3.48 [-3.93, -2.99] | (control) |
| A | center map (control) | 400 | -0.61 | 1.06 | 1.91 | 0.79 | +3.48 [+2.99, +3.93] | - | (control) |
| B | Grad-CAM | 400 | 1.13 | 1.25 | 1.23 | 1.20 | +0.10 [-0.00, +0.20] | +0.10 [-0.00, +0.20] | no |
| B | occlusion | 400 | 2.48 | 2.26 | 2.12 | 2.28 | +1.18 [+1.02, +1.33] | +1.18 [+1.02, +1.33] | yes |
| B | attention rollout | 400 | 0.72 | 0.85 | 0.85 | 0.81 | -0.30 [-0.43, -0.16] | -0.30 [-0.43, -0.16] | no |
| B | random map (control) | 400 | 1.10 | 1.18 | 1.04 | 1.11 | - | - | (control) |
| B | center map (control) | 400 | 0.19 | 0.34 | 0.38 | 0.30 | -0.80 [-0.96, -0.66] | -0.80 [-0.96, -0.66] | (control) |
| C | Grad-CAM | 400 | 0.28 | 0.06 | -0.14 | 0.07 | +0.14 [+0.07, +0.21] | +0.14 [+0.07, +0.21] | yes |
| C | occlusion | 400 | 1.35 | 1.34 | 1.26 | 1.32 | +1.39 [+1.24, +1.54] | +1.39 [+1.24, +1.54] | yes |
| C | attention rollout | 400 | 0.05 | -0.20 | -0.35 | -0.16 | -0.09 [-0.19, +0.01] | -0.09 [-0.19, +0.01] | no |
| C | random map (control) | 400 | 0.19 | -0.05 | -0.34 | -0.07 | - | - | (control) |
| C | center map (control) | 400 | -0.10 | -0.18 | -0.24 | -0.18 | -0.10 [-0.20, -0.01] | -0.10 [-0.20, -0.01] | (control) |

Real images, deleted cells replaced by gray (second test). Best control: A: center, B: random, C: center:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 400 | -0.38 | -1.84 | -4.36 | -2.19 | +1.87 [+1.53, +2.21] | -0.15 [-0.54, +0.23] | no |
| A | occlusion | 400 | 1.44 | 0.91 | 0.14 | 0.83 | +4.90 [+4.60, +5.21] | +2.88 [+2.63, +3.12] | yes |
| A | random map (control) | 400 | -0.96 | -3.77 | -7.46 | -4.06 | - | -2.02 [-2.37, -1.65] | (control) |
| A | center map (control) | 400 | -2.10 | -1.88 | -2.17 | -2.05 | +2.02 [+1.65, +2.37] | - | (control) |
| B | Grad-CAM | 400 | -0.61 | -1.13 | -1.75 | -1.16 | +0.08 [-0.04, +0.20] | +0.08 [-0.04, +0.20] | no |
| B | occlusion | 400 | 0.63 | -0.02 | -0.68 | -0.02 | +1.22 [+1.07, +1.37] | +1.22 [+1.07, +1.37] | yes |
| B | attention rollout | 400 | -1.13 | -1.80 | -2.46 | -1.80 | -0.55 [-0.69, -0.43] | -0.55 [-0.69, -0.43] | no |
| B | random map (control) | 400 | -0.69 | -1.23 | -1.80 | -1.24 | - | - | (control) |
| B | center map (control) | 400 | -1.95 | -2.49 | -3.03 | -2.49 | -1.25 [-1.41, -1.09] | -1.25 [-1.41, -1.09] | (control) |
| C | Grad-CAM | 400 | -0.15 | -0.48 | -0.91 | -0.51 | +0.11 [+0.06, +0.15] | -0.13 [-0.20, -0.07] | no |
| C | occlusion | 400 | 0.18 | 0.03 | -0.20 | 0.01 | +0.63 [+0.54, +0.72] | +0.38 [+0.32, +0.45] | yes |
| C | attention rollout | 400 | -0.24 | -0.69 | -1.21 | -0.72 | -0.10 [-0.15, -0.04] | -0.34 [-0.42, -0.27] | no |
| C | random map (control) | 400 | -0.18 | -0.57 | -1.11 | -0.62 | - | -0.24 [-0.30, -0.19] | (control) |
| C | center map (control) | 400 | -0.17 | -0.35 | -0.62 | -0.38 | +0.24 [+0.19, +0.30] | - | (control) |

Detected fakes of SD v1.4, SD v1.5 and Wukong only, deleted cells replaced by a blurred copy of the image (main test). Best control: A: random, B: random, C: random:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control | Flips (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 150 | 1.48 | 3.13 | 4.98 | 3.20 | -1.18 [-1.58, -0.78] | -1.18 [-1.58, -0.78] | no | 2.0 |
| A | occlusion | 150 | 3.92 | 5.88 | 7.18 | 5.66 | +1.29 [+0.96, +1.62] | +1.29 [+0.96, +1.62] | yes | 4.7 |
| A | random map (control) | 150 | 2.96 | 4.50 | 5.67 | 4.37 | - | - | (control) | 1.3 |
| A | center map (control) | 150 | 0.44 | 1.55 | 2.56 | 1.52 | -2.86 [-3.26, -2.43] | -2.86 [-3.26, -2.43] | (control) | 0.7 |
| B | Grad-CAM | 142 | 1.69 | 2.55 | 2.99 | 2.41 | -0.21 [-0.39, -0.04] | -0.21 [-0.39, -0.04] | no | 8.5 |
| B | occlusion | 142 | 1.95 | 2.45 | 2.78 | 2.39 | -0.23 [-0.47, +0.00] | -0.23 [-0.47, +0.00] | no | 7.7 |
| B | attention rollout | 142 | 1.35 | 2.05 | 2.45 | 1.95 | -0.67 [-0.90, -0.44] | -0.67 [-0.90, -0.44] | no | 8.5 |
| B | random map (control) | 142 | 2.00 | 2.76 | 3.12 | 2.62 | - | - | (control) | 11.3 |
| B | center map (control) | 142 | 0.73 | 1.00 | 1.24 | 0.99 | -1.64 [-1.85, -1.42] | -1.64 [-1.85, -1.42] | (control) | 4.2 |
| C | Grad-CAM | 150 | 1.08 | 1.78 | 2.40 | 1.75 | -0.14 [-0.29, +0.00] | -0.14 [-0.29, +0.00] | no | 0.0 |
| C | occlusion | 150 | 1.31 | 2.02 | 2.67 | 2.00 | +0.11 [-0.06, +0.29] | +0.11 [-0.06, +0.29] | no | 0.0 |
| C | attention rollout | 150 | 0.89 | 1.50 | 2.14 | 1.51 | -0.38 [-0.56, -0.22] | -0.38 [-0.56, -0.22] | no | 0.0 |
| C | random map (control) | 150 | 1.23 | 1.93 | 2.51 | 1.89 | - | - | (control) | 0.0 |
| C | center map (control) | 150 | 0.68 | 1.06 | 1.49 | 1.08 | -0.81 [-1.00, -0.63] | -0.81 [-1.00, -0.63] | (control) | 0.0 |

Detected fakes of the other five generators only, deleted cells replaced by a blurred copy of the image (main test). Best control: A: random, B: random, C: center:

| Model | Map | Images | Drop at 10% | Drop at 20% | Drop at 30% | Mean drop | Over random [95% interval] | Over best control [95% interval] | Beats the best control | Flips (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 36 | 1.64 | 3.17 | 4.29 | 3.03 | +0.92 [+0.17, +1.61] | +0.92 [+0.17, +1.61] | yes | 50.0 |
| A | occlusion | 36 | 3.39 | 4.76 | 5.31 | 4.49 | +2.37 [+1.76, +2.95] | +2.37 [+1.76, +2.95] | yes | 55.6 |
| A | random map (control) | 36 | 1.69 | 2.28 | 2.37 | 2.11 | - | - | (control) | 22.2 |
| A | center map (control) | 36 | 0.24 | 1.01 | 1.70 | 0.98 | -1.13 [-1.76, -0.51] | -1.13 [-1.76, -0.51] | (control) | 13.9 |
| B | Grad-CAM | 132 | 0.05 | 0.45 | 0.81 | 0.44 | +0.05 [-0.17, +0.28] | +0.05 [-0.17, +0.28] | no | 13.6 |
| B | occlusion | 132 | 0.71 | 0.81 | 1.02 | 0.84 | +0.46 [+0.19, +0.74] | +0.46 [+0.19, +0.74] | yes | 21.2 |
| B | attention rollout | 132 | -0.28 | 0.17 | 0.41 | 0.10 | -0.29 [-0.54, -0.03] | -0.29 [-0.54, -0.03] | no | 13.6 |
| B | random map (control) | 132 | -0.01 | 0.43 | 0.73 | 0.39 | - | - | (control) | 14.4 |
| B | center map (control) | 132 | -0.75 | -0.84 | -0.71 | -0.77 | -1.15 [-1.45, -0.83] | -1.15 [-1.45, -0.83] | (control) | 4.5 |
| C | Grad-CAM | 146 | -0.73 | -1.10 | -1.38 | -1.07 | +0.40 [+0.26, +0.55] | -0.78 [-1.05, -0.54] | no | 0.7 |
| C | occlusion | 146 | 0.50 | 0.51 | 0.50 | 0.50 | +1.98 [+1.74, +2.24] | +0.79 [+0.58, +1.05] | yes | 19.9 |
| C | attention rollout | 146 | -0.99 | -1.36 | -1.77 | -1.37 | +0.10 [-0.09, +0.28] | -1.09 [-1.34, -0.84] | no | 0.7 |
| C | random map (control) | 146 | -1.08 | -1.45 | -1.89 | -1.47 | - | -1.19 [-1.45, -0.94] | (control) | 0.0 |
| C | center map (control) | 146 | -0.14 | -0.26 | -0.46 | -0.29 | +1.19 [+0.94, +1.45] | - | (control) | 11.0 |

Detected fakes in the sample, of 50 fake images per generator (logit above t_95):

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 28 | 50 | 50 | 1 | 6 | 50 | 1 | 0 | 186 |
| B | 42 | 50 | 50 | 19 | 42 | 42 | 10 | 19 | 274 |
| C | 47 | 50 | 50 | 9 | 35 | 50 | 15 | 40 | 296 |

Detected fakes: how far their logit is above t_95. A deletion flips the decision only if the drop is larger than this distance:

| Model | t_95 (logit) | Detected fakes | Median logit | Median distance above t_95 | Within 2 logits of t_95 (%) |
|---|---:|---:|---:|---:|---:|
| A | -4.10 | 186 | 10.04 | 14.13 | 5.4 |
| B | -0.87 | 274 | 4.03 | 4.90 | 22.3 |
| C | -7.59 | 296 | 5.16 | 12.75 | 33.4 |

Agreement between two maps of the same image: Spearman rank correlation per image (1 = the same ranking of the cells, 0 = no relation). Flat maps are left out:

| Maps compared | Images | Mean | Median | Lowest | Highest |
|---|---:|---:|---:|---:|---:|
| A: Grad-CAM against occlusion | 489 | 0.20 | 0.23 | -0.52 | 0.82 |
| B: Grad-CAM against occlusion | 800 | 0.01 | 0.01 | -0.60 | 0.44 |
| C: Grad-CAM against occlusion | 800 | 0.01 | 0.01 | -0.38 | 0.53 |
| Grad-CAM: Model B against Model C | 800 | 0.13 | 0.13 | -0.42 | 0.64 |
| occlusion: Model B against Model C | 800 | 0.19 | 0.21 | -0.72 | 0.81 |
| attention rollout: Model B against Model C | 800 | 1.00 | 1.00 | 0.99 | 1.00 |

Flat maps: maps with the same value in every cell. Such a map cannot rank the cells, so the deletion test deletes random cells for it. For Grad-CAM this happens when no cell has positive evidence for 'fake' and the ReLU step sets every cell to zero. The last three columns are the fake logit of the images:

| Model | Map | All images | Detected fakes | All fakes | Real images | Median logit, flat maps | Highest logit, flat maps | Median logit, other maps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Grad-CAM | 311 of 800 | 0 of 186 | 121 of 400 | 190 of 400 | -17.28 | -5.78 | -7.23 |
| A | occlusion | 0 of 800 | 0 of 186 | 0 of 400 | 0 of 400 | n/a | n/a | -12.04 |
| B | Grad-CAM | 0 of 800 | 0 of 274 | 0 of 400 | 0 of 400 | n/a | n/a | -2.89 |
| B | occlusion | 0 of 800 | 0 of 274 | 0 of 400 | 0 of 400 | n/a | n/a | -2.89 |
| B | attention rollout | 0 of 800 | 0 of 274 | 0 of 400 | 0 of 400 | n/a | n/a | -2.89 |
| C | Grad-CAM | 0 of 800 | 0 of 296 | 0 of 400 | 0 of 400 | n/a | n/a | -8.29 |
| C | occlusion | 0 of 800 | 0 of 296 | 0 of 400 | 0 of 400 | n/a | n/a | -8.29 |
| C | attention rollout | 0 of 800 | 0 of 296 | 0 of 400 | 0 of 400 | n/a | n/a | -8.29 |

Sanity check (model randomisation, Adebayo et al. 2018): the linear head is replaced by a random one (seed 42) and the maps are made again. Spearman rank correlation between the map of the trained model and the new map, per image; 1 = the map did not change. Compared = images where both maps can rank the cells:

| Model | Map | Images | Compared | Mean | Median | Lowest | Highest |
|---|---|---:|---:|---:|---:|---:|---:|
| C | Grad-CAM | 50 | 50 | -0.04 | -0.05 | -0.45 | 0.50 |
| C | occlusion | 50 | 50 | -0.28 | -0.26 | -0.82 | 0.53 |
| C | attention rollout | 50 | 50 | 1.00 | 1.00 | 1.00 | 1.00 |
