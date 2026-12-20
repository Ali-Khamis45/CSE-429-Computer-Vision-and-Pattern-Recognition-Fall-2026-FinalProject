**Table T10.** Training data size. Model B (one linear layer on the frozen CLIP ViT-L/14 features, `jpeg` protocol) trained on 1,000 to 18,000 images per class of the SD v1.4 training split, seeds 42, 43 and 44 (15 runs). Same settings as Model B (Adam, lr 1e-2, cosine schedule, early stopping with patience 10 on the holdout accuracy); the holdout (2,000 real + 2,000 fake SD v1.4 images) is the same in every run. For one seed the smaller sets are inside the larger ones; at 18,000 per class the three seeds use the same images and differ only in initialisation and batch order (seed 42 gives back Model B exactly). t_95 is set from each run's own 2,000 real holdout images. Mean over the 3 seeds, lowest to highest seed in brackets. 7 unseen = mean over the 7 test generators that are not SD v1.4 (1,000 real + 1,000 fake each). All numbers in %, except the image counts and epochs.

Mean over the 3 seeds (lowest-highest):

| Images per class | Training images | Holdout accuracy | 7 unseen: accuracy at 0.5 | 7 unseen: accuracy at t_95 | 7 unseen: AP | 7 unseen: FPR of t_95 on real test images | Best epoch (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1,000 | 2,000 | 95.2 (95.0-95.5) | 72.5 (72.4-72.6) | 71.9 (71.7-72.3) | 79.8 (79.6-80.2) | 7.1 (7.1-7.2) | 69 |
| 2,500 | 5,000 | 96.4 (96.1-96.5) | 73.8 (73.3-74.6) | 73.9 (73.2-74.7) | 82.7 (82.0-83.7) | 7.1 (6.9-7.2) | 57 |
| 5,000 | 10,000 | 97.1 (97.0-97.2) | 74.7 (74.0-75.1) | 75.3 (74.5-76.0) | 84.7 (83.9-85.3) | 6.6 (6.1-6.8) | 56 |
| 10,000 | 20,000 | 97.5 (97.5-97.5) | 74.9 (74.4-75.6) | 76.5 (76.2-77.0) | 85.9 (85.5-86.5) | 6.7 (6.5-6.9) | 46 |
| 18,000 | 36,000 | 97.7 (97.7-97.8) | 74.8 (74.5-75.1) | 77.0 (76.8-77.3) | 86.3 (86.1-86.8) | 7.1 (6.9-7.3) | 32 |

Accuracy at t_95 per generator, mean over the 3 seeds:

| Images per class | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 86.1 | 94.6 | 93.8 | 58.1 | 76.8 | 86.4 | 51.5 | 50.7 | 71.9 |
| 2,500 | 86.8 | 95.7 | 95.0 | 60.1 | 79.8 | 89.1 | 53.2 | 53.1 | 73.9 |
| 5,000 | 87.4 | 96.2 | 95.9 | 61.1 | 81.6 | 90.0 | 55.8 | 55.5 | 75.3 |
| 10,000 | 87.8 | 96.4 | 96.2 | 61.7 | 82.7 | 91.6 | 57.7 | 57.9 | 76.5 |
| 18,000 | 87.5 | 96.2 | 96.1 | 62.3 | 83.1 | 92.0 | 58.9 | 59.0 | 77.0 |

AP per generator, mean over the 3 seeds:

| Images per class | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 94.9 | 98.6 | 98.5 | 68.4 | 88.2 | 94.5 | 57.1 | 57.2 | 79.8 |
| 2,500 | 95.5 | 99.1 | 99.0 | 72.4 | 90.3 | 96.0 | 62.2 | 63.3 | 82.7 |
| 5,000 | 95.7 | 99.3 | 99.3 | 74.1 | 91.5 | 96.6 | 67.3 | 68.7 | 84.7 |
| 10,000 | 95.8 | 99.4 | 99.4 | 74.6 | 92.0 | 97.0 | 70.2 | 72.3 | 85.9 |
| 18,000 | 95.7 | 99.5 | 99.4 | 74.7 | 92.2 | 97.2 | 71.4 | 73.6 | 86.3 |
