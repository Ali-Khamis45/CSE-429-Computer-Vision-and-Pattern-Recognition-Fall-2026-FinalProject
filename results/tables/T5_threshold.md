**Table T5.** Threshold analysis. Instead of 0.5, the decision threshold is set from the 2,000 REAL holdout images only (ImageNet photos from the SD v1.4 training folder, not trained on): t_95 and t_99 are the 95th and 99th percentile of their logits, so 5% and 1% of the real holdout images are called fake. Fake images of the test generators are never used to choose a threshold. The two 'TPR at a fixed FPR' parts are for comparison only: there the threshold is set on each generator's own real test images. FPR = share of real images called fake, TPR = share of fake images called fake. All numbers in %, except the thresholds. Rows: our models on the `jpeg` protocol (every image, real and fake, re-encoded to JPEG quality 95), trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each).

Thresholds, set on the real holdout images only (score = sigmoid of the logit; the usual threshold is logit 0 = score 0.5):

| Model | t_95 (logit) | t_95 (score) | t_99 (logit) | t_99 (score) |
|---|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | -4.10 | 0.016346 | 0.52 | 0.628149 |
| B: linear probe on frozen CLIP (UnivFD-style) | -0.87 | 0.295051 | 1.91 | 0.871092 |
| C: CLIP ViT-L/14 + LoRA | -7.59 | 0.000506 | -6.37 | 0.001715 |
| D v1: CausalCLIP-style mask (simplified) | -0.73 | 0.325823 | 1.75 | 0.851951 |
| D v2: CausalCLIP as in the paper (faithful) | -3.04 | 0.045864 | 5.94 | 0.997366 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | -5.13 | 0.005911 | 4.13 | 0.984151 |
| B + aug: linear probe, trained with blur + JPEG augmentation | -1.10 | 0.249898 | 1.79 | 0.856853 |

Accuracy at the usual threshold 0.5, as in T2 (for comparison):

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 66.2 | 99.1 | 98.7 | 49.5 | 50.3 | 97.0 | 49.5 | 49.4 | 70.0 | 65.8 |
| B: linear probe on frozen CLIP (UnivFD-style) | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 | 77.9 | 75.1 |
| C: CLIP ViT-L/14 + LoRA | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 | 70.7 | 66.6 |
| D v1: CausalCLIP-style mask (simplified) | 85.9 | 96.8 | 96.5 | 60.4 | 79.8 | 90.0 | 56.5 | 53.9 | 77.5 | 74.7 |
| D v2: CausalCLIP as in the paper (faithful) | 82.8 | 98.0 | 97.8 | 58.2 | 75.6 | 91.3 | 58.4 | 58.8 | 77.6 | 74.7 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 81.4 | 98.2 | 97.8 | 60.5 | 64.9 | 92.8 | 60.2 | 60.9 | 77.1 | 74.1 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 83.9 | 96.9 | 96.2 | 59.8 | 69.2 | 90.0 | 57.6 | 58.3 | 76.5 | 73.6 |

Accuracy at t_95:

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 75.9 | 98.1 | 97.5 | 48.7 | 51.2 | 96.7 | 48.9 | 48.5 | 70.7 | 66.8 |
| B: linear probe on frozen CLIP (UnivFD-style) | 87.2 | 96.5 | 96.4 | 62.2 | 83.6 | 92.2 | 59.8 | 59.8 | 79.7 | 77.3 |
| C: CLIP ViT-L/14 + LoRA | 93.8 | 97.9 | 97.9 | 54.2 | 81.7 | 97.5 | 62.4 | 81.0 | 83.3 | 81.2 |
| D v1: CausalCLIP-style mask (simplified) | 87.6 | 96.5 | 95.9 | 62.4 | 82.7 | 91.2 | 58.8 | 56.2 | 78.9 | 76.4 |
| D v2: CausalCLIP as in the paper (faithful) | 84.3 | 96.2 | 96.0 | 61.6 | 78.6 | 91.1 | 63.7 | 62.0 | 79.2 | 76.8 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 85.4 | 96.9 | 96.0 | 67.0 | 73.4 | 93.5 | 68.4 | 69.8 | 81.3 | 79.1 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 85.0 | 95.3 | 95.6 | 64.1 | 74.2 | 91.3 | 61.1 | 63.5 | 78.8 | 76.4 |

Accuracy at t_99:

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 65.0 | 99.1 | 98.9 | 49.5 | 50.2 | 97.0 | 49.6 | 49.6 | 69.8 | 65.7 |
| B: linear probe on frozen CLIP (UnivFD-style) | 78.8 | 95.4 | 95.2 | 54.2 | 70.2 | 84.7 | 52.3 | 52.4 | 72.9 | 69.7 |
| C: CLIP ViT-L/14 + LoRA | 88.6 | 99.7 | 99.6 | 50.3 | 64.1 | 99.5 | 54.2 | 54.1 | 76.3 | 72.9 |
| D v1: CausalCLIP-style mask (simplified) | 79.0 | 95.0 | 94.7 | 54.7 | 70.7 | 84.5 | 52.6 | 51.4 | 72.8 | 69.7 |
| D v2: CausalCLIP as in the paper (faithful) | 75.5 | 95.5 | 95.8 | 55.8 | 69.1 | 87.6 | 55.2 | 55.3 | 73.7 | 70.6 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 76.8 | 98.2 | 97.5 | 56.4 | 60.4 | 88.8 | 56.4 | 55.5 | 73.7 | 70.2 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 77.2 | 94.5 | 94.0 | 55.2 | 60.1 | 84.5 | 53.2 | 53.1 | 71.5 | 68.2 |

FPR that t_95 gives on each generator's real test images (5.0 on the holdout):

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 4.4 | 3.6 | 4.7 | 4.7 | 5.0 | 5.4 | 4.0 | 3.4 | 4.4 | 4.5 |
| B: linear probe on frozen CLIP (UnivFD-style) | 6.7 | 6.2 | 6.6 | 7.0 | 7.6 | 7.5 | 6.5 | 6.1 | 6.8 | 6.9 |
| C: CLIP ViT-L/14 + LoRA | 3.8 | 4.3 | 4.2 | 5.0 | 4.4 | 5.1 | 4.9 | 4.7 | 4.5 | 4.6 |
| D v1: CausalCLIP-style mask (simplified) | 7.2 | 6.0 | 6.7 | 7.1 | 7.7 | 7.3 | 6.7 | 6.1 | 6.8 | 7.0 |
| D v2: CausalCLIP as in the paper (faithful) | 5.6 | 6.9 | 7.2 | 6.8 | 7.0 | 6.1 | 7.0 | 5.5 | 6.5 | 6.5 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 6.6 | 6.0 | 7.8 | 6.3 | 7.9 | 6.9 | 5.8 | 6.6 | 6.7 | 6.8 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 8.5 | 8.6 | 7.7 | 8.5 | 8.8 | 8.4 | 7.5 | 7.0 | 8.1 | 8.1 |

FPR that t_99 gives on each generator's real test images (1.0 on the holdout):

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 0.9 | 0.7 | 0.9 | 1.3 | 1.0 | 0.9 | 1.0 | 0.8 | 0.9 | 1.0 |
| B: linear probe on frozen CLIP (UnivFD-style) | 1.1 | 1.5 | 1.4 | 1.5 | 2.1 | 2.6 | 1.5 | 1.0 | 1.6 | 1.6 |
| C: CLIP ViT-L/14 + LoRA | 1.0 | 0.7 | 0.9 | 1.2 | 1.1 | 1.0 | 0.6 | 1.7 | 1.0 | 1.1 |
| D v1: CausalCLIP-style mask (simplified) | 0.9 | 1.3 | 1.5 | 1.5 | 2.4 | 2.1 | 1.8 | 1.3 | 1.6 | 1.6 |
| D v2: CausalCLIP as in the paper (faithful) | 1.0 | 1.5 | 0.8 | 1.2 | 1.5 | 1.4 | 1.7 | 0.7 | 1.2 | 1.2 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 1.2 | 1.2 | 1.8 | 1.2 | 1.8 | 1.4 | 1.5 | 1.0 | 1.4 | 1.4 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 1.1 | 1.7 | 1.9 | 1.5 | 1.9 | 2.7 | 1.8 | 0.9 | 1.7 | 1.7 |

TPR that t_95 gives on each generator's fake test images:

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 56.3 | 99.8 | 99.8 | 2.1 | 7.4 | 98.8 | 1.7 | 0.5 | 45.8 | 38.1 |
| B: linear probe on frozen CLIP (UnivFD-style) | 81.1 | 99.2 | 99.3 | 31.3 | 74.8 | 91.8 | 26.1 | 25.6 | 66.2 | 61.4 |
| C: CLIP ViT-L/14 + LoRA | 91.3 | 100.0 | 100.0 | 13.4 | 67.8 | 100.0 | 29.7 | 66.6 | 71.1 | 67.0 |
| D v1: CausalCLIP-style mask (simplified) | 82.4 | 98.9 | 98.5 | 31.9 | 73.0 | 89.8 | 24.2 | 18.5 | 64.7 | 59.8 |
| D v2: CausalCLIP as in the paper (faithful) | 74.2 | 99.3 | 99.3 | 30.0 | 64.2 | 88.3 | 34.4 | 29.4 | 64.9 | 60.0 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 77.4 | 99.7 | 99.8 | 40.4 | 54.6 | 94.0 | 42.6 | 46.2 | 69.3 | 65.0 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 78.5 | 99.2 | 98.9 | 36.7 | 57.2 | 91.1 | 29.6 | 34.0 | 65.7 | 60.9 |

Comparison only: TPR at 5% FPR, threshold set on each generator's own real test images:

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 57.1 | 99.8 | 99.8 | 2.1 | 7.7 | 98.6 | 2.3 | 1.0 | 46.0 | 38.4 |
| B: linear probe on frozen CLIP (UnivFD-style) | 77.7 | 98.9 | 98.8 | 24.7 | 62.7 | 86.7 | 18.7 | 21.9 | 61.3 | 55.9 |
| C: CLIP ViT-L/14 + LoRA | 93.0 | 100.0 | 100.0 | 13.4 | 70.5 | 100.0 | 30.3 | 70.1 | 72.2 | 68.2 |
| D v1: CausalCLIP-style mask (simplified) | 78.1 | 98.7 | 98.1 | 26.3 | 62.5 | 84.0 | 18.5 | 15.9 | 60.3 | 54.8 |
| D v2: CausalCLIP as in the paper (faithful) | 74.0 | 99.3 | 99.3 | 25.6 | 61.1 | 87.6 | 29.1 | 28.9 | 63.1 | 57.9 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 75.2 | 99.7 | 99.5 | 36.9 | 44.5 | 92.9 | 38.6 | 41.9 | 66.2 | 61.4 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 72.9 | 98.7 | 97.6 | 23.9 | 42.7 | 84.5 | 22.3 | 26.4 | 58.6 | 52.9 |

Comparison only: TPR at 1% FPR, threshold set on each generator's own real test images:

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean unseen (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 31.7 | 99.2 | 98.6 | 0.3 | 1.7 | 95.2 | 0.2 | 0.0 | 40.9 | 32.5 |
| B: linear probe on frozen CLIP (UnivFD-style) | 57.6 | 89.6 | 89.4 | 6.2 | 34.2 | 61.4 | 4.4 | 6.3 | 43.6 | 37.1 |
| C: CLIP ViT-L/14 + LoRA | 80.1 | 100.0 | 100.0 | 1.5 | 28.4 | 99.9 | 12.1 | 2.4 | 53.1 | 46.3 |
| D v1: CausalCLIP-style mask (simplified) | 59.9 | 87.4 | 85.2 | 6.4 | 30.5 | 54.6 | 3.4 | 3.4 | 41.4 | 34.8 |
| D v2: CausalCLIP as in the paper (faithful) | 52.0 | 76.7 | 95.0 | 11.2 | 32.5 | 61.7 | 6.4 | 12.8 | 43.5 | 38.8 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 53.5 | 97.0 | 95.3 | 12.8 | 16.2 | 77.8 | 10.5 | 13.0 | 47.0 | 39.9 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 54.5 | 81.0 | 83.0 | 8.8 | 15.2 | 46.0 | 3.6 | 8.2 | 37.5 | 31.3 |
