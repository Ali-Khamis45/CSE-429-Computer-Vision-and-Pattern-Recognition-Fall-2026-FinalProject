**Table T2.** Cross-generator accuracy (%) (threshold 0.5) of all models, trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each). Our rows use the `jpeg` protocol (every image, real and fake, re-encoded to JPEG quality 95). The published rows are copied from other papers and use those papers' setups, which mention no JPEG step (UnivFD: CausalCLIP, arXiv:2512.13285v3, Table 2 (ACC), row Univfd, trained on GenImage SD v1.4; CausalCLIP: CausalCLIP, arXiv:2512.13285v3, Table 2 (ACC), row Ours, trained on GenImage SD v1.4; ResNet-50, GenImage Table 3: GenImage (Zhu et al.), arXiv:2306.08571 (version 2), Table 3 on p. 6, row ResNet-50, trained on GenImage SD V1.4); n/a = not reported. Random guess = 50.0.

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean w/o biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 66.2 | 99.1 | 98.7 | 49.5 | 50.3 | 97.0 | 49.5 | 49.4 | 70.0 | 72.9 |
| B: linear probe on frozen CLIP (UnivFD-style) | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 | 77.9 | 80.9 |
| C: CLIP ViT-L/14 + LoRA | 65.5 | 100.0 | 99.8 | 50.0 | 50.3 | 99.8 | 50.6 | 50.0 | 70.7 | 73.7 |
| D v1: CausalCLIP-style mask (simplified) | 85.9 | 96.8 | 96.5 | 60.4 | 79.8 | 90.0 | 56.5 | 53.9 | 77.5 | 80.8 |
| D v2: CausalCLIP as in the paper (faithful) | 82.8 | 98.0 | 97.8 | 58.2 | 75.6 | 91.3 | 58.4 | 58.8 | 77.6 | 80.3 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 81.4 | 98.2 | 97.8 | 60.5 | 64.9 | 92.8 | 60.2 | 60.9 | 77.1 | 79.4 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 83.9 | 96.9 | 96.2 | 59.8 | 69.2 | 90.0 | 57.6 | 58.3 | 76.5 | 79.1 |
| UnivFD (published) | 71.6 | 83.5 | 84.8 | 53.4 | 75.3 | 73.5 | 55.1 | n/a | n/a | 71.0 |
| CausalCLIP (published) | 80.7 | 99.8 | 99.6 | 78.0 | 89.2 | 99.1 | 90.7 | n/a | n/a | 91.0 |
| ResNet-50, GenImage Table 3 (published) | 54.9 | 99.9 | 99.7 | 53.5 | 61.9 | 98.2 | 56.6 | 52.0 | 72.1 | 75.0 |
