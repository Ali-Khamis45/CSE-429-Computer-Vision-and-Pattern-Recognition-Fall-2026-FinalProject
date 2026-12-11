**Table T3.** Cross-generator average precision (%) of all models, trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each). Our rows use the `jpeg` protocol (every image, real and fake, re-encoded to JPEG quality 95). The published rows are copied from other papers and use those papers' setups, which mention no JPEG step (UnivFD: CausalCLIP, arXiv:2512.13285v3, Table 1 (AP), row Univfd, trained on GenImage SD v1.4; CausalCLIP: CausalCLIP, arXiv:2512.13285v3, Table 1 (AP), row Ours, trained on GenImage SD v1.4); n/a = not reported. Random guess = 50.0.

| Model | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean | mean w/o biggan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: ResNet-50, fine-tuned | 86.9 | 100.0 | 99.9 | 46.8 | 60.1 | 99.7 | 46.1 | 47.9 | 73.4 | 77.1 |
| B: linear probe on frozen CLIP (UnivFD-style) | 95.7 | 99.5 | 99.5 | 75.0 | 92.5 | 97.2 | 72.5 | 75.1 | 88.4 | 90.2 |
| C: CLIP ViT-L/14 + LoRA | 98.4 | 100.0 | 100.0 | 71.9 | 93.5 | 100.0 | 82.5 | 90.0 | 92.0 | 92.3 |
| D v1: CausalCLIP-style mask (simplified) | 95.7 | 99.3 | 99.3 | 75.4 | 91.9 | 96.8 | 71.2 | 69.8 | 87.4 | 90.0 |
| D v2: CausalCLIP as in the paper (faithful) | 90.4 | 99.0 | 99.2 | 74.5 | 87.1 | 95.4 | 74.5 | 74.6 | 86.9 | 88.6 |
| D v2 + aug: CausalCLIP, trained with blur + JPEG augmentation | 91.3 | 99.7 | 99.6 | 77.3 | 83.1 | 98.1 | 80.6 | 78.6 | 88.6 | 90.0 |
| B + aug: linear probe, trained with blur + JPEG augmentation | 94.6 | 99.3 | 99.2 | 76.2 | 85.7 | 96.5 | 73.5 | 78.0 | 87.9 | 89.3 |
| UnivFD (published) | 91.1 | 96.0 | 96.3 | 66.3 | 93.7 | 91.0 | 74.5 | n/a | n/a | 87.0 |
| CausalCLIP (published) | 98.2 | 100.0 | 100.0 | 95.4 | 99.5 | 100.0 | 98.8 | n/a | n/a | 98.8 |
