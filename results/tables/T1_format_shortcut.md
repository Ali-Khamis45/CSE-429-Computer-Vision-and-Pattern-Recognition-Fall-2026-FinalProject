**Table T1.** File-format shortcut: Model B (linear probe on frozen CLIP ViT-L/14) trained and tested on four preprocessing variants, in %. orig = files as they are (real = JPEG, fake = PNG); res_only = every image resized to 256 px, no JPEG step; jpeg = every image re-encoded to JPEG quality 95 (the main protocol); jpeg_res = resized, then JPEG. Each row is trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each).

| Model | Metric | midjourney | sdv14 | sdv15 | adm | glide | wukong | vqdm | biggan | mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B on orig | accuracy (%) | 85.5 | 96.9 | 96.9 | 63.4 | 86.4 | 89.8 | 67.7 | 71.9 | 82.3 |
| B on res_only | accuracy (%) | 86.2 | 96.9 | 96.8 | 63.9 | 83.9 | 89.6 | 63.5 | 69.8 | 81.3 |
| B on jpeg | accuracy (%) | 85.5 | 97.2 | 97.0 | 59.6 | 79.9 | 90.8 | 56.5 | 56.5 | 77.9 |
| B on jpeg_res | accuracy (%) | 82.8 | 95.5 | 95.0 | 67.8 | 76.0 | 86.4 | 60.9 | 55.9 | 77.5 |
| B on orig | average precision (%) | 95.9 | 99.7 | 99.4 | 80.0 | 95.5 | 97.2 | 85.0 | 89.6 | 92.8 |
| B on res_only | average precision (%) | 95.7 | 99.6 | 99.4 | 79.2 | 94.0 | 97.1 | 80.0 | 87.5 | 91.5 |
| B on jpeg | average precision (%) | 95.7 | 99.5 | 99.5 | 75.0 | 92.5 | 97.2 | 72.5 | 75.1 | 88.4 |
| B on jpeg_res | average precision (%) | 93.1 | 99.0 | 98.8 | 81.6 | 88.0 | 95.0 | 75.9 | 70.5 | 87.8 |
