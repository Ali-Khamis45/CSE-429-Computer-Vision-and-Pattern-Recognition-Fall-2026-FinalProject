**Table T4.** All settings tried for Model D on the `jpeg` protocol (every image, real and fake, re-encoded to JPEG quality 95), trained on SD v1.4 only, tested on the val images of 8 generators (1,000 real + 1,000 fake each). The main-table run of each kind was chosen on the holdout only (4,000 SD v1.4 images): the sparsest mask among the runs within 0.5 points of the best holdout accuracy. The mean test columns were not used to choose. All numbers in %, except the weights and the mask columns.

D v1 (simplified mask):

| Run | Main table | Sparsity weight | HSIC weight | Kept dimensions | Holdout accuracy (%) | Mean accuracy (%) | Mean AP (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| 20261210-2138_causalmask_jpeg |  | 0.01 | 1.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2139_causalmask_jpeg |  | 0.0 | 0.0 | 768 / 768 | 97.8 | 77.8 | 88.3 |
| 20261210-2139_causalmask_jpeg-2 |  | 0.0 | 100.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2140_causalmask_jpeg |  | 0.0 | 1000.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2140_causalmask_jpeg-2 | yes | 0.1 | 0.0 | 381 / 768 | 97.7 | 77.5 | 87.4 |
| 20261210-2141_causalmask_jpeg |  | 0.1 | 100.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2142_causalmask_jpeg |  | 0.1 | 1000.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2142_causalmask_jpeg-2 |  | 1.0 | 0.0 | 124 / 768 | 94.9 | 74.7 | 81.7 |
| 20261210-2143_causalmask_jpeg |  | 1.0 | 100.0 | 331 / 768 | 96.2 | 76.2 | 83.9 |
| 20261210-2143_causalmask_jpeg-2 |  | 1.0 | 1000.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2145_causalmask_jpeg |  | 0.3 | 0.0 | 244 / 768 | 96.6 | 76.5 | 84.5 |
| 20261210-2145_causalmask_jpeg-2 |  | 0.3 | 10.0 | 210 / 768 | 96.7 | 76.7 | 85.3 |
| 20261210-2146_causalmask_jpeg |  | 0.3 | 30.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2146_causalmask_jpeg-2 |  | 0.3 | 100.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |
| 20261210-2147_causalmask_jpeg |  | 0.5 | 0.0 | 130 / 768 | 95.7 | 75.8 | 82.8 |
| 20261210-2147_causalmask_jpeg-2 |  | 0.5 | 10.0 | 127 / 768 | 95.8 | 75.7 | 83.4 |
| 20261210-2148_causalmask_jpeg |  | 0.5 | 30.0 | 255 / 768 | 96.0 | 76.1 | 83.3 |
| 20261210-2148_causalmask_jpeg-2 |  | 0.5 | 100.0 | 768 / 768 | 97.7 | 77.5 | 87.7 |

D v2 (CausalCLIP as in the paper):

| Run | Main table | Training features | lr | alpha | beta | Sparsity weight | HSIC weight | Temperature | p | Mask mean | Adversary (%) | Holdout accuracy (%) | Mean accuracy (%) | Mean AP (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261210-2214_causalclip_jpeg |  | original | 0.0001 | 1.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.433 | 72.5 | 94.8 | 76.6 | 84.2 |
| 20261210-2216_causalclip_jpeg |  | original | 0.001 | 1.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.898 | 75.5 | 96.6 | 77.0 | 85.1 |
| 20261210-2217_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.780 | 90.6 | 98.4 | 78.0 | 89.6 |
| 20261210-2219_causalclip_jpeg |  | original | 0.01 | 0.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.066 | 98.8 | 98.9 | 77.2 | 85.8 |
| 20261210-2219_causalclip_jpeg-2 |  | original | 0.01 | 0.1 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.026 | 98.7 | 98.9 | 77.5 | 86.5 |
| 20261210-2220_causalclip_jpeg |  | original | 0.01 | 10.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.647 | 96.4 | 97.0 | 77.2 | 86.5 |
| 20261210-2222_causalclip_jpeg |  | original | 0.01 | 1.0 | 0.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.849 | 86.0 | 98.6 | 77.3 | 89.2 |
| 20261210-2223_causalclip_jpeg |  | original | 0.01 | 1.0 | 10.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.848 | 87.8 | 98.5 | 77.9 | 88.3 |
| 20261210-2224_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.0 | 1.0 | 0.5 | 0.1 | 0.781 | 93.8 | 96.9 | 77.7 | 86.9 |
| 20261210-2225_causalclip_jpeg | yes | original | 0.01 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.1 | 0.005 | 98.7 | 98.4 | 77.6 | 86.9 |
| 20261210-2226_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 0.0 | 0.5 | 0.1 | 0.796 | 88.2 | 98.2 | 78.0 | 88.7 |
| 20261210-2228_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 100.0 | 0.5 | 0.1 | 1.000 | 50.0 | 97.8 | 77.7 | 88.0 |
| 20261210-2229_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 1.0 | 0.1 | 0.1 | 0.617 | 93.9 | 98.3 | 78.1 | 89.0 |
| 20261210-2230_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 1.0 | 1.0 | 0.1 | 0.781 | 90.8 | 98.0 | 78.2 | 89.0 |
| 20261210-2231_causalclip_jpeg |  | original | 0.01 | 1.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.5 | 0.745 | 91.0 | 98.0 | 77.3 | 87.7 |
| 20261210-2242_causalclip-aug_jpeg |  | original + augmented | 0.01 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.1 | 0.009 | 98.7 | 79.6 | 64.7 | 68.9 |
| 20261210-2244_causalclip-aug_jpeg |  | original + augmented | 0.01 | 0.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.046 | 98.7 | 98.8 | 77.4 | 86.4 |
| 20261210-2245_causalclip-aug_jpeg | yes | original + augmented | 0.01 | 0.1 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.039 | 98.7 | 98.7 | 77.1 | 88.5 |
| 20261210-2247_causalclip-aug_jpeg |  | original + augmented | 0.01 | 1.0 | 0.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.840 | 87.9 | 98.5 | 77.6 | 89.8 |
| 20261210-2248_causalclip-aug_jpeg |  | original + augmented | 0.01 | 1.0 | 10.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.846 | 86.3 | 98.2 | 77.6 | 89.5 |
| 20261210-2249_causalclip-aug_jpeg |  | original + augmented | 0.01 | 1.0 | 1.0 | 0.1 | 1.0 | 0.5 | 0.1 | 0.813 | 89.5 | 98.2 | 76.8 | 89.5 |
