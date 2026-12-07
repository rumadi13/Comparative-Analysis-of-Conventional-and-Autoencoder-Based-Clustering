**Table13_latent_sensitivity.** Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; training until the early-stopping rule or the epoch cap).

| Method   | Clustering   |   Latent dim | F3 map F1     | Volve oracle F1   | Penobscot contrast   |   Stability (ARI) |   Epochs (median) | Stopped at cap   |
|:---------|:-------------|-------------:|:--------------|:------------------|:---------------------|------------------:|------------------:|:-----------------|
| AE       | K-Means      |            8 | 0.819 ± 0.099 | 0.504 ± 0.034     | -0.016 ± 0.020       |              0.33 |               157 | 0/15             |
| AE       | K-Means      |           16 | 0.579 ± 0.182 | 0.499 ± 0.018     | 0.006 ± 0.026        |              0.2  |               287 | 0/15             |
| AE       | K-Means      |           32 | 0.516 ± 0.037 | 0.493 ± 0.009     | -0.057 ± 0.010       |              0.45 |               208 | 0/15             |
| AE       | Ward-HC      |            8 | 0.723 ± 0.169 | 0.507 ± 0.047     | -0.002 ± 0.023       |              0.18 |               157 | 0/15             |
| AE       | Ward-HC      |           16 | 0.814 ± 0.065 | 0.502 ± 0.010     | -0.011 ± 0.029       |              0.12 |               287 | 0/15             |
| AE       | Ward-HC      |           32 | 0.786 ± 0.074 | 0.528 ± 0.025     | 0.021 ± 0.024        |              0.23 |               208 | 0/15             |
| CAE      | K-Means      |            8 | 0.761 ± 0.223 | 0.545 ± 0.016     | -0.033 ± 0.017       |              0.47 |               141 | 0/15             |
| CAE      | K-Means      |           16 | 0.514 ± 0.097 | 0.511 ± 0.031     | -0.038 ± 0.012       |              0.43 |               235 | 0/15             |
| CAE      | K-Means      |           32 | 0.487 ± 0.060 | 0.457 ± 0.016     | 0.007 ± 0.069        |              0.46 |               168 | 0/15             |
| CAE      | Ward-HC      |            8 | 0.883 ± 0.022 | 0.508 ± 0.025     | 0.005 ± 0.012        |              0.26 |               141 | 0/15             |
| CAE      | Ward-HC      |           16 | 0.592 ± 0.259 | 0.494 ± 0.016     | -0.015 ± 0.006       |              0.19 |               235 | 0/15             |
| CAE      | Ward-HC      |           32 | 0.569 ± 0.194 | 0.465 ± 0.026     | 0.004 ± 0.027        |              0.24 |               168 | 0/15             |
| VAE      | GMM          |            8 | 0.691 ± 0.073 | 0.524 ± 0.027     | -0.021 ± 0.041       |              0.4  |               119 | 0/15             |
| VAE      | GMM          |           16 | 0.796 ± 0.007 | 0.485 ± 0.040     | -0.011 ± 0.009       |              0.3  |               127 | 0/15             |
| VAE      | GMM          |           32 | 0.784 ± 0.005 | 0.487 ± 0.016     | -0.035 ± 0.049       |              0.34 |               125 | 0/15             |
| VAE      | Ward-HC      |            8 | 0.451 ± 0.079 | 0.530 ± 0.023     | -0.001 ± 0.017       |              0.16 |               119 | 0/15             |
| VAE      | Ward-HC      |           16 | 0.415 ± 0.106 | 0.529 ± 0.032     | -0.002 ± 0.022       |              0.14 |               127 | 0/15             |
| VAE      | Ward-HC      |           32 | 0.576 ± 0.165 | 0.516 ± 0.040     | -0.005 ± 0.011       |              0.13 |               125 | 0/15             |

*Latent dimension 8 = the models of the main comparison. Clustering: the method's own head (K-Means for AE/CAE, GMM for VAE) and Ward-HC on the same latent code. Stability = ARI across seeds, mean over datasets. Stopped at cap = trainings (datasets × seeds) that ended at the epoch cap instead of the early-stopping rule (Table 12). Epoch cap 300 for the main models and 1000 for the other latent sizes; training has no learning-rate schedule, so the higher cap leaves runs that stopped earlier unchanged. All 135 trainings ended by the early-stopping rule.*
