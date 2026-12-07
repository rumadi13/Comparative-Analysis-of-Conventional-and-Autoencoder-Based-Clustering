**Table11b_ablation_Volve_oracle_f1.** Representation × clustering-algorithm ablation: Volve oracle HC F1 (mean ± s.d.; over seeds).

| Representation    | K-Means        | GMM            | FCM                | Ward-HC        | SOM            |
|:------------------|:---------------|:---------------|:-------------------|:---------------|:---------------|
| Attributes (11-D) | 0.480 ± 0.001* | 0.518 ± 0.001* | **0.548 ± 0.001*** | 0.506 ± 0.034* | 0.507 ± 0.018* |
| PCA scores (8-D)  | 0.503 ± 0.001* | 0.534 ± 0.005  | 0.525 ± 0.003      | 0.512 ± 0.031  | 0.497 ± 0.015  |
| AE latent (8-D)   | 0.504 ± 0.034* | 0.499 ± 0.029  | 0.504 ± 0.015      | 0.507 ± 0.047  | 0.506 ± 0.028  |
| CAE latent (8-D)  | 0.545 ± 0.016* | 0.507 ± 0.021  | 0.503 ± 0.026      | 0.508 ± 0.025  | 0.539 ± 0.030  |
| VAE latent (8-D)  | 0.500 ± 0.033  | 0.524 ± 0.027* | 0.513 ± 0.032      | 0.530 ± 0.023  | 0.485 ± 0.041  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold. Prevalence baseline (every voxel labelled HC): F1 = 0.500; 20 of 25 cells exceed it (maximum 0.548), so differences between cells are differences between near-baseline partitions, not detection.*
