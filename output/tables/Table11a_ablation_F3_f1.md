**Table11a_ablation_F3_f1.** Representation × clustering-algorithm ablation: F3 map F1 (label-free DHI rule) (mean ± s.d.; over seeds).

| Representation    | K-Means        | GMM            | FCM            | Ward-HC           | SOM            |
|:------------------|:---------------|:---------------|:---------------|:------------------|:---------------|
| Attributes (11-D) | 0.813 ± 0.015* | 0.697 ± 0.032* | 0.323 ± 0.000* | 0.683 ± 0.220*    | 0.663 ± 0.154* |
| PCA scores (8-D)  | 0.459 ± 0.007* | 0.487 ± 0.024  | 0.332 ± 0.000  | 0.620 ± 0.063     | 0.533 ± 0.027  |
| AE latent (8-D)   | 0.819 ± 0.099* | 0.790 ± 0.067  | 0.301 ± 0.188  | 0.723 ± 0.169     | 0.700 ± 0.189  |
| CAE latent (8-D)  | 0.761 ± 0.223* | 0.851 ± 0.027  | 0.349 ± 0.001  | **0.883 ± 0.022** | 0.605 ± 0.083  |
| VAE latent (8-D)  | 0.494 ± 0.031  | 0.691 ± 0.073* | 0.168 ± 0.158  | 0.451 ± 0.079     | 0.419 ± 0.055  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*
