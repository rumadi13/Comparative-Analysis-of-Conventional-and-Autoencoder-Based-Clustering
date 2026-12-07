**Table11d_ablation_silhouette.** Representation × clustering-algorithm ablation: silhouette in the common attribute space, mean over datasets (mean ± s.d.; s.d. over datasets).

| Representation    | K-Means            | GMM            | FCM             | Ward-HC        | SOM            |
|:------------------|:-------------------|:---------------|:----------------|:---------------|:---------------|
| Attributes (11-D) | **0.157 ± 0.012*** | 0.108 ± 0.013* | -0.014 ± 0.076* | 0.111 ± 0.002* | 0.110 ± 0.008* |
| PCA scores (8-D)  | 0.014 ± 0.027*     | 0.003 ± 0.021  | -0.024 ± 0.047  | -0.007 ± 0.013 | -0.012 ± 0.015 |
| AE latent (8-D)   | 0.015 ± 0.022*     | 0.013 ± 0.020  | -0.017 ± 0.015  | 0.002 ± 0.016  | -0.003 ± 0.018 |
| CAE latent (8-D)  | 0.021 ± 0.021*     | 0.009 ± 0.025  | 0.006 ± 0.007   | 0.001 ± 0.016  | 0.004 ± 0.019  |
| VAE latent (8-D)  | 0.006 ± 0.026      | 0.011 ± 0.024* | -0.066 ± 0.022  | -0.016 ± 0.017 | -0.011 ± 0.015 |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*
