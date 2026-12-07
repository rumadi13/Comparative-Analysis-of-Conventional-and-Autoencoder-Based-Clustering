**Table11c_ablation_stability.** Representation × clustering-algorithm ablation: stability (ARI across seeds), mean over datasets (mean ± s.d.; s.d. over datasets).

| Representation    | K-Means        | GMM            | FCM               | Ward-HC        | SOM            |
|:------------------|:---------------|:---------------|:------------------|:---------------|:---------------|
| Attributes (11-D) | 0.962 ± 0.045* | 0.792 ± 0.205* | 0.934 ± 0.024*    | 0.278 ± 0.030* | 0.296 ± 0.027* |
| PCA scores (8-D)  | 0.967 ± 0.032* | 0.655 ± 0.185  | **0.978 ± 0.006** | 0.240 ± 0.036  | 0.293 ± 0.030  |
| AE latent (8-D)   | 0.333 ± 0.126* | 0.347 ± 0.161  | 0.145 ± 0.069     | 0.182 ± 0.055  | 0.222 ± 0.121  |
| CAE latent (8-D)  | 0.469 ± 0.217* | 0.401 ± 0.214  | 0.381 ± 0.282     | 0.258 ± 0.162  | 0.276 ± 0.133  |
| VAE latent (8-D)  | 0.331 ± 0.105  | 0.400 ± 0.182* | 0.244 ± 0.108     | 0.162 ± 0.060  | 0.173 ± 0.063  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*
