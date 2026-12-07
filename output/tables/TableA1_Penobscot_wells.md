**TableA1_Penobscot_wells.** Penobscot: fraction of HC-candidate voxels in a 3 × 3-trace column at L-30 (oil and gas shows) and B-41 (dry hole) over the analysis window.

| Family       | Method      | HC frac. L-30   | HC frac. B-41   | Contrast (shows − dry)   | HC volume frac.   |
|:-------------|:------------|:----------------|:----------------|:-------------------------|:------------------|
| Conventional | K-Means     | 0.143 ± 0.000   | 0.162 ± 0.001   | -0.019 ± 0.000           | 0.126 ± 0.000     |
| Conventional | GMM         | 0.174 ± 0.006   | 0.184 ± 0.019   | -0.010 ± 0.015           | 0.162 ± 0.013     |
| Conventional | FCM         | 0.190 ± 0.257   | 0.187 ± 0.250   | 0.003 ± 0.008            | 0.157 ± 0.209     |
| Conventional | SOM         | 0.196 ± 0.063   | 0.189 ± 0.057   | 0.007 ± 0.013            | 0.159 ± 0.061     |
| Conventional | Ward-HC     | 0.174 ± 0.043   | 0.163 ± 0.028   | **0.011 ± 0.016**        | 0.144 ± 0.034     |
| Conventional | DBSCAN      | 0.999 ± 0.002   | 0.999 ± 0.001   | -0.000 ± 0.001           | 0.999 ± 0.001     |
| Conventional | PCA+K-Means | 0.132 ± 0.001   | 0.183 ± 0.002   | -0.051 ± 0.002           | 0.117 ± 0.000     |
| Autoencoder  | AE+K-Means  | 0.146 ± 0.016   | 0.162 ± 0.010   | -0.016 ± 0.020           | 0.141 ± 0.011     |
| Autoencoder  | CAE+K-Means | 0.139 ± 0.028   | 0.172 ± 0.027   | -0.033 ± 0.017           | 0.144 ± 0.034     |
| Autoencoder  | VAE+GMM     | 0.160 ± 0.032   | 0.181 ± 0.062   | -0.021 ± 0.041           | 0.150 ± 0.030     |
| Autoencoder  | IDEC        | 0.145 ± 0.015   | 0.158 ± 0.030   | -0.013 ± 0.018           | 0.159 ± 0.016     |

*Weak, qualitative validation: two wells only. DBSCAN: degenerate partition (HC-candidate cluster ≥ 95% of the voxels); its scores reflect class prevalence, not detection, and it is not marked as best.*
