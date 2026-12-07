**Table5b_Volve_petrophysical.** Volve 3D: agreement with the CPI petrophysical classes of 1,260 voxels along 18 well paths (mean ± s.d. over seeds).

| Family       | Method      | ARI               | NMI               | V-measure         | HC F1 (DHI rule)   | MCC                | Oracle HC F1      |
|:-------------|:------------|:------------------|:------------------|:------------------|:-------------------|:-------------------|:------------------|
| Conventional | K-Means     | 0.029 ± 0.000     | **0.053 ± 0.000** | **0.053 ± 0.000** | 0.047 ± 0.002      | -0.159 ± 0.002     | 0.480 ± 0.001     |
| Conventional | GMM         | 0.027 ± 0.000     | 0.047 ± 0.000     | 0.047 ± 0.000     | **0.081 ± 0.000**  | -0.111 ± 0.000     | 0.518 ± 0.001     |
| Conventional | FCM         | **0.039 ± 0.003** | 0.046 ± 0.001     | 0.046 ± 0.001     | 0.006 ± 0.009      | **-0.074 ± 0.065** | **0.548 ± 0.001** |
| Conventional | SOM         | 0.027 ± 0.009     | 0.047 ± 0.004     | 0.047 ± 0.004     | 0.038 ± 0.013      | -0.160 ± 0.020     | 0.507 ± 0.018     |
| Conventional | Ward-HC     | 0.029 ± 0.009     | 0.048 ± 0.009     | 0.048 ± 0.009     | 0.051 ± 0.032      | -0.167 ± 0.022     | 0.506 ± 0.034     |
| Conventional | DBSCAN      | -0.000 ± 0.001    | 0.001 ± 0.001     | 0.001 ± 0.001     | 0.500 ± 0.000      | 0.006 ± 0.009      | 0.500 ± 0.000     |
| Conventional | PCA+K-Means | 0.020 ± 0.000     | 0.042 ± 0.000     | 0.042 ± 0.000     | 0.068 ± 0.002      | -0.136 ± 0.001     | 0.503 ± 0.001     |
| Autoencoder  | AE+K-Means  | 0.010 ± 0.007     | 0.033 ± 0.007     | 0.033 ± 0.007     | 0.071 ± 0.017      | -0.124 ± 0.009     | 0.504 ± 0.034     |
| Autoencoder  | CAE+K-Means | 0.000 ± 0.003     | 0.046 ± 0.006     | 0.046 ± 0.006     | 0.024 ± 0.022      | -0.123 ± 0.009     | 0.545 ± 0.016     |
| Autoencoder  | VAE+GMM     | 0.003 ± 0.007     | 0.035 ± 0.009     | 0.035 ± 0.009     | 0.064 ± 0.015      | -0.125 ± 0.023     | 0.524 ± 0.027     |
| Autoencoder  | IDEC        | 0.006 ± 0.004     | 0.033 ± 0.004     | 0.033 ± 0.004     | 0.050 ± 0.010      | -0.114 ± 0.008     | 0.490 ± 0.020     |

*Classes from the operator's CPI: non-reservoir if VSH > 0.5 or PHIF < 0.08; otherwise HC-bearing if SW < 0.6, else water-bearing (non-reservoir: 583, water-bearing reservoir: 257, HC-bearing reservoir: 420). Oracle HC F1 = best single cluster or pair chosen with the labels (upper bound, not label-free). Prevalence baseline (every voxel labelled HC): F1 = 0.500. DBSCAN: degenerate partition (HC-candidate cluster ≥ 95% of the voxels); its scores reflect class prevalence, not detection, and it is not marked as best.*
