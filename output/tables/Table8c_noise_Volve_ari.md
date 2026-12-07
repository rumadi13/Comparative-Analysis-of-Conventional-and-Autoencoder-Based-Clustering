**Table8c_noise_Volve_ari.** Volve: ARI against the CPI well-path classes versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.028     | 0.026     | 0.018     | 0.012     | 0.002     |
| GMM         | 0.030     | 0.025     | 0.015     | 0.008     | 0.004     |
| FCM         | **0.039** | **0.035** | **0.036** | 0.015     | 0.009     |
| SOM         | 0.031     | 0.020     | 0.016     | 0.012     | 0.005     |
| Ward-HC     | 0.039     | 0.021     | 0.014     | 0.003     | 0.002     |
| DBSCAN      | 0.000     | 0.000     | -0.000    | -0.000    | 0.000     |
| PCA+K-Means | 0.020     | 0.017     | 0.010     | **0.016** | 0.008     |
| AE+K-Means  | 0.010     | 0.010     | 0.009     | 0.012     | **0.009** |
| CAE+K-Means | 0.006     | 0.002     | 0.003     | 0.007     | 0.004     |
| VAE+GMM     | 0.009     | 0.006     | 0.004     | 0.011     | 0.007     |
| IDEC        | 0.009     | 0.007     | 0.005     | 0.006     | 0.002     |