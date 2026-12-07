**Table8b_noise_F3_oracle_f1.** F3: oracle map F1 (best cluster) versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.820     | 0.808     | 0.690     | 0.459     | 0.453     |
| GMM         | 0.699     | 0.689     | 0.672     | 0.562     | 0.459     |
| FCM         | 0.324     | 0.324     | 0.328     | 0.330     | 0.336     |
| SOM         | **0.821** | 0.749     | 0.556     | 0.606     | 0.398     |
| Ward-HC     | 0.675     | **0.825** | 0.564     | 0.430     | 0.400     |
| DBSCAN      | 0.814     | 0.647     | 0.664     | 0.547     | 0.320     |
| PCA+K-Means | 0.469     | 0.467     | 0.469     | 0.478     | 0.448     |
| AE+K-Means  | 0.712     | 0.779     | 0.633     | 0.480     | 0.481     |
| CAE+K-Means | 0.660     | 0.654     | 0.727     | 0.718     | **0.502** |
| VAE+GMM     | 0.722     | 0.703     | **0.779** | **0.782** | 0.402     |
| IDEC        | 0.574     | 0.564     | 0.588     | 0.641     | 0.462     |