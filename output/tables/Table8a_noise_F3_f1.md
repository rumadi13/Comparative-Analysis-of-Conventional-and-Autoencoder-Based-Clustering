**Table8a_noise_F3_f1.** F3: map F1 of the label-free DHI rule against the interpreted bright spot versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.820     | 0.808     | 0.690     | 0.459     | 0.453     |
| GMM         | 0.699     | 0.689     | 0.672     | 0.552     | 0.459     |
| FCM         | 0.324     | 0.324     | 0.328     | 0.330     | 0.336     |
| SOM         | **0.821** | 0.749     | 0.542     | 0.568     | 0.398     |
| Ward-HC     | 0.675     | **0.825** | 0.564     | 0.295     | 0.193     |
| DBSCAN      | 0.651     | 0.647     | 0.664     | 0.509     | 0.305     |
| PCA+K-Means | 0.460     | 0.454     | 0.461     | 0.478     | 0.448     |
| AE+K-Means  | 0.712     | 0.779     | 0.629     | 0.386     | 0.460     |
| CAE+K-Means | 0.624     | 0.640     | 0.705     | 0.699     | **0.502** |
| VAE+GMM     | 0.694     | 0.697     | **0.779** | **0.782** | 0.364     |
| IDEC        | 0.516     | 0.542     | 0.525     | 0.597     | 0.455     |