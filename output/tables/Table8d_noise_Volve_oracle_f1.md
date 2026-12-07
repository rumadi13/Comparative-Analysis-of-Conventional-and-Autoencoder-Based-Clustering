**Table8d_noise_Volve_oracle_f1.** Volve: oracle HC F1 against the CPI well-path labels versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.468     | 0.462     | 0.438     | 0.441     | 0.387     |
| GMM         | 0.483     | 0.478     | 0.473     | 0.417     | 0.441     |
| FCM         | 0.548     | 0.541     | 0.513     | 0.484     | 0.469     |
| SOM         | 0.493     | 0.476     | 0.460     | 0.451     | 0.435     |
| Ward-HC     | 0.544     | 0.483     | 0.483     | 0.464     | 0.432     |
| DBSCAN      | 0.500     | 0.500     | 0.500     | 0.500     | **0.500** |
| PCA+K-Means | 0.498     | 0.496     | 0.478     | **0.530** | 0.484     |
| AE+K-Means  | 0.514     | 0.514     | 0.441     | 0.440     | 0.421     |
| CAE+K-Means | **0.557** | **0.559** | **0.533** | 0.448     | 0.432     |
| VAE+GMM     | 0.537     | 0.500     | 0.478     | 0.435     | 0.400     |
| IDEC        | 0.509     | 0.493     | 0.463     | 0.427     | 0.409     |