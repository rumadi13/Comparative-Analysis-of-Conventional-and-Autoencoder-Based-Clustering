**Table19_effect_sizes.** Effect sizes of pre-specified comparisons per dataset (paired over seeds).

| Dataset              | Comparison (A vs B)                       |      A |      B | Δ = A − B [95% CI]      | Wins   |   Wilcoxon p |   TOST p (±0.05) | Verdict            |
|:---------------------|:------------------------------------------|-------:|-------:|:------------------------|:-------|-------------:|-----------------:|:-------------------|
| F3                   | AE+K-Means vs K-Means                     |  0.819 |  0.813 | +0.006 [-0.111, +0.123] | 3/5    |       0.812  |         0.179    | inconclusive       |
| F3                   | CAE+K-Means vs K-Means                    |  0.761 |  0.813 | -0.052 [-0.318, +0.215] | 3/5    |       0.812  |         0.507    | inconclusive       |
| F3                   | AE+K-Means vs PCA+K-Means                 |  0.819 |  0.459 | +0.360 [+0.239, +0.481] | 5/5    |       0.0625 |         0.999    | higher             |
| F3                   | VAE+GMM vs GMM                            |  0.691 |  0.697 | -0.007 [-0.102, +0.089] | 1/5    |       0.625  |         0.138    | inconclusive       |
| F3                   | IDEC vs CAE+K-Means                       |  0.678 |  0.761 | -0.083 [-0.179, +0.014] | 1/5    |       0.188  |         0.8      | inconclusive       |
| F3                   | Median autoencoder vs Median conventional |  0.708 |  0.625 | +0.083 [-0.213, +0.380] | 3/5    |       0.625  |         0.615    | inconclusive       |
| F3                   | Best autoencoder vs Best conventional     |  0.903 |  0.837 | +0.066 [+0.022, +0.111] | 5/5    |       0.0625 |         0.814    | higher             |
| Volve                | AE+K-Means vs K-Means                     |  0.504 |  0.48  | +0.024 [-0.017, +0.066] | 4/5    |       0.125  |         0.081    | inconclusive       |
| Volve                | CAE+K-Means vs K-Means                    |  0.545 |  0.48  | +0.065 [+0.045, +0.085] | 5/5    |       0.0625 |         0.95     | higher             |
| Volve                | AE+K-Means vs PCA+K-Means                 |  0.504 |  0.503 | +0.001 [-0.041, +0.042] | 1/5    |       0.625  |         0.0152   | equivalent (±0.05) |
| Volve                | VAE+GMM vs GMM                            |  0.524 |  0.518 | +0.006 [-0.028, +0.039] | 3/5    |       0.812  |         0.0107   | equivalent (±0.05) |
| Volve                | IDEC vs CAE+K-Means                       |  0.49  |  0.545 | -0.054 [-0.068, -0.041] | 0/5    |       0.0625 |         0.801    | lower              |
| Volve                | Median autoencoder vs Median conventional |  0.516 |  0.51  | +0.006 [-0.012, +0.025] | 3/5    |       0.625  |         0.00133  | equivalent (±0.05) |
| Volve                | Best autoencoder vs Best conventional     |  0.546 |  0.548 | -0.002 [-0.024, +0.020] | 3/5    |       0.812  |         0.00191  | equivalent (±0.05) |
| Penobscot (appendix) | AE+K-Means vs K-Means                     | -0.016 | -0.019 | +0.002 [-0.022, +0.027] | 1/5    |       0.625  |         0.00281  | equivalent (±0.05) |
| Penobscot (appendix) | CAE+K-Means vs K-Means                    | -0.033 | -0.019 | -0.014 [-0.035, +0.007] | 1/5    |       0.125  |         0.00415  | equivalent (±0.05) |
| Penobscot (appendix) | AE+K-Means vs PCA+K-Means                 | -0.016 | -0.051 | +0.035 [+0.008, +0.062] | 5/5    |       0.0625 |         0.0962   | higher             |
| Penobscot (appendix) | VAE+GMM vs GMM                            | -0.021 | -0.01  | -0.011 [-0.063, +0.040] | 1/5    |       0.625  |         0.0526   | inconclusive       |
| Penobscot (appendix) | IDEC vs CAE+K-Means                       | -0.013 | -0.033 | +0.019 [-0.022, +0.061] | 3/5    |       0.312  |         0.0549   | inconclusive       |
| Penobscot (appendix) | Median autoencoder vs Median conventional | -0.023 | -0.006 | -0.016 [-0.022, -0.010] | 0/5    |       0.0625 |         5.25e-05 | lower              |
| Penobscot (appendix) | Best autoencoder vs Best conventional     |  0.004 |  0.016 | -0.012 [-0.045, +0.022] | 1/5    |       0.438  |         0.0171   | equivalent (±0.05) |

*Δ with a t interval over the seeds. Wilcoxon: exact two-sided test; with 5 seeds its smallest attainable p is 0.0625. TOST: two one-sided t tests against ±0.05; 'equivalent' only when both reject (p < 0.05), 'inconclusive' when the difference is neither significant nor shown to be within the margin. The 'best of family' row (best conventional vs best autoencoder method) is biased towards the larger family (8 conventional vs 4 autoencoder methods).*
