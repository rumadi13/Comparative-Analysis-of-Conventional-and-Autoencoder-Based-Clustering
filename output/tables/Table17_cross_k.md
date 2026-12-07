**Table17_cross_k.** Results across the number of clusters: every method and selected ablation cells re-clustered at k = 3, 4, 5, 6, 7, 8, 9, 10 for all seeds (trained representations reused).

| Dataset   | Method / cell            | k = 6         | Mean k = 4–10   | Min–max over k   |   Best k |   Mean rank |
|:----------|:-------------------------|:--------------|:----------------|:-----------------|---------:|------------:|
| F3        | CAE × Ward-HC (ablation) | 0.883 ± 0.022 | 0.866 ± 0.023   | 0.792–0.883      |        6 |         2.4 |
| F3        | CAE × GMM (ablation)     | 0.851 ± 0.027 | 0.835 ± 0.031   | 0.734–0.874      |       10 |         3.9 |
| F3        | AE × Ward-HC (ablation)  | 0.723 ± 0.169 | 0.778 ± 0.102   | 0.674–0.861      |        9 |         6   |
| F3        | CAE+K-Means              | 0.761 ± 0.223 | 0.775 ± 0.095   | 0.555–0.903      |        8 |         3.9 |
| F3        | AE+K-Means               | 0.819 ± 0.099 | 0.762 ± 0.034   | 0.439–0.888      |       10 |         5.4 |
| F3        | VAE+GMM                  | 0.690 ± 0.073 | 0.746 ± 0.029   | 0.667–0.796      |       10 |         7.1 |
| F3        | K-Means                  | 0.816 ± 0.014 | 0.736 ± 0.001   | 0.335–0.913      |       10 |         5.1 |
| F3        | Ward-HC                  | 0.683 ± 0.220 | 0.727 ± 0.056   | 0.445–0.900      |       10 |         6.1 |
| F3        | SOM                      | 0.663 ± 0.154 | 0.688 ± 0.040   | 0.314–0.817      |        8 |         8.7 |
| F3        | GMM                      | 0.697 ± 0.032 | 0.639 ± 0.026   | 0.339–0.754      |        9 |         9.9 |
| F3        | DBSCAN                   | 0.589 ± 0.264 | 0.625 ± 0.246   | 0.551–0.700      |        9 |        10.3 |
| F3        | PCA × Ward-HC (ablation) | 0.620 ± 0.063 | 0.623 ± 0.069   | 0.540–0.686      |       10 |        10.4 |
| F3        | PCA+K-Means              | 0.459 ± 0.007 | 0.506 ± 0.001   | 0.442–0.567      |       10 |        12.3 |
| F3        | VAE × Ward-HC (ablation) | 0.451 ± 0.079 | 0.472 ± 0.080   | 0.382–0.539      |        7 |        13.6 |
| F3        | FCM                      | 0.323 ± 0.000 | 0.323 ± 0.000   | 0.323–0.324      |        4 |        14.9 |
| Volve     | CAE+K-Means              | 0.545 ± 0.016 | 0.538 ± 0.013   | 0.526–0.550      |        5 |         2.1 |
| Volve     | FCM                      | 0.548 ± 0.001 | 0.533 ± 0.003   | 0.508–0.562      |        5 |         2.7 |
| Volve     | VAE × Ward-HC (ablation) | 0.530 ± 0.023 | 0.525 ± 0.024   | 0.502–0.534      |        4 |         3.6 |
| Volve     | VAE+GMM                  | 0.524 ± 0.027 | 0.524 ± 0.017   | 0.506–0.541      |        7 |         4.3 |
| Volve     | Ward-HC                  | 0.506 ± 0.034 | 0.510 ± 0.028   | 0.475–0.564      |        4 |         7.4 |
| Volve     | CAE × Ward-HC (ablation) | 0.508 ± 0.025 | 0.506 ± 0.033   | 0.501–0.514      |        4 |         6.1 |
| Volve     | DBSCAN                   | 0.500 ± 0.000 | 0.500 ± 0.000   | 0.500–0.501      |       10 |         9.3 |
| Volve     | AE × Ward-HC (ablation)  | 0.507 ± 0.047 | 0.499 ± 0.050   | 0.495–0.507      |        6 |         9.6 |
| Volve     | AE+K-Means               | 0.504 ± 0.034 | 0.498 ± 0.022   | 0.473–0.514      |        4 |         9.9 |
| Volve     | SOM                      | 0.507 ± 0.018 | 0.497 ± 0.026   | 0.451–0.547      |        4 |         8.4 |
| Volve     | PCA × Ward-HC (ablation) | 0.512 ± 0.031 | 0.495 ± 0.030   | 0.475–0.515      |        5 |         9.7 |
| Volve     | CAE × GMM (ablation)     | 0.507 ± 0.021 | 0.490 ± 0.010   | 0.474–0.508      |        5 |        10.1 |
| Volve     | GMM                      | 0.518 ± 0.001 | 0.489 ± 0.008   | 0.441–0.518      |        6 |        11   |
| Volve     | PCA+K-Means              | 0.503 ± 0.001 | 0.478 ± 0.001   | 0.435–0.528      |        4 |        12.7 |
| Volve     | K-Means                  | 0.480 ± 0.001 | 0.471 ± 0.001   | 0.415–0.568      |        4 |        13   |

*Mean k = 4–10: each seed's score averaged over the k range, then mean ± s.d. over seeds. Min–max and best k refer to the seed-mean curve within the range; mean rank = rank among all rows of the dataset, averaged over the range. IDEC is not re-clustered (its refinement depends on k). F3 (F3 map F1): Kendall's W of the main-method ranking across k = 0.61; AE × Ward-HC − K-Means, mean over k = 4–10: +0.042 [-0.084, +0.168], 2/5 seeds, higher at 2/7 k values. Volve (Volve oracle F1): Kendall's W of the main-method ranking across k = 0.61; AE × Ward-HC − K-Means, mean over k = 4–10: +0.028 [-0.033, +0.089], 3/5 seeds, higher at 6/7 k values.*
