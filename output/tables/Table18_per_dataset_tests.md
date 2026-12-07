**Table18_per_dataset_tests.** Primary analysis per dataset: Friedman test of the detection score over the methods, with the seeds as blocks.

| Dataset              | Metric                  |   Blocks (seeds) |   Methods |   Friedman χ² |   p-value |   Kendall's W |   Nemenyi CD | Best average ranks                           |
|:---------------------|:------------------------|-----------------:|----------:|--------------:|----------:|--------------:|-------------:|:---------------------------------------------|
| F3                   | F3 map F1               |                5 |        10 |         25.49 |  0.00247  |          0.57 |         6.06 | AE+K-Means 3.0; K-Means 3.2; CAE+K-Means 3.6 |
| Volve                | Volve oracle F1         |                5 |        10 |         28.77 |  0.000709 |          0.64 |         6.06 | CAE+K-Means 1.8; FCM 2.0; VAE+GMM 4.0        |
| Penobscot (appendix) | Penobscot well contrast |                5 |        10 |         28.97 |  0.000657 |          0.64 |         6.06 | Ward-HC 1.8; SOM 2.6; FCM 3.2                |

*Seeds of one survey are repeated runs, so the tests describe run-to-run variation on that survey, not generalisation to other surveys. Kendall's W = χ² / (n (k − 1)) is the effect size of the Friedman test. Left out: DBSCAN (degenerate partitions).*
