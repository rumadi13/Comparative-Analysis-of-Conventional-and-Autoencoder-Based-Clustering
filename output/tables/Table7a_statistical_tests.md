**Table7a_statistical_tests.** Pooled tests over datasets (supplementary): Friedman test with Nemenyi post-hoc, and paired Wilcoxon test of best autoencoder vs best conventional method per block.

| Test                                  |   Blocks (dataset × seed) |   Methods |   Friedman χ² |   p-value |   Nemenyi CD (α=0.05) |   Best-AE vs best-conventional (Wilcoxon p) |   Median difference (AE − conv.) |
|:--------------------------------------|--------------------------:|----------:|--------------:|----------:|----------------------:|--------------------------------------------:|---------------------------------:|
| Silhouette (attribute space)          |                        15 |        10 |        107.8  |  4.12e-19 |                  3.5  |                                     6.1e-05 |                           -0.136 |
| HC detection (F3 F1, Volve oracle F1) |                        10 |        10 |         16.1  |  0.0648   |                  4.28 |                                     0.0645  |                            0.019 |
| Silhouette (own representation)       |                        15 |        10 |        118.99 |  2.16e-21 |                  3.5  |                                     6.1e-05 |                            0.697 |

*Blocks are dataset × seed; seeds of one survey are repeated runs, not independent surveys, and the detection test pools two different metrics, so these p-values overstate the evidence. The per-dataset analysis (Table 18) and the effect sizes (Table 19) are the primary results. Left out of the rankings: DBSCAN (degenerate partitions).*
