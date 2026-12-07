**Table20_f3_scoring_variants.** F3: sensitivity of the score to the reference and to the ±band restriction (mean ± s.d. over seeds).

| Method                       | Map F1 (standard)   | Map F1, zone unscored   | Map F1, zone = HC   |   FP traces in zone (%) | Voxel F1 (3-D ROI)   | Voxel precision   |   FP voxels outside band (%) |
|:-----------------------------|:--------------------|:------------------------|:--------------------|------------------------:|:---------------------|:------------------|-----------------------------:|
| K-Means                      | 0.813 ± 0.015       | 0.817 ± 0.015           | 0.819 ± 0.015       |                     2.8 | 0.408 ± 0.025        | 0.328 ± 0.036     |                         90.5 |
| GMM                          | 0.697 ± 0.032       | 0.700 ± 0.032           | 0.703 ± 0.032       |                     1.5 | 0.343 ± 0.016        | 0.218 ± 0.013     |                         87.7 |
| FCM                          | 0.323 ± 0.000       | 0.324 ± 0.000           | 0.326 ± 0.000       |                     0.3 | 0.082 ± 0.001        | 0.043 ± 0.000     |                         86.7 |
| SOM                          | 0.663 ± 0.154       | 0.666 ± 0.156           | 0.668 ± 0.155       |                     1.7 | 0.209 ± 0.113        | 0.154 ± 0.108     |                         90.3 |
| Ward-HC                      | 0.683 ± 0.220       | 0.687 ± 0.222           | 0.689 ± 0.221       |                     3.1 | 0.333 ± 0.186        | 0.265 ± 0.208     |                         88   |
| DBSCAN                       | 0.589 ± 0.264       | 0.591 ± 0.266           | 0.589 ± 0.266       |                    24.1 | 0.195 ± 0.054        | 0.887 ± 0.052     |                         87.7 |
| PCA+K-Means                  | 0.459 ± 0.007       | 0.460 ± 0.007           | 0.463 ± 0.007       |                     0.5 | 0.159 ± 0.005        | 0.095 ± 0.003     |                         82.2 |
| AE+K-Means                   | 0.819 ± 0.099       | 0.823 ± 0.101           | 0.824 ± 0.100       |                     4.8 | 0.443 ± 0.213        | 0.411 ± 0.220     |                         90.2 |
| CAE+K-Means                  | 0.761 ± 0.223       | 0.762 ± 0.223           | 0.761 ± 0.219       |                     4.2 | 0.338 ± 0.224        | 0.393 ± 0.312     |                         93.4 |
| VAE+GMM                      | 0.691 ± 0.073       | 0.694 ± 0.074           | 0.696 ± 0.074       |                     1.6 | 0.382 ± 0.126        | 0.288 ± 0.118     |                         82.4 |
| IDEC                         | 0.678 ± 0.147       | 0.681 ± 0.149           | 0.683 ± 0.149       |                     1.6 | 0.274 ± 0.179        | 0.177 ± 0.121     |                         90.6 |
| DHI threshold, mean plus 1sd | 0.455               | 0.457                   | 0.460               |                     0.5 | 0.200                | 0.115             |                         83.9 |
| DHI threshold, matched       | 0.786 ± 0.019       | 0.789 ± 0.019           | 0.791 ± 0.019       |                     2.4 | 0.450 ± 0.020        | 0.362 ± 0.034     |                         87.4 |

*Map F1 is computed inside the band around the interpreted bright-spot time. 'Zone unscored': bright, uninterpreted anomalies outside the outline are left out of the scoring; 'zone = HC': they count as reference HC (upper scenario). Voxel F1: every evaluation voxel of the 3-D ROI is scored (reference = inside the outline and within the band), so false positives outside the band count. Zone = traces outside the interpreted outline whose mean DHI score in the reference band is at least the 25th percentile of the traces inside it (59 traces in 1 patches of at least 25 traces, versus 4823 reference traces).*
