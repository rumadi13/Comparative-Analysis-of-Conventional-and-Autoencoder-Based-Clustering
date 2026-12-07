**Table16_dhi_threshold_baseline.** Baseline without clustering: voxels flagged HC by thresholding the DHI score (or envelope / sweetness alone), scored like the HC-candidate clusters.

| Score                            | Rule                         |   F3 flagged (%) |   F3 map F1 |   F3 precision |   F3 recall |   Volve F1 |   Penobscot contrast |
|:---------------------------------|:-----------------------------|-----------------:|------------:|---------------:|------------:|-----------:|---------------------:|
| DHI score (envelope + sweetness) | Top 1/k of voxels            |             16.6 |       0.423 |          0.268 |       1     |      0.035 |               -0.008 |
| DHI score (envelope + sweetness) | Mean + 1 s.d.                |             14.1 |       0.455 |          0.295 |       0.999 |      0.032 |               -0.006 |
| DHI score (envelope + sweetness) | Mean + 2 s.d.                |              1.6 |       0.89  |          0.847 |       0.938 |      0     |               -0.029 |
| DHI score (envelope + sweetness) | Otsu threshold               |             58.9 |       0.32  |          0.191 |       1     |      0.307 |                0.011 |
| DHI score (envelope + sweetness) | Same volume as HC cluster    |              3.5 |       0.786 |          0.658 |       0.976 |      0.028 |                0.001 |
| DHI score (envelope + sweetness) | Best threshold (uses labels) |              1.1 |       0.905 |          0.911 |       0.898 |      0.307 |                0.029 |
| Envelope                         | Top 1/k of voxels            |             16.9 |       0.401 |          0.251 |       0.999 |      0.037 |                0.003 |
| Envelope                         | Mean + 1 s.d.                |             14.2 |       0.432 |          0.276 |       0.999 |      0.034 |                0.014 |
| Envelope                         | Mean + 2 s.d.                |              1.4 |       0.907 |          0.882 |       0.932 |      0     |               -0.012 |
| Envelope                         | Otsu threshold               |             59.9 |       0.32  |          0.19  |       1     |      0.292 |               -0.022 |
| Envelope                         | Same volume as HC cluster    |              3.7 |       0.801 |          0.679 |       0.978 |      0.035 |                0     |
| Envelope                         | Best threshold (uses labels) |              1   |       0.912 |          0.917 |       0.908 |      0.292 |                0.047 |
| Sweetness                        | Top 1/k of voxels            |             16.5 |       0.439 |          0.282 |       0.999 |      0.028 |               -0.02  |
| Sweetness                        | Mean + 1 s.d.                |             14   |       0.47  |          0.307 |       0.998 |      0.028 |               -0.017 |
| Sweetness                        | Mean + 2 s.d.                |              2.3 |       0.783 |          0.678 |       0.927 |      0     |               -0.034 |
| Sweetness                        | Otsu threshold               |             56.1 |       0.321 |          0.191 |       1     |      0.32  |                0.049 |
| Sweetness                        | Same volume as HC cluster    |              3.5 |       0.73  |          0.592 |       0.955 |      0.027 |               -0.018 |
| Sweetness                        | Best threshold (uses labels) |              1.4 |       0.819 |          0.767 |       0.878 |      0.32  |                0.049 |
| Clustering (main comparison)     | K-Means, HC cluster          |              3.5 |       0.813 |          0.693 |       0.983 |      0.047 |               -0.019 |
| Clustering (main comparison)     | AE+K-Means, HC cluster       |              3.8 |       0.819 |          0.744 |       0.929 |      0.071 |               -0.016 |

*Thresholds are set on the training voxels. Top 1/k: k = 6. Same volume: the threshold flags the same fraction of voxels as the HC cluster of K-Means (per seed, mean shown). Best threshold: maximum over a quantile sweep, uses the reference labels (upper bound). Volve F1 = rule-based F1 on the well-path voxels.*
