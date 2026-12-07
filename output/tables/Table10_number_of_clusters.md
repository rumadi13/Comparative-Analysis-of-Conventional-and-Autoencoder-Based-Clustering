**Table10_number_of_clusters.** Data-driven indications of the number of clusters compared with the k used for all methods.

| Dataset   |   k used | Silhouette-optimal k   | Davies–Bouldin-optimal k   | Detection-optimal k   | HDBSCAN (min cluster 150)   | HDBSCAN (min cluster 30)   | DBSCAN at k used: largest cluster   |
|:----------|---------:|:-----------------------|:---------------------------|:----------------------|:----------------------------|:---------------------------|:------------------------------------|
| F3        |        6 | 3 (3–4)                | 4 (3–10)                   | 7.5 (3–10) [map F1]   | 2 clusters, 97% noise       | 2 clusters, 64% noise      | 99%                                 |
| Penobscot |        6 | 3 (3–4)                | 5 (3–10)                   | –                     | 2 clusters, 95% noise       | 2 clusters, 95% noise      | 100%                                |
| Volve     |        6 | 3 (3–4)                | 4 (3–10)                   | 4.5 (3–10) [ARI]      | 2 clusters, 94% noise       | 2 clusters, 94% noise      | 100%                                |

*Optimal k from the k-sensitivity analysis (seed 0): median (range) over methods. HDBSCAN on 15 000 training voxels in the attribute space. DBSCAN largest cluster = share of evaluation voxels in its largest cluster at the k used.*
