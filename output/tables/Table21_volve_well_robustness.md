**Table21_volve_well_robustness.** Volve: robustness of the oracle HC F1 to well-position errors and to the dependence between voxels of the same well (mean over seeds).

| Method          |   Oracle F1 | Mis-tie shifts (min–max)   | Well bootstrap 95 % CI   | Δ vs all-HC baseline [95 % CI]   | P(Δ > 0)   | Leave-one-well-out   |
|:----------------|------------:|:---------------------------|:-------------------------|:---------------------------------|:-----------|:---------------------|
| K-Means         |       0.48  | 0.431–0.503                | [0.359, 0.599]           | -0.020 [-0.095, +0.131]          | 0.52       | 0.457–0.507          |
| GMM             |       0.518 | 0.457–0.516                | [0.322, 0.627]           | +0.018 [-0.059, +0.109]          | 0.66       | 0.456–0.544          |
| FCM             |       0.548 | 0.446–0.579                | [0.362, 0.658]           | +0.048 [-0.049, +0.175]          | 0.79       | 0.495–0.567          |
| SOM             |       0.507 | 0.485–0.515                | [0.349, 0.611]           | +0.007 [-0.063, +0.121]          | 0.65       | 0.452–0.527          |
| Ward-HC         |       0.506 | 0.465–0.516                | [0.358, 0.604]           | +0.006 [-0.061, +0.121]          | 0.67       | 0.473–0.529          |
| DBSCAN          |       0.5   | 0.500–0.503                | [0.266, 0.647]           | +0.000 [-0.000, +0.001]          | 0.70       | 0.436–0.539          |
| PCA+K-Means     |       0.503 | 0.466–0.538                | [0.359, 0.611]           | +0.003 [-0.086, +0.161]          | 0.60       | 0.455–0.523          |
| AE+K-Means      |       0.504 | 0.486–0.512                | [0.333, 0.626]           | +0.004 [-0.052, +0.099]          | 0.66       | 0.440–0.523          |
| CAE+K-Means     |       0.545 | 0.535–0.553                | [0.344, 0.659]           | +0.045 [-0.010, +0.106]          | 0.94       | 0.486–0.566          |
| VAE+GMM         |       0.524 | 0.502–0.539                | [0.351, 0.633]           | +0.024 [-0.048, +0.124]          | 0.73       | 0.464–0.540          |
| IDEC            |       0.49  | 0.482–0.517                | [0.336, 0.624]           | -0.010 [-0.087, +0.119]          | 0.58       | 0.428–0.507          |
| All-HC baseline |       0.5   | –                          | [0.266, 0.647]           | –                                | –          | 0.436–0.539          |

*Mis-tie: the well-path voxels are shifted (il+1, il-1, t+1, t+2, t-1, t-2, xl+1, xl-1; t = samples of 4 ms, il/xl = traces) and re-labelled by each method; the CPI class stays with the original voxel. Well bootstrap: wells resampled with replacement (block bootstrap), oracle chosen within each replicate. Leave-one-well-out: range over the wells left out.*
