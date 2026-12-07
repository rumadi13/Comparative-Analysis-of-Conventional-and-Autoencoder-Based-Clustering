# Comparative Analysis of Conventional and Autoencoder-Based Clustering for Unsupervised Hydrocarbon Identification from Seismic Data

*Auto-generated results report — 2026-12-07 07:23* · config hash `63a907d4dbd6` · seeds [0, 1, 2, 3, 4] · k = 6

## 1. Data

- **F3 (Dutch North Sea)** — SEG-Y (format code 3); ROI inline 100–350, crossline 850–1250, TWT 0.36–0.84 s, dt = 4 ms; reference: polygon_window.
- **Penobscot (Scotian Shelf)** — OpendTect CBVS (int16); ROI inline 1120–1380, crossline 1000–1260, TWT 1.80–2.80 s, dt = 4 ms; reference: wells.
- **Volve (Central North Sea)** — SEG-Y (format code 1), mean of 3 PSDM angle stacks (PP time); ROI inline 10010–10260, crossline 2110–2350, TWT 2.40–2.90 s, dt = 4 ms; reference: well_logs.

> **Volve data.** Real 3D seismic from `<data_root>/volve dataset`: the ST0202 PZ PSDM angle stacks (near, mid, far) in PP time are averaged into one full-stack-equivalent volume. Reference labels are the operator's CPI petrophysics (PHIF, SW, VSH) of 18 wells, classified with cut-offs and upscaled to the 1,260 seismic voxels along the well paths (583 non-reservoir, 257 water-bearing reservoir, 420 HC-bearing reservoir). Because the folder contains no deviation surveys, the wells are positioned with the official well picks (MD, TVDSS, TWT, Easting, Northing per formation top; `<data_root>/volve dataset/metadata/Volve_well_picks.csv`) by interpolation in MD; at reservoir level the pick TWTs agree with the interpreted BCU and Hugin horizons to within about one sample (median offset below 4 ms at BCU and top Hugin).

## 2. Key results (mean ± s.d. over seeds)

- **F3** — best bright-spot map F1 (label-free DHI rule): **AE+K-Means** (0.819 ± 0.099); family medians: conventional 0.663, autoencoder 0.726.
- **F3** — best oracle F1 (best cluster): **AE+K-Means** (0.819 ± 0.099); family medians: conventional 0.694, autoencoder 0.740.
- **Volve** — best ARI vs petrophysical classes: **FCM** (0.039 ± 0.003); family medians: conventional 0.027, autoencoder 0.005.
- **Volve** — best oracle HC F1: **FCM** (0.548 ± 0.001); family medians: conventional 0.506, autoencoder 0.514.
  - Volve prevalence baseline: 33% of the well-path voxels are HC-bearing, so labelling every voxel HC gives F1 = 0.500; oracle F1 values near this level do not indicate class separation.
- **Volve** — best HC F1 (DHI rule): **GMM** (0.081 ± 0.000); family medians: conventional 0.051, autoencoder 0.057.
- **Penobscot** — best HC fraction contrast L-30 − B-41: **Ward-HC** (0.011 ± 0.016); family medians: conventional -0.000, autoencoder -0.019.
  - Penobscot: DBSCAN excluded from 'best' — its HC-candidate cluster covers ≥ 95% of the voxels (degenerate partition), so its reference scores reflect the class prevalence rather than detection (e.g. HC F1 ≈ all-HC baseline).
  - Volve: DBSCAN excluded from 'best' — its HC-candidate cluster covers ≥ 95% of the voxels (degenerate partition), so its reference scores reflect the class prevalence rather than detection (e.g. HC F1 ≈ all-HC baseline).
- **F3** — best silhouette (attribute space): **DBSCAN** (0.323 ± 0.147); family medians: conventional 0.102, autoencoder -0.008.
- **F3** — best stability (ARI across seeds): **FCM** (0.961 ± 0.013); family medians: conventional 0.790, autoencoder 0.406.
- **Penobscot** — best silhouette (attribute space): **K-Means** (0.161 ± 0.001); family medians: conventional 0.112, autoencoder 0.014.
- **Penobscot** — best stability (ARI across seeds): **K-Means** (0.986 ± 0.006); family medians: conventional 0.588, autoencoder 0.229.
- **Volve** — best silhouette (attribute space): **K-Means** (0.166 ± 0.001); family medians: conventional 0.116, autoencoder 0.039.
- **Volve** — best stability (ARI across seeds): **GMM** (0.998 ± 0.001); family medians: conventional 0.914, autoencoder 0.594.

- **Number of clusters.** All methods use k = 6. Data-driven indications (Table10): F3: HDBSCAN finds 2 clusters (97% noise) / 2 clusters (64% noise); DBSCAN puts 99% of the voxels in one cluster. Penobscot: HDBSCAN finds 2 clusters (95% noise) / 2 clusters (95% noise); DBSCAN puts 100% of the voxels in one cluster. Volve: HDBSCAN finds 2 clusters (94% noise) / 2 clusters (94% noise); DBSCAN puts 100% of the voxels in one cluster. The attribute space has weak natural cluster structure (one dominant density mode), so k is a modelling choice; its effect is shown by the k-sensitivity analysis (Fig07, Table9).

- **Noise robustness (F3, map F1, family medians 30 dB → 0 dB added noise):** autoencoder 0.659 → 0.458, conventional 0.675 → 0.398.
- **Noise robustness (Volve, ARI, family medians 30 dB → 0 dB added noise):** autoencoder 0.009 → 0.005, conventional 0.030 → 0.004.

### Statistical tests

| Test                                  |   Blocks (dataset × seed) |   Methods |   Friedman χ² |   p-value |   Nemenyi CD (α=0.05) |   Best-AE vs best-conventional (Wilcoxon p) |   Median difference (AE − conv.) |
|:--------------------------------------|--------------------------:|----------:|--------------:|----------:|----------------------:|--------------------------------------------:|---------------------------------:|
| Silhouette (attribute space)          |                        15 |        10 |        107.8  |  4.12e-19 |                  3.5  |                                     6.1e-05 |                           -0.136 |
| HC detection (F3 F1, Volve oracle F1) |                        10 |        10 |         16.1  |  0.0648   |                  4.28 |                                     0.0645  |                            0.019 |
| Silhouette (own representation)       |                        15 |        10 |        118.99 |  2.16e-21 |                  3.5  |                                     6.1e-05 |                            0.697 |

### Representation × algorithm ablation

- **F3 map F1:** representation effect χ² = 49.0, p = 5.8e-10 (best rank: CAE latent); algorithm effect χ² = 51.9, p = 1.5e-10. Latent − attributes, paired over seed × algorithm: AE latent +0.060 (higher in 18/25, p = 0.18); CAE latent +0.046 (higher in 19/25, p = 0.096); PCA scores -0.202 (higher in 8/25, p = 0.001); VAE latent -0.233 (higher in 3/25, p = 6.6e-06).
  - Best cell CAE latent × Ward-HC (0.883) vs best main-comparison cell AE latent × K-Means (0.819): Δ mean +0.065, higher in 3/5 seeds (Wilcoxon p = 0.31; with 5 seeds the smallest attainable p is 0.0625).
- **Volve oracle F1:** representation effect χ² = 3.5, p = 0.48 (best rank: CAE latent); algorithm effect χ² = 6.3, p = 0.18. Latent − attributes: AE latent -0.002 (higher in 11/25, p = 0.33); CAE latent +0.008 (higher in 15/25, p = 0.4); PCA scores +0.018 (higher in 15/25, p = 0.77); VAE latent -0.001 (higher in 12/25, p = 0.92).
  - Only 20 of 25 cells exceed the all-HC prevalence baseline F1 = 0.500 (maximum 0.548, Attributes × FCM); the latent − attribute differences are differences between near-baseline partitions and do not indicate detection.
- HC detection, pooled (F3 F1, Volve oracle F1): representation effect χ² = 27.5, p = 1.6e-05 (best rank: CAE latent); algorithm effect χ² = 18.8, p = 0.00084. Median difference latent − attributes: AE latent +0.003 (higher in 29/50, p = 0.3); CAE latent +0.025 (higher in 34/50, p = 0.03); PCA scores -0.016 (higher in 23/50, p = 0.014); VAE latent -0.032 (higher in 15/50, p = 0.00013).
- Silhouette (attribute space): representation effect χ² = 127.7, p = 1.2e-26 (best rank: Attributes); algorithm effect χ² = 112.5, p = 2.2e-23. Median difference latent − attributes: AE latent -0.107 (higher in 8/75, p = 3.2e-11); CAE latent -0.103 (higher in 8/75, p = 2.1e-09); PCA scores -0.119 (higher in 7/75, p = 1.6e-09); VAE latent -0.121 (higher in 4/75, p = 1.3e-13).
- Stability (ARI across seeds): representation effect χ² = 36.0, p = 2.9e-07 (best rank: Attributes); algorithm effect χ² = 34.4, p = 6.2e-07. Median difference latent − attributes: AE latent -0.471 (higher in 1/15, p = 0.00018); CAE latent -0.339 (higher in 2/15, p = 0.002); PCA scores -0.001 (higher in 7/15, p = 0.72); VAE latent -0.406 (higher in 0/15, p = 6.1e-05).

**Interpretation.**

- No learned representation consistently beats the best main-comparison cell on F3 (AE latent × K-Means, 0.819).
- Averaged over the algorithms, no learned representation is significantly better than the attributes on F3 (PCA scores and VAE latent significantly worse).
- AE latent, CAE latent and VAE latent are significantly less stable across seeds (median Δ ARI AE latent -0.47, CAE latent -0.34, VAE latent -0.41), partly because every seed trains a different network.
- FCM fails in every representation, so the algorithm matters as much as the representation.

### Training convergence of the autoencoders

- AE+K-Means: converged before the cap in 15/15 runs; epochs run median 157 (range 110–212).
- CAE+K-Means: converged before the cap in 15/15 runs; epochs run median 141 (range 108–254).
- IDEC: converged before the cap in 9/15 runs; epochs run median 159 (range 102–200); final label change median 0.10%.
- VAE+GMM: converged before the cap in 15/15 runs; epochs run median 119 (range 72–136).
- Effect on F3 map F1 (60-epoch models → converged models): AE+K-Means 0.720 → 0.819; CAE+K-Means 0.605 → 0.761; VAE+GMM 0.718 → 0.691; IDEC 0.557 → 0.678.

### Latent-dimension sensitivity

- AE latent + Ward-HC (F3 map F1): 8-D 0.723, 16-D 0.814, 32-D 0.786.
- AE latent + K-Means (F3 map F1): 8-D 0.819, 16-D 0.579, 32-D 0.516.
- CAE latent + Ward-HC (F3 map F1): 8-D 0.883, 16-D 0.592, 32-D 0.569.
- CAE latent + K-Means (F3 map F1): 8-D 0.761, 16-D 0.514, 32-D 0.487.
- VAE latent + Ward-HC (F3 map F1): 8-D 0.451, 16-D 0.415, 32-D 0.576.
- VAE latent + GMM (F3 map F1): 8-D 0.691, 16-D 0.796, 32-D 0.784.
- Trainings that reached the epoch cap before the early-stopping rule: 0 of 135.

### Autoencoder on the attribute vector (same input as the conventional methods)

- F3 map F1: best cell AE on attributes (8-D) × K-Means = 0.878; best raw-attribute cell K-Means = 0.813. AE-on-attributes cells with the 95 % interval of the paired difference above zero: 2/9, below zero: 0/9.
  - AE 3-D × Ward-HC: 0.643 (Δ -0.041 [-0.687, +0.606], 3/5 seeds higher)
  - AE 5-D × Ward-HC: 0.755 (Δ +0.072 [-0.201, +0.344], 3/5 seeds higher)
  - AE 8-D × Ward-HC: 0.667 (Δ -0.017 [-0.604, +0.570], 3/5 seeds higher)
  - AE 3-D × GMM: 0.668 (Δ -0.029 [-0.478, +0.420], 4/5 seeds higher)
  - AE 5-D × GMM: 0.769 (Δ +0.072 [-0.032, +0.177], 3/5 seeds higher)
  - AE 8-D × GMM: 0.823 (Δ +0.126 [+0.087, +0.165], 5/5 seeds higher)
  - AE 3-D × K-Means: 0.718 (Δ -0.095 [-0.489, +0.299], 3/5 seeds higher)
  - AE 5-D × K-Means: 0.621 (Δ -0.192 [-0.498, +0.115], 2/5 seeds higher)
  - AE 8-D × K-Means: 0.878 (Δ +0.065 [+0.017, +0.113], 5/5 seeds higher)
- Volve oracle F1: best cell PCA of attributes (8-D) × GMM = 0.549; best raw-attribute cell GMM = 0.518. AE-on-attributes cells with the 95 % interval of the paired difference above zero: 1/9, below zero: 0/9.
  - AE 3-D × Ward-HC: 0.514 (Δ +0.009 [-0.060, +0.078], 3/5 seeds higher)
  - AE 5-D × Ward-HC: 0.529 (Δ +0.023 [-0.063, +0.109], 3/5 seeds higher)
  - AE 8-D × Ward-HC: 0.495 (Δ -0.010 [-0.056, +0.035], 1/5 seeds higher)
  - AE 3-D × GMM: 0.510 (Δ -0.008 [-0.063, +0.046], 2/5 seeds higher)
  - AE 5-D × GMM: 0.533 (Δ +0.015 [-0.027, +0.058], 4/5 seeds higher)
  - AE 8-D × GMM: 0.488 (Δ -0.030 [-0.084, +0.025], 1/5 seeds higher)
  - AE 3-D × K-Means: 0.535 (Δ +0.056 [-0.005, +0.116], 4/5 seeds higher)
  - AE 5-D × K-Means: 0.520 (Δ +0.040 [+0.014, +0.067], 5/5 seeds higher)
  - AE 8-D × K-Means: 0.477 (Δ -0.003 [-0.053, +0.047], 3/5 seeds higher)
- F3 reconstruction MSE of the standardised attributes (evaluation voxels): AE 3-D 0.144, AE 5-D 0.044, AE 8-D 0.000, PCA 3-D 0.334, PCA 5-D 0.151, PCA 8-D 0.019.

### DHI-threshold baseline (no clustering)

- F3 map F1, threshold on the DHI score, same volume as hc cluster: 0.786.
- F3 map F1, threshold on the DHI score, mean + 1 s.d.: 0.455.
- F3 map F1, threshold on the DHI score, mean + 2 s.d.: 0.890.
- F3 map F1, threshold on the DHI score, best threshold (uses labels): 0.905.
- F3 map F1, threshold on the DHI score, otsu threshold: 0.320.
- F3 map F1, threshold on the DHI score, top 1/k of voxels: 0.423.
- Best label-free threshold: Envelope, mean + 2 s.d. = 0.907; best clustering method of the main comparison: AE+K-Means = 0.819.

### Results across k (k = 3, 4, 5, 6, 7, 8, 9, 10, all seeds)

- F3 map F1, mean over k = 4–10: CAE × Ward-HC 0.866, CAE × GMM 0.835, AE × Ward-HC 0.778, CAE+K-Means 0.775, AE+K-Means 0.762; Kendall's W of the main-method ranking across k = 0.61.
  - AE × Ward-HC − K-Means: +0.042 [-0.084, +0.168], 2/5 seeds, higher at 2/7 k values (Wilcoxon p = 0.812).
  - AE × Ward-HC − Ward-HC: +0.051 [-0.093, +0.195], 3/5 seeds, higher at 3/7 k values (Wilcoxon p = 0.625).
  - AE × Ward-HC − AE+K-Means: +0.016 [-0.089, +0.121], 2/5 seeds, higher at 2/7 k values (Wilcoxon p = 0.812).
  - AE × Ward-HC − CAE+K-Means: +0.003 [-0.124, +0.129], 2/5 seeds, higher at 2/7 k values (Wilcoxon p = 1).
  - CAE+K-Means − K-Means: +0.039 [-0.078, +0.156], 3/5 seeds, higher at 3/7 k values (Wilcoxon p = 0.625).
- Volve oracle F1, mean over k = 4–10: CAE+K-Means 0.538, FCM 0.533, VAE × Ward-HC 0.525, VAE+GMM 0.524, Ward-HC 0.510; Kendall's W of the main-method ranking across k = 0.61.
  - AE × Ward-HC − K-Means: +0.028 [-0.033, +0.089], 3/5 seeds, higher at 6/7 k values (Wilcoxon p = 0.438).
  - AE × Ward-HC − Ward-HC: -0.011 [-0.075, +0.054], 2/5 seeds, higher at 4/7 k values (Wilcoxon p = 0.625).
  - AE × Ward-HC − AE+K-Means: +0.002 [-0.050, +0.053], 2/5 seeds, higher at 4/7 k values (Wilcoxon p = 0.812).
  - AE × Ward-HC − CAE+K-Means: -0.039 [-0.105, +0.027], 1/5 seeds, higher at 0/7 k values (Wilcoxon p = 0.188).
  - CAE+K-Means − K-Means: +0.067 [+0.050, +0.084], 5/5 seeds, higher at 6/7 k values (Wilcoxon p = 0.0625).

### Per-dataset statistics (primary) and effect sizes

- F3 map F1: Friedman χ² = 25.49, p = 0.00247 (5 seeds as blocks, 10 methods), Kendall's W = 0.57, Nemenyi CD = 6.06.
- Volve oracle F1: Friedman χ² = 28.77, p = 0.000709 (5 seeds as blocks, 10 methods), Kendall's W = 0.64, Nemenyi CD = 6.06.
- Penobscot well contrast: Friedman χ² = 28.97, p = 0.000657 (5 seeds as blocks, 10 methods), Kendall's W = 0.64, Nemenyi CD = 6.06.
  - f3: AE+K-Means − K-Means = +0.006 [-0.111, +0.123], 3/5 seeds, TOST p = 0.179 → inconclusive.
  - f3: CAE+K-Means − K-Means = -0.052 [-0.318, +0.215], 3/5 seeds, TOST p = 0.507 → inconclusive.
  - f3: AE+K-Means − PCA+K-Means = +0.360 [+0.239, +0.481], 5/5 seeds, TOST p = 0.999 → higher.
  - f3: VAE+GMM − GMM = -0.007 [-0.102, +0.089], 1/5 seeds, TOST p = 0.138 → inconclusive.
  - f3: IDEC − CAE+K-Means = -0.083 [-0.179, +0.014], 1/5 seeds, TOST p = 0.8 → inconclusive.
  - f3: median autoencoder − median conventional = +0.083 [-0.213, +0.380], 3/5 seeds, TOST p = 0.615 → inconclusive.
  - volve: AE+K-Means − K-Means = +0.024 [-0.017, +0.066], 4/5 seeds, TOST p = 0.081 → inconclusive.
  - volve: CAE+K-Means − K-Means = +0.065 [+0.045, +0.085], 5/5 seeds, TOST p = 0.95 → higher.
  - volve: AE+K-Means − PCA+K-Means = +0.001 [-0.041, +0.042], 1/5 seeds, TOST p = 0.0152 → equivalent (±0.05).
  - volve: VAE+GMM − GMM = +0.006 [-0.028, +0.039], 3/5 seeds, TOST p = 0.0107 → equivalent (±0.05).
  - volve: IDEC − CAE+K-Means = -0.054 [-0.068, -0.041], 0/5 seeds, TOST p = 0.801 → lower.
  - volve: median autoencoder − median conventional = +0.006 [-0.012, +0.025], 3/5 seeds, TOST p = 0.00133 → equivalent (±0.05).
  - penobscot: AE+K-Means − K-Means = +0.002 [-0.022, +0.027], 1/5 seeds, TOST p = 0.00281 → equivalent (±0.05).
  - penobscot: CAE+K-Means − K-Means = -0.014 [-0.035, +0.007], 1/5 seeds, TOST p = 0.00415 → equivalent (±0.05).
  - penobscot: AE+K-Means − PCA+K-Means = +0.035 [+0.008, +0.062], 5/5 seeds, TOST p = 0.0962 → higher.
  - penobscot: VAE+GMM − GMM = -0.011 [-0.063, +0.040], 1/5 seeds, TOST p = 0.0526 → inconclusive.
  - penobscot: IDEC − CAE+K-Means = +0.019 [-0.022, +0.061], 3/5 seeds, TOST p = 0.0549 → inconclusive.
  - penobscot: median autoencoder − median conventional = -0.016 [-0.022, -0.010], 0/5 seeds, TOST p = 5.25e-05 → lower.

### Volve ablation against the prevalence baseline (wording for the manuscript)

- Only 20 of the 25 combinations exceed the all-HC prevalence baseline (F1 = 0.500), by at most 0.048, which is larger than the seed-to-seed spread of that cell (s.d. 0.001); none separates the HC class.

### F3 scoring variants

- Bright zone outside the interpreted outline: 59 map traces in 1 patches (reference outline: 4823 traces); 59 traces in patches that do not touch the outline.
  - AE+K-Means: map F1 0.819; bright zone unscored 0.823; zone counted HC 0.824; voxel-level F1 0.443; 5% of its false-positive traces in the zone.
  - K-Means: map F1 0.813; bright zone unscored 0.817; zone counted HC 0.819; voxel-level F1 0.408; 3% of its false-positive traces in the zone.
  - CAE+K-Means: map F1 0.761; bright zone unscored 0.762; zone counted HC 0.761; voxel-level F1 0.338; 4% of its false-positive traces in the zone.
  - GMM: map F1 0.697; bright zone unscored 0.700; zone counted HC 0.703; voxel-level F1 0.343; 1% of its false-positive traces in the zone.
  - VAE+GMM: map F1 0.691; bright zone unscored 0.694; zone counted HC 0.696; voxel-level F1 0.382; 2% of its false-positive traces in the zone.
  - Ward-HC: map F1 0.683; bright zone unscored 0.687; zone counted HC 0.689; voxel-level F1 0.333; 3% of its false-positive traces in the zone.

### Volve well robustness

- All-HC baseline F1 0.500 (well bootstrap [0.266, 0.647], 18 wells). Methods whose bootstrap interval of the difference to the baseline lies above zero: none.
  - FCM: oracle F1 0.548; under mis-tie shifts 0.446–0.579; Δ to baseline +0.048 [-0.049, +0.175].
  - CAE+K-Means: oracle F1 0.545; under mis-tie shifts 0.535–0.553; Δ to baseline +0.045 [-0.010, +0.106].
  - VAE+GMM: oracle F1 0.524; under mis-tie shifts 0.502–0.539; Δ to baseline +0.024 [-0.048, +0.124].
  - GMM: oracle F1 0.518; under mis-tie shifts 0.457–0.516; Δ to baseline +0.018 [-0.059, +0.109].

## 3. Tables

**Table10_number_of_clusters.** Data-driven indications of the number of clusters compared with the k used for all methods.

| Dataset   |   k used | Silhouette-optimal k   | Davies–Bouldin-optimal k   | Detection-optimal k   | HDBSCAN (min cluster 150)   | HDBSCAN (min cluster 30)   | DBSCAN at k used: largest cluster   |
|:----------|---------:|:-----------------------|:---------------------------|:----------------------|:----------------------------|:---------------------------|:------------------------------------|
| F3        |        6 | 3 (3–4)                | 4 (3–10)                   | 7.5 (3–10) [map F1]   | 2 clusters, 97% noise       | 2 clusters, 64% noise      | 99%                                 |
| Penobscot |        6 | 3 (3–4)                | 5 (3–10)                   | –                     | 2 clusters, 95% noise       | 2 clusters, 95% noise      | 100%                                |
| Volve     |        6 | 3 (3–4)                | 4 (3–10)                   | 4.5 (3–10) [ARI]      | 2 clusters, 94% noise       | 2 clusters, 94% noise      | 100%                                |

*Optimal k from the k-sensitivity analysis (seed 0): median (range) over methods. HDBSCAN on 15 000 training voxels in the attribute space. DBSCAN largest cluster = share of evaluation voxels in its largest cluster at the k used.*


**Table11a_ablation_F3_f1.** Representation × clustering-algorithm ablation: F3 map F1 (label-free DHI rule) (mean ± s.d.; over seeds).

| Representation    | K-Means        | GMM            | FCM            | Ward-HC           | SOM            |
|:------------------|:---------------|:---------------|:---------------|:------------------|:---------------|
| Attributes (11-D) | 0.813 ± 0.015* | 0.697 ± 0.032* | 0.323 ± 0.000* | 0.683 ± 0.220*    | 0.663 ± 0.154* |
| PCA scores (8-D)  | 0.459 ± 0.007* | 0.487 ± 0.024  | 0.332 ± 0.000  | 0.620 ± 0.063     | 0.533 ± 0.027  |
| AE latent (8-D)   | 0.819 ± 0.099* | 0.790 ± 0.067  | 0.301 ± 0.188  | 0.723 ± 0.169     | 0.700 ± 0.189  |
| CAE latent (8-D)  | 0.761 ± 0.223* | 0.851 ± 0.027  | 0.349 ± 0.001  | **0.883 ± 0.022** | 0.605 ± 0.083  |
| VAE latent (8-D)  | 0.494 ± 0.031  | 0.691 ± 0.073* | 0.168 ± 0.158  | 0.451 ± 0.079     | 0.419 ± 0.055  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*


**Table11b_ablation_Volve_oracle_f1.** Representation × clustering-algorithm ablation: Volve oracle HC F1 (mean ± s.d.; over seeds).

| Representation    | K-Means        | GMM            | FCM                | Ward-HC        | SOM            |
|:------------------|:---------------|:---------------|:-------------------|:---------------|:---------------|
| Attributes (11-D) | 0.480 ± 0.001* | 0.518 ± 0.001* | **0.548 ± 0.001*** | 0.506 ± 0.034* | 0.507 ± 0.018* |
| PCA scores (8-D)  | 0.503 ± 0.001* | 0.534 ± 0.005  | 0.525 ± 0.003      | 0.512 ± 0.031  | 0.497 ± 0.015  |
| AE latent (8-D)   | 0.504 ± 0.034* | 0.499 ± 0.029  | 0.504 ± 0.015      | 0.507 ± 0.047  | 0.506 ± 0.028  |
| CAE latent (8-D)  | 0.545 ± 0.016* | 0.507 ± 0.021  | 0.503 ± 0.026      | 0.508 ± 0.025  | 0.539 ± 0.030  |
| VAE latent (8-D)  | 0.500 ± 0.033  | 0.524 ± 0.027* | 0.513 ± 0.032      | 0.530 ± 0.023  | 0.485 ± 0.041  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold. Prevalence baseline (every voxel labelled HC): F1 = 0.500; 20 of 25 cells exceed it (maximum 0.548), so differences between cells are differences between near-baseline partitions, not detection.*


**Table11c_ablation_stability.** Representation × clustering-algorithm ablation: stability (ARI across seeds), mean over datasets (mean ± s.d.; s.d. over datasets).

| Representation    | K-Means        | GMM            | FCM               | Ward-HC        | SOM            |
|:------------------|:---------------|:---------------|:------------------|:---------------|:---------------|
| Attributes (11-D) | 0.962 ± 0.045* | 0.792 ± 0.205* | 0.934 ± 0.024*    | 0.278 ± 0.030* | 0.296 ± 0.027* |
| PCA scores (8-D)  | 0.967 ± 0.032* | 0.655 ± 0.185  | **0.978 ± 0.006** | 0.240 ± 0.036  | 0.293 ± 0.030  |
| AE latent (8-D)   | 0.333 ± 0.126* | 0.347 ± 0.161  | 0.145 ± 0.069     | 0.182 ± 0.055  | 0.222 ± 0.121  |
| CAE latent (8-D)  | 0.469 ± 0.217* | 0.401 ± 0.214  | 0.381 ± 0.282     | 0.258 ± 0.162  | 0.276 ± 0.133  |
| VAE latent (8-D)  | 0.331 ± 0.105  | 0.400 ± 0.182* | 0.244 ± 0.108     | 0.162 ± 0.060  | 0.173 ± 0.063  |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*


**Table11d_ablation_silhouette.** Representation × clustering-algorithm ablation: silhouette in the common attribute space, mean over datasets (mean ± s.d.; s.d. over datasets).

| Representation    | K-Means            | GMM            | FCM             | Ward-HC        | SOM            |
|:------------------|:-------------------|:---------------|:----------------|:---------------|:---------------|
| Attributes (11-D) | **0.157 ± 0.012*** | 0.108 ± 0.013* | -0.014 ± 0.076* | 0.111 ± 0.002* | 0.110 ± 0.008* |
| PCA scores (8-D)  | 0.014 ± 0.027*     | 0.003 ± 0.021  | -0.024 ± 0.047  | -0.007 ± 0.013 | -0.012 ± 0.015 |
| AE latent (8-D)   | 0.015 ± 0.022*     | 0.013 ± 0.020  | -0.017 ± 0.015  | 0.002 ± 0.016  | -0.003 ± 0.018 |
| CAE latent (8-D)  | 0.021 ± 0.021*     | 0.009 ± 0.025  | 0.006 ± 0.007   | 0.001 ± 0.016  | 0.004 ± 0.019  |
| VAE latent (8-D)  | 0.006 ± 0.026      | 0.011 ± 0.024* | -0.066 ± 0.022  | -0.016 ± 0.017 | -0.011 ± 0.015 |

*Cells marked * are identical to a method of the main comparison. Latent representations are those of the trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no retraining); only the clustering step changes. Best cell in bold.*


**Table11e_ablation_tests.** Ablation statistics per detection dataset and pooled: Friedman tests of the representation effect (blocks = dataset × seed × algorithm) and of the algorithm effect (blocks = dataset × seed × representation), paired Wilcoxon tests of each learned representation against the attribute vector, and the best cell against the best main-comparison cell.

| Test                                          | Factor                                                      |   Blocks |   Levels | Friedman χ²   | p-value   | Nemenyi CD   | Average ranks (1 = best)                                                                                                                                                                                                                                              |
|:----------------------------------------------|:------------------------------------------------------------|---------:|---------:|:--------------|:----------|:-------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| HC detection: F3 map F1                       | Representation                                              |       25 |        5 | 49.02         | 5.77e-10  | 1.22         | CAE latent (8-D) 1.56; AE latent (8-D) 2.36; Attributes (11-D) 2.92; PCA scores (8-D) 3.88; VAE latent (8-D) 4.28                                                                                                                                                     |
| HC detection: F3 map F1                       | Algorithm                                                   |       25 |        5 | 51.87         | 1.47e-10  | 1.22         | Ward-HC 2.24; K-Means 2.44; GMM 2.48; SOM 2.84; FCM 5.00                                                                                                                                                                                                              |
| HC detection: F3 map F1                       | Latent − attributes (Wilcoxon)                              |       25 |        5 | –             | –         | –            | AE latent (8-D): Δ median +0.060 (higher in 18/25), p = 0.182; CAE latent (8-D): Δ median +0.046 (higher in 19/25), p = 0.0957; PCA scores (8-D): Δ median -0.202 (higher in 8/25), p = 0.00103; VAE latent (8-D): Δ median -0.233 (higher in 3/25), p = 6.56e-06     |
| HC detection: F3 map F1                       | Best cell − best main-comparison cell (Wilcoxon over seeds) |        5 |        2 | –             | 0.312     | –            | CAE latent × Ward-HC 0.883 vs AE latent × K-Means 0.819: Δ mean +0.065, higher in 3/5 seeds                                                                                                                                                                           |
| HC detection: Volve oracle F1                 | Representation                                              |       25 |        5 | 3.46          | 0.485     | 1.22         | CAE latent (8-D) 2.64; PCA scores (8-D) 2.80; VAE latent (8-D) 3.04; Attributes (11-D) 3.12; AE latent (8-D) 3.40                                                                                                                                                     |
| HC detection: Volve oracle F1                 | Algorithm                                                   |       25 |        5 | 6.27          | 0.18      | 1.22         | FCM 2.56; GMM 2.60; Ward-HC 3.12; K-Means 3.36; SOM 3.36                                                                                                                                                                                                              |
| HC detection: Volve oracle F1                 | Latent − attributes (Wilcoxon)                              |       25 |        5 | –             | –         | –            | AE latent (8-D): Δ median -0.002 (higher in 11/25), p = 0.325; CAE latent (8-D): Δ median +0.008 (higher in 15/25), p = 0.396; PCA scores (8-D): Δ median +0.018 (higher in 15/25), p = 0.771; VAE latent (8-D): Δ median -0.001 (higher in 12/25), p = 0.916         |
| HC detection, pooled (F3 F1, Volve oracle F1) | Representation                                              |       50 |        5 | 27.52         | 1.56e-05  | 0.86         | CAE latent (8-D) 2.10; AE latent (8-D) 2.88; Attributes (11-D) 3.02; PCA scores (8-D) 3.34; VAE latent (8-D) 3.66                                                                                                                                                     |
| HC detection, pooled (F3 F1, Volve oracle F1) | Algorithm                                                   |       50 |        5 | 18.85         | 0.000842  | 0.86         | GMM 2.54; Ward-HC 2.68; K-Means 2.90; SOM 3.10; FCM 3.78                                                                                                                                                                                                              |
| HC detection, pooled (F3 F1, Volve oracle F1) | Latent − attributes (Wilcoxon)                              |       50 |        5 | –             | –         | –            | AE latent (8-D): Δ median +0.003 (higher in 29/50), p = 0.304; CAE latent (8-D): Δ median +0.025 (higher in 34/50), p = 0.0297; PCA scores (8-D): Δ median -0.016 (higher in 23/50), p = 0.0137; VAE latent (8-D): Δ median -0.032 (higher in 15/50), p = 0.00013     |
| Silhouette (attribute space)                  | Representation                                              |       75 |        5 | 127.71        | 1.2e-26   | 0.70         | Attributes (11-D) 1.36; CAE latent (8-D) 2.83; AE latent (8-D) 3.08; PCA scores (8-D) 3.75; VAE latent (8-D) 3.99                                                                                                                                                     |
| Silhouette (attribute space)                  | Algorithm                                                   |       75 |        5 | 112.48        | 2.15e-23  | 0.70         | K-Means 1.56; GMM 2.48; SOM 3.45; Ward-HC 3.57; FCM 3.93                                                                                                                                                                                                              |
| Silhouette (attribute space)                  | Latent − attributes (Wilcoxon)                              |       75 |        5 | –             | –         | –            | AE latent (8-D): Δ median -0.107 (higher in 8/75), p = 3.19e-11; CAE latent (8-D): Δ median -0.103 (higher in 8/75), p = 2.05e-09; PCA scores (8-D): Δ median -0.119 (higher in 7/75), p = 1.64e-09; VAE latent (8-D): Δ median -0.121 (higher in 4/75), p = 1.33e-13 |
| Stability (ARI across seeds)                  | Representation                                              |       15 |        5 | 36.00         | 2.89e-07  | 1.58         | Attributes (11-D) 1.67; PCA scores (8-D) 1.80; CAE latent (8-D) 3.20; AE latent (8-D) 4.07; VAE latent (8-D) 4.27                                                                                                                                                     |
| Stability (ARI across seeds)                  | Algorithm                                                   |       15 |        5 | 34.40         | 6.17e-07  | 1.58         | K-Means 1.60; GMM 2.07; FCM 3.00; SOM 3.87; Ward-HC 4.47                                                                                                                                                                                                              |
| Stability (ARI across seeds)                  | Latent − attributes (Wilcoxon)                              |       15 |        5 | –             | –         | –            | AE latent (8-D): Δ median -0.471 (higher in 1/15), p = 0.000183; CAE latent (8-D): Δ median -0.339 (higher in 2/15), p = 0.00201; PCA scores (8-D): Δ median -0.001 (higher in 7/15), p = 0.72; VAE latent (8-D): Δ median -0.406 (higher in 0/15), p = 6.1e-05       |

*Stability has one value per dataset and cell, so its blocks omit the seed. With 5 seeds the smallest attainable two-sided Wilcoxon p-value is 0.0625. The pooled detection test mixes F3 and Volve; read it together with the per-dataset rows.*


**Table12_training_convergence.** Training convergence of the autoencoder methods (main comparison, all seeds).

| Dataset   | Method      |   Models | Epochs run, median (range)   | Best epoch, median (range)   |   Epoch cap | Converged before cap   | Final label change (DEC)   |
|:----------|:------------|---------:|:-----------------------------|:-----------------------------|------------:|:-----------------------|:---------------------------|
| F3        | AE+K-Means  |        5 | 128 (110–156)                | 127 (105–146)                |         300 | 5/5                    | –                          |
| F3        | CAE+K-Means |        5 | 141 (108–254)                | 131 (104–250)                |         300 | 5/5                    | –                          |
| F3        | VAE+GMM     |        5 | 111 (97–121)                 | 110 (97–116)                 |         300 | 5/5                    | –                          |
| F3        | IDEC        |        5 | 200 (200–200)                | –                            |         200 | 0/5                    | 0.17%                      |
| Penobscot | AE+K-Means  |        5 | 176 (150–212)                | 166 (147–211)                |         300 | 5/5                    | –                          |
| Penobscot | CAE+K-Means |        5 | 161 (108–241)                | 154 (106–231)                |         300 | 5/5                    | –                          |
| Penobscot | VAE+GMM     |        5 | 134 (112–136)                | 126 (109–136)                |         300 | 5/5                    | –                          |
| Penobscot | IDEC        |        5 | 138 (102–155)                | –                            |         200 | 5/5                    | 0.10%                      |
| Volve     | AE+K-Means  |        5 | 174 (155–191)                | 166 (153–188)                |         300 | 5/5                    | –                          |
| Volve     | CAE+K-Means |        5 | 133 (109–161)                | 128 (99–161)                 |         300 | 5/5                    | –                          |
| Volve     | VAE+GMM     |        5 | 122 (72–132)                 | 112 (67–125)                 |         300 | 5/5                    | –                          |
| Volve     | IDEC        |        5 | 159 (110–200)                | –                            |         200 | 4/5                    | 0.10%                      |

*AE/CAE/VAE stop when the validation loss improves by less than 0.1% (relative) for 10 epochs (cap 300 epochs); the weights of the best validation epoch are restored. IDEC (DEC clustering loss plus reconstruction loss, refining the CAE) stops when fewer than 0.1% of the labels change between epochs (cap 200 epochs).*


**Table13_latent_sensitivity.** Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; training until the early-stopping rule or the epoch cap).

| Method   | Clustering   |   Latent dim | F3 map F1     | Volve oracle F1   | Penobscot contrast   |   Stability (ARI) |   Epochs (median) | Stopped at cap   |
|:---------|:-------------|-------------:|:--------------|:------------------|:---------------------|------------------:|------------------:|:-----------------|
| AE       | K-Means      |            8 | 0.819 ± 0.099 | 0.504 ± 0.034     | -0.016 ± 0.020       |              0.33 |               157 | 0/15             |
| AE       | K-Means      |           16 | 0.579 ± 0.182 | 0.499 ± 0.018     | 0.006 ± 0.026        |              0.2  |               287 | 0/15             |
| AE       | K-Means      |           32 | 0.516 ± 0.037 | 0.493 ± 0.009     | -0.057 ± 0.010       |              0.45 |               208 | 0/15             |
| AE       | Ward-HC      |            8 | 0.723 ± 0.169 | 0.507 ± 0.047     | -0.002 ± 0.023       |              0.18 |               157 | 0/15             |
| AE       | Ward-HC      |           16 | 0.814 ± 0.065 | 0.502 ± 0.010     | -0.011 ± 0.029       |              0.12 |               287 | 0/15             |
| AE       | Ward-HC      |           32 | 0.786 ± 0.074 | 0.528 ± 0.025     | 0.021 ± 0.024        |              0.23 |               208 | 0/15             |
| CAE      | K-Means      |            8 | 0.761 ± 0.223 | 0.545 ± 0.016     | -0.033 ± 0.017       |              0.47 |               141 | 0/15             |
| CAE      | K-Means      |           16 | 0.514 ± 0.097 | 0.511 ± 0.031     | -0.038 ± 0.012       |              0.43 |               235 | 0/15             |
| CAE      | K-Means      |           32 | 0.487 ± 0.060 | 0.457 ± 0.016     | 0.007 ± 0.069        |              0.46 |               168 | 0/15             |
| CAE      | Ward-HC      |            8 | 0.883 ± 0.022 | 0.508 ± 0.025     | 0.005 ± 0.012        |              0.26 |               141 | 0/15             |
| CAE      | Ward-HC      |           16 | 0.592 ± 0.259 | 0.494 ± 0.016     | -0.015 ± 0.006       |              0.19 |               235 | 0/15             |
| CAE      | Ward-HC      |           32 | 0.569 ± 0.194 | 0.465 ± 0.026     | 0.004 ± 0.027        |              0.24 |               168 | 0/15             |
| VAE      | GMM          |            8 | 0.691 ± 0.073 | 0.524 ± 0.027     | -0.021 ± 0.041       |              0.4  |               119 | 0/15             |
| VAE      | GMM          |           16 | 0.796 ± 0.007 | 0.485 ± 0.040     | -0.011 ± 0.009       |              0.3  |               127 | 0/15             |
| VAE      | GMM          |           32 | 0.784 ± 0.005 | 0.487 ± 0.016     | -0.035 ± 0.049       |              0.34 |               125 | 0/15             |
| VAE      | Ward-HC      |            8 | 0.451 ± 0.079 | 0.530 ± 0.023     | -0.001 ± 0.017       |              0.16 |               119 | 0/15             |
| VAE      | Ward-HC      |           16 | 0.415 ± 0.106 | 0.529 ± 0.032     | -0.002 ± 0.022       |              0.14 |               127 | 0/15             |
| VAE      | Ward-HC      |           32 | 0.576 ± 0.165 | 0.516 ± 0.040     | -0.005 ± 0.011       |              0.13 |               125 | 0/15             |

*Latent dimension 8 = the models of the main comparison. Clustering: the method's own head (K-Means for AE/CAE, GMM for VAE) and Ward-HC on the same latent code. Stability = ARI across seeds, mean over datasets. Stopped at cap = trainings (datasets × seeds) that ended at the epoch cap instead of the early-stopping rule (Table 12). Epoch cap 300 for the main models and 1000 for the other latent sizes; training has no learning-rate schedule, so the higher cap leaves runs that stopped earlier unchanged. All 135 trainings ended by the early-stopping rule.*


**Table14_convergence_effect.** Effect of training the autoencoders to convergence: mean over seeds with the previous 60-epoch models → with the converged models (same voxels, seeds, k and evaluation).

| Method      | F3 map F1     | F3 oracle F1   | Volve oracle F1 (earlier well ref.)   | Volve ARI (earlier well ref.)   | Stability (ARI)   | F3 fit time (s)   |
|:------------|:--------------|:---------------|:--------------------------------------|:--------------------------------|:------------------|:------------------|
| AE+K-Means  | 0.720 → 0.819 | 0.720 → 0.819  | 0.591 → 0.590                         | 0.016 → 0.020                   | 0.344 → 0.333     | 62 → 163          |
| CAE+K-Means | 0.605 → 0.761 | 0.611 → 0.761  | 0.621 → 0.621                         | 0.006 → 0.013                   | 0.513 → 0.469     | 341 → 1166        |
| VAE+GMM     | 0.718 → 0.691 | 0.776 → 0.719  | 0.557 → 0.588                         | -0.006 → 0.006                  | 0.397 → 0.400     | 94 → 196          |
| IDEC        | 0.557 → 0.678 | 0.573 → 0.683  | 0.571 → 0.557                         | 0.009 → 0.012                   | 0.485 → 0.412     | 211 → 1837        |

*Previous results are kept in the archive folder named in the configuration (convergence.archive). Volve: the 60-epoch models were scored against an earlier well reference (picks-based well trajectories, 825 voxels) and were not archived, so they cannot be rescored against the current reference (1260 voxels); the Volve columns compare both model versions against that earlier reference (archived as volve_picks/tables_before_survey). Current-reference values: Table 5b and Table 21.*


**Table15_attribute_autoencoder.** Autoencoder on the 11-D attribute vector (same input as the conventional methods): clustering the raw attributes, their PCA scores and the attribute-AE latent code with the same algorithms (mean ± s.d. over seeds).

| Clustering   | Representation               | F3 map F1     | Δ F3 vs attributes           | Volve oracle F1   | Δ Volve vs attributes        | Recon. MSE   |
|:-------------|:-----------------------------|:--------------|:-----------------------------|:------------------|:-----------------------------|:-------------|
| K-Means      | Attributes (11-D)            | 0.813 ± 0.015 | –                            | 0.480 ± 0.001     | –                            | –            |
| K-Means      | PCA of attributes (3-D)      | 0.428 ± 0.002 | -0.384 [-0.402, -0.366], 0/5 | 0.456 ± 0.001     | -0.024 [-0.026, -0.022], 0/5 | 0.294        |
| K-Means      | PCA of attributes (5-D)      | 0.867 ± 0.011 | +0.054 [+0.027, +0.081], 5/5 | 0.478 ± 0.002     | -0.002 [-0.005, +0.001], 2/5 | 0.113        |
| K-Means      | PCA of attributes (8-D)      | 0.824 ± 0.022 | +0.011 [+0.001, +0.021], 5/5 | 0.480 ± 0.001     | +0.000 [-0.001, +0.002], 3/5 | 0.013        |
| K-Means      | AE on attributes (3-D)       | 0.718 ± 0.324 | -0.095 [-0.489, +0.299], 3/5 | 0.535 ± 0.048     | +0.056 [-0.005, +0.116], 4/5 | 0.113        |
| K-Means      | AE on attributes (5-D)       | 0.621 ± 0.243 | -0.192 [-0.498, +0.115], 2/5 | 0.520 ± 0.022     | +0.040 [+0.014, +0.067], 5/5 | 0.028        |
| K-Means      | AE on attributes (8-D)       | 0.878 ± 0.046 | +0.065 [+0.017, +0.113], 5/5 | 0.477 ± 0.040     | -0.003 [-0.053, +0.047], 3/5 | 0.000        |
| K-Means      | AE on waveform windows (8-D) | 0.819 ± 0.099 | –                            | 0.504 ± 0.034     | –                            | –            |
| GMM          | Attributes (11-D)            | 0.697 ± 0.032 | –                            | 0.518 ± 0.001     | –                            | –            |
| GMM          | PCA of attributes (3-D)      | 0.807 ± 0.028 | +0.110 [+0.049, +0.170], 5/5 | 0.546 ± 0.005     | +0.028 [+0.022, +0.035], 5/5 | 0.294        |
| GMM          | PCA of attributes (5-D)      | 0.826 ± 0.001 | +0.129 [+0.090, +0.169], 5/5 | 0.540 ± 0.002     | +0.022 [+0.020, +0.025], 5/5 | 0.113        |
| GMM          | PCA of attributes (8-D)      | 0.657 ± 0.059 | -0.040 [-0.107, +0.027], 2/5 | 0.549 ± 0.003     | +0.031 [+0.027, +0.035], 5/5 | 0.013        |
| GMM          | AE on attributes (3-D)       | 0.668 ± 0.367 | -0.029 [-0.478, +0.420], 4/5 | 0.510 ± 0.044     | -0.008 [-0.063, +0.046], 2/5 | 0.113        |
| GMM          | AE on attributes (5-D)       | 0.769 ± 0.069 | +0.072 [-0.032, +0.177], 3/5 | 0.533 ± 0.035     | +0.015 [-0.027, +0.058], 4/5 | 0.028        |
| GMM          | AE on attributes (8-D)       | 0.823 ± 0.001 | +0.126 [+0.087, +0.165], 5/5 | 0.488 ± 0.043     | -0.030 [-0.084, +0.025], 1/5 | 0.000        |
| GMM          | AE on waveform windows (8-D) | 0.790 ± 0.067 | –                            | 0.499 ± 0.029     | –                            | –            |
| Ward-HC      | Attributes (11-D)            | 0.683 ± 0.220 | –                            | 0.506 ± 0.034     | –                            | –            |
| Ward-HC      | PCA of attributes (3-D)      | 0.497 ± 0.144 | -0.187 [-0.606, +0.233], 1/5 | 0.499 ± 0.035     | -0.007 [-0.065, +0.051], 2/5 | 0.294        |
| Ward-HC      | PCA of attributes (5-D)      | 0.741 ± 0.171 | +0.058 [-0.069, +0.184], 4/5 | 0.486 ± 0.034     | -0.020 [-0.073, +0.033], 2/5 | 0.113        |
| Ward-HC      | PCA of attributes (8-D)      | 0.729 ± 0.138 | +0.046 [-0.220, +0.311], 2/5 | 0.507 ± 0.054     | +0.001 [-0.076, +0.078], 2/5 | 0.013        |
| Ward-HC      | AE on attributes (3-D)       | 0.643 ± 0.368 | -0.041 [-0.687, +0.606], 3/5 | 0.514 ± 0.048     | +0.009 [-0.060, +0.078], 3/5 | 0.113        |
| Ward-HC      | AE on attributes (5-D)       | 0.755 ± 0.179 | +0.072 [-0.201, +0.344], 3/5 | 0.529 ± 0.040     | +0.023 [-0.063, +0.109], 3/5 | 0.028        |
| Ward-HC      | AE on attributes (8-D)       | 0.667 ± 0.312 | -0.017 [-0.604, +0.570], 3/5 | 0.495 ± 0.027     | -0.010 [-0.056, +0.035], 1/5 | 0.000        |
| Ward-HC      | AE on waveform windows (8-D) | 0.723 ± 0.169 | –                            | 0.507 ± 0.047     | –                            | –            |

*Attribute AE: fully connected 11-64-32-d, trained to convergence with the criterion of the window autoencoders. Δ = mean paired difference to the raw attributes with the same algorithm [95 % t interval over seeds], wins / seeds. Recon. MSE = reconstruction error of the standardised attributes on the evaluation voxels. The last row of each block is the waveform-window AE of the main comparison.*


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


**Table18_per_dataset_tests.** Primary analysis per dataset: Friedman test of the detection score over the methods, with the seeds as blocks.

| Dataset              | Metric                  |   Blocks (seeds) |   Methods |   Friedman χ² |   p-value |   Kendall's W |   Nemenyi CD | Best average ranks                           |
|:---------------------|:------------------------|-----------------:|----------:|--------------:|----------:|--------------:|-------------:|:---------------------------------------------|
| F3                   | F3 map F1               |                5 |        10 |         25.49 |  0.00247  |          0.57 |         6.06 | AE+K-Means 3.0; K-Means 3.2; CAE+K-Means 3.6 |
| Volve                | Volve oracle F1         |                5 |        10 |         28.77 |  0.000709 |          0.64 |         6.06 | CAE+K-Means 1.8; FCM 2.0; VAE+GMM 4.0        |
| Penobscot (appendix) | Penobscot well contrast |                5 |        10 |         28.97 |  0.000657 |          0.64 |         6.06 | Ward-HC 1.8; SOM 2.6; FCM 3.2                |

*Seeds of one survey are repeated runs, so the tests describe run-to-run variation on that survey, not generalisation to other surveys. Kendall's W = χ² / (n (k − 1)) is the effect size of the Friedman test. Left out: DBSCAN (degenerate partitions).*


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


**Table1_datasets.** Datasets, regions of interest and reference information.

| Dataset                   | Data                                                         | ROI inline   | ROI crossline   | TWT window (s)   |   dt (ms) | Bin (m)     |   Traces | Train / eval voxels   | Reference                                                                                                            |
|:--------------------------|:-------------------------------------------------------------|:-------------|:----------------|:-----------------|----------:|:------------|---------:|:----------------------|:---------------------------------------------------------------------------------------------------------------------|
| F3 (Dutch North Sea)      | SEG-Y (format code 3)                                        | 100–350      | 850–1250        | 0.36–0.84        |         4 | 25 × 25     |  100,651 | 60,000 / 20,000       | Interpreted bright-spot outline (19301 traces)                                                                       |
| Penobscot (Scotian Shelf) | OpendTect CBVS (int16)                                       | 1120–1380    | 1000–1260       | 1.80–2.80        |         4 | 12.5 × 25   |   68,121 | 60,000 / 20,000       | Wells: L-30 (shows), B-41 (dry)                                                                                      |
| Volve (Central North Sea) | SEG-Y (format code 1), mean of 3 PSDM angle stacks (PP time) | 10010–10260  | 2110–2350       | 2.40–2.90        |         4 | 12.5 × 12.5 |   60,491 | 60,000 / 20,000       | CPI petrophysical classes on 1,260 voxels along 18 well paths (583 non-reservoir, 257 water-bearing, 420 HC-bearing) |

*F3: CC BY-SA 3.0 (dGB Earth Sciences); Penobscot: Nova Scotia Department of Energy / dGB (CC BY-SA 3.0); Volve: Equinor Open Data Licence.*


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


**Table22_volve_checkshots.** Volve: independent check of the time-depth conversion of the well-path reference with checkshot and VSP time-depth pairs (08.VSP_VELOCITY).

| Wellbore    | Time-depth data      |   Levels | TVD vs survey, median / max (m)   | Picks in window: n, |Δ| median / max (ms)   |   CPI samples | |ΔTWT| median / max (ms)   |   Same 4 ms sample |   Other wells' checkshots |Δ| (ms) |   dTWT/dz (ms/m) |
|:------------|:---------------------|---------:|:----------------------------------|:--------------------------------------------|--------------:|:---------------------------|-------------------:|-----------------------------------:|-----------------:|
| 15/9-19A    | VSP listing          |      185 | -0.0 / 0.0                        | 8, 1.3 / 1.7                                |          1965 | 0.6 / 1.4                  |               0.83 |                               16.9 |            0.549 |
| 15/9-19BT2  | VSP listing          |      133 | -0.4 / 2.6                        | 9, 0.7 / 2.0                                |          2897 | 1.5 / 3.4                  |               0.6  |                               25.3 |            0.562 |
| 15/9-F-11T2 | checkshot, optimized |      249 | -1.2 / 2.5                        | 9, 2.2 / 6.2                                |          1932 | 2.3 / 3.1                  |               0.44 |                                2.8 |            0.562 |
| 15/9-F-15A  | checkshot, single    |      188 | -1.0 / 1.3                        | 5, 0.0 / 0.0                                |          7739 | 1.9 / 5.5                  |               0.47 |                                6.6 |            0.5   |

*ΔTWT = program TWT (well picks as time-depth relation in TVDSS, field gradient 0.553 ms/m beyond them) minus checkshot TWT at the same TVDSS, for the classified CPI samples in the analysis window. 'Same 4 ms sample': share of samples that a checkshot-based conversion would put in the same time sample. 'Other wells' checkshots': median |ΔTWT| if the checkshot of another wellbore were used instead (lateral velocity variation). Picks in window: official picks inside the analysis window vs the checkshot of their own wellbore. dTWT/dz: checkshot gradient 2400–3400 m TVDSS; TWT at 3000 m TVDSS differs by 33 ms between the checkshot wells. 15/9-F-15 A lists MD below MSL (converted with its KB for the survey comparison). The 15_9-19 B&BT2 VSP is assigned to 15/9-19 BT2 (depths fit its survey).*


**Table23_avo_input.** Volve: clustering with angle (AVO) information from the near / mid / far PSDM stacks compared with the post-stack input of the main comparison (same voxels, methods and seeds).

| Input                      | Algorithm   |   n | Oracle F1     |   Rule F1 |   ARI (3 classes) | Δ oracle F1 vs reference input [95 % CI]   | Verdict            | Δ vs all-HC, well bootstrap [95 % CI]   |   P(Δ > 0) |
|:---------------------------|:------------|----:|:--------------|----------:|------------------:|:-------------------------------------------|:-------------------|:----------------------------------------|-----------:|
| Post-stack attributes (11) | K-Means     |   5 | 0.480 ± 0.001 |     0.047 |             0.029 | (reference)                                |                    | -0.020 [-0.095, +0.131]                 |       0.52 |
| Post-stack attributes (11) | GMM         |   5 | 0.518 ± 0.001 |     0.081 |             0.027 | (reference)                                |                    | +0.018 [-0.059, +0.109]                 |       0.66 |
| Post-stack attributes (11) | Ward-HC     |   5 | 0.506 ± 0.034 |     0.051 |             0.029 | (reference)                                |                    | +0.006 [-0.061, +0.121]                 |       0.67 |
| Post-stack + AVO (15)      | K-Means     |   5 | 0.544 ± 0.000 |     0.008 |             0.022 | +0.064 [+0.063, +0.066]                    | higher             | +0.044 [-0.032, +0.155]                 |       0.87 |
| Post-stack + AVO (15)      | GMM         |   5 | 0.485 ± 0.026 |     0.031 |             0.024 | -0.033 [-0.065, -0.001]                    | lower              | -0.015 [-0.073, +0.114]                 |       0.59 |
| Post-stack + AVO (15)      | Ward-HC     |   5 | 0.556 ± 0.021 |     0.005 |             0.018 | +0.051 [+0.009, +0.093]                    | higher             | +0.056 [-0.003, +0.131]                 |       0.97 |
| AVO only (4)               | K-Means     |   5 | 0.578 ± 0.000 |     0.004 |             0.004 | +0.099 [+0.098, +0.100]                    | higher             | +0.078 [+0.026, +0.134]                 |       1    |
| AVO only (4)               | GMM         |   5 | 0.550 ± 0.001 |     0.016 |             0.01  | +0.032 [+0.031, +0.033]                    | higher             | +0.050 [-0.037, +0.155]                 |       0.84 |
| AVO only (4)               | Ward-HC     |   5 | 0.562 ± 0.010 |     0.004 |            -0     | +0.057 [+0.005, +0.108]                    | higher             | +0.062 [+0.015, +0.118]                 |       1    |
| AE on post-stack + AVO     | K-Means     |   5 | 0.548 ± 0.021 |     0.02  |             0.023 | +0.068 [+0.042, +0.095]                    | higher             | +0.048 [-0.019, +0.140]                 |       0.92 |
| AE on post-stack + AVO     | GMM         |   5 | 0.528 ± 0.019 |     0.061 |             0.016 | +0.011 [-0.012, +0.033]                    | equivalent (±0.05) | +0.028 [-0.031, +0.099]                 |       0.82 |
| AE on post-stack + AVO     | Ward-HC     |   5 | 0.529 ± 0.019 |     0.007 |             0.023 | +0.024 [-0.029, +0.076]                    | inconclusive       | +0.029 [-0.022, +0.135]                 |       0.89 |
| Post-stack windows         | AE+K-Means  |   5 | 0.504 ± 0.034 |     0.071 |             0.01  | (reference)                                |                    | +0.004 [-0.052, +0.099]                 |       0.66 |
| Post-stack windows         | CAE+K-Means |   5 | 0.545 ± 0.016 |     0.024 |             0     | (reference)                                |                    | +0.045 [-0.010, +0.106]                 |       0.94 |
| Angle-stack windows        | AE+K-Means  |   5 | 0.505 ± 0.010 |     0.066 |            -0.016 | +0.002 [-0.033, +0.036]                    | equivalent (±0.05) | +0.005 [-0.044, +0.084]                 |       0.65 |
| Angle-stack windows        | CAE+K-Means |   5 | 0.512 ± 0.013 |     0.047 |            -0.024 | -0.033 [-0.068, +0.002]                    | inconclusive       | +0.012 [-0.036, +0.096]                 |       0.75 |

*AVO attributes: two-term Shuey fit R(θ) = A + B sin²θ over the three stacks (near 3–17.67°, mid 17.67–32.34°, far 32.34–47°; stacks normalised with the common RMS), intercept A, gradient B, A·B and envelope(far) − envelope(near). Reference input for Δ: post-stack attributes (point inputs) or the post-stack windows of the main comparison (window autoencoders); paired over seeds, t interval; verdict with the equivalence margin ±0.05. The seed interval ignores that the voxels of one well are dependent (deterministic algorithms give near-zero widths); the well-bootstrap columns resample the wells as in Table 21 (same replicates). All-HC prevalence baseline 0.500.*


**Table23b_avo_attribute_threshold.** Volve: HC F1 of single-attribute thresholds on the well-path voxels (threshold chosen on the labels, an upper bound like the oracle F1).

| Attribute              | Best threshold rule   | Flagged voxels   |    F1 |   Δ vs all-HC baseline |
|:-----------------------|:----------------------|:-----------------|------:|-----------------------:|
| AVO intercept A        | <= 0.831              | 78 %             | 0.56  |                  0.06  |
| AVO gradient B         | >= -4.71              | 92 %             | 0.524 |                  0.024 |
| A·B                    | >= -3.88              | 64 %             | 0.587 |                  0.087 |
| Envelope far − near    | >= -1.66              | 76 %             | 0.559 |                  0.059 |
| dhi_score (post-stack) | <= 0.484              | 74 %             | 0.564 |                  0.064 |

*Thresholds: quantiles 1–99 % of the attribute on the well path, both signs. AVO attributes: AVO intercept A, AVO gradient B, A·B, Envelope far − near; DHI score: the post-stack rule of the main comparison (mean of standardised envelope and sweetness).*


**Table2_attributes.** Seismic attributes used as clustering features.

| Attribute                     | Definition                        | Hydrocarbon relevance                                    | Reference                          | Log-transformed   | Window channel   |
|:------------------------------|:----------------------------------|:---------------------------------------------------------|:-----------------------------------|:------------------|:-----------------|
| Amplitude                     | x(t) / RMS(ROI)                   | Polarity and amplitude of reflections (bright/dim spots) | Brown (2011)                       | no                | yes              |
| Instantaneous amplitude       | A(t) = |x(t) + iH[x](t)|          | Reflection strength; bright-spot DHI                     | Taner et al. (1979)                | yes               | yes              |
| Cosine of instantaneous phase | cos φ(t)                          | Reflector continuity; flat spots and terminations        | Taner et al. (1979)                | no                | no               |
| Instantaneous frequency       | f(t) = (1/2π) dφ/dt (A²-weighted) | Low-frequency shadows beneath gas                        | Barnes (1993); Taner et al. (1979) | no                | yes              |
| Instantaneous bandwidth       | |d ln A/dt| / 2π                  | Absorption / attenuation                                 | Barnes (1993)                      | yes               | no               |
| RMS amplitude                 | √(mean x² over window)            | Windowed amplitude anomaly                               | Chopra & Marfurt (2007)            | yes               | no               |
| Sweetness                     | A(t) / √f(t)                      | Sand-prone, gas-charged intervals                        | Hart (2008)                        | yes               | no               |
| Relative acoustic impedance   | ∫x dt (low-cut)                   | Impedance contrast; lithology/fluid                      | Latimer et al. (2000)              | no                | no               |
| Spectral magnitude (low)      | |x ⊛ g(f_low)|                    | Low-frequency energy anomalies                           | Castagna et al. (2003)             | yes               | no               |
| Spectral magnitude (high)     | |x ⊛ g(f_high)|                   | High-frequency energy loss below gas                     | Castagna et al. (2003)             | yes               | no               |
| Low/high spectral ratio       | ln(A_low / A_high)                | Frequency-dependent attenuation (gas)                    | Castagna et al. (2003)             | no                | no               |

**Table3_methods.** Clustering methods and hyper-parameters (k = 6 for all methods; seeds = [0, 1, 2, 3, 4]).

| Family       | Method      | Input            | Hyper-parameters                                                                                                                                                                                | Learned parameters (median)    | Stored samples (k-NN extension)   |
|:-------------|:------------|:-----------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------|:----------------------------------|
| Conventional | K-Means     | attribute vector | n_init=10                                                                                                                                                                                       | 66                             | –                                 |
| Conventional | GMM         | attribute vector | covariance_type=full, n_init=3, max_fit=60000                                                                                                                                                   | 798                            | –                                 |
| Conventional | FCM         | attribute vector | m=2.0, max_iter=200, tol=1e-05, max_fit=30000                                                                                                                                                   | 66                             | –                                 |
| Conventional | SOM         | attribute vector | grid=[10, 10], epochs=25, sigma0=5.0, sigma_end=0.7, max_fit=60000                                                                                                                              | 1,100                          | –                                 |
| Conventional | Ward-HC     | attribute vector | linkage=ward, max_fit=8000, knn=15                                                                                                                                                              | – (partition of the subsample) | 8,000 × 11 = 88,000               |
| Conventional | DBSCAN      | attribute vector | max_fit=10000, graph_neighbors=150, n_eps=30, eps_quantiles=[0.02, 0.995], knn=15                                                                                                               | – (partition of the subsample) | 10,000 × 11 = 110,000             |
| Conventional | PCA+K-Means | waveform window  | n_components=8, n_init=10                                                                                                                                                                       | 648                            | –                                 |
| Autoencoder  | AE+K-Means  | waveform window  | latent_dim=8, hidden=[128, 64], epochs=300, batch_size=512, lr=0.001, min_rel_delta=0.001                                                                                                       | 37,075                         | –                                 |
| Autoencoder  | CAE+K-Means | waveform window  | latent_dim=8, channels=[32, 64], epochs=300, batch_size=512, lr=0.001, min_rel_delta=0.001                                                                                                      | 31,307                         | –                                 |
| Autoencoder  | VAE+GMM     | waveform window  | latent_dim=8, hidden=[128, 64], beta=0.5, kl_warmup_epochs=10, epochs=300, batch_size=512, lr=0.001, min_rel_delta=0.001                                                                        | 37,595                         | –                                 |
| Autoencoder  | IDEC        | waveform window  | init_from=cae_kmeans, latent_dim=8, channels=[32, 64], epochs=300, batch_size=512, lr=0.001, min_rel_delta=0.001, alpha=1.0, gamma=0.1, lr_dec=0.0005, max_epochs_dec=200, tol=0.001, n_init=20 | 31,307                         | –                                 |

*Learned parameters: weights, centroids, covariances or prototypes of the fitted model. Ward-HC and DBSCAN cluster a subsample and label the other voxels by a k-NN vote over it; the stored subsample (voxels × attributes) is listed separately because it is data kept for prediction, not learned parameters. IDEC = DEC clustering loss plus reconstruction loss (Guo et al., 2017); its convolutional form is the DCEC used for seismic facies by Duan et al. (2019).*


**Table4_internal_validity.** Internal cluster validity (mean ± s.d. over seeds). 'attr.' = common standardized attribute space; 'own' = each method's clustered representation.

| Dataset   | Method      | Silhouette (attr.)   | Silhouette (own)   | Calinski–Harabasz   | Davies–Bouldin    | Size entropy      |
|:----------|:------------|:---------------------|:-------------------|:--------------------|:------------------|:------------------|
| F3        | K-Means     | 0.143 ± 0.001        | 0.143 ± 0.001      | **3116.1 ± 1.5**    | 1.699 ± 0.014     | 0.944 ± 0.004     |
| F3        | GMM         | 0.094 ± 0.005        | 0.094 ± 0.005      | 2281.4 ± 54.1       | 1.978 ± 0.005     | **0.968 ± 0.001** |
| F3        | FCM         | -0.075 ± 0.046       | -0.075 ± 0.046     | 1311.4 ± 147.2      | 5.372 ± 0.458     | 0.621 ± 0.014     |
| F3        | SOM         | 0.102 ± 0.010        | 0.102 ± 0.010      | 2464.4 ± 77.1       | 1.884 ± 0.111     | 0.943 ± 0.037     |
| F3        | Ward-HC     | 0.111 ± 0.013        | 0.111 ± 0.013      | 2427.3 ± 44.9       | 1.905 ± 0.097     | 0.913 ± 0.041     |
| F3        | DBSCAN      | **0.323 ± 0.147**    | 0.323 ± 0.147      | 212.9 ± 59.6        | **0.989 ± 0.082** | 0.025 ± 0.005     |
| F3        | PCA+K-Means | -0.015 ± 0.001       | 0.100 ± 0.001      | 661.1 ± 2.7         | 11.502 ± 1.323    | 0.966 ± 0.001     |
| F3        | AE+K-Means  | -0.009 ± 0.011       | 0.099 ± 0.013      | 513.0 ± 88.8        | 8.794 ± 0.545     | 0.898 ± 0.023     |
| F3        | CAE+K-Means | 0.005 ± 0.006        | 0.151 ± 0.024      | 579.3 ± 44.0        | 8.421 ± 2.461     | 0.836 ± 0.059     |
| F3        | VAE+GMM     | -0.008 ± 0.005       | 0.061 ± 0.006      | 551.7 ± 97.4        | 6.279 ± 1.942     | 0.839 ± 0.050     |
| F3        | IDEC        | -0.017 ± 0.003       | **0.780 ± 0.036**  | 546.0 ± 41.2        | 10.281 ± 2.196    | 0.953 ± 0.009     |
| Penobscot | K-Means     | 0.161 ± 0.001        | 0.161 ± 0.001      | **3827.2 ± 0.2**    | 1.647 ± 0.001     | 0.990 ± 0.000     |
| Penobscot | GMM         | 0.113 ± 0.003        | 0.113 ± 0.003      | 2942.0 ± 17.6       | 1.864 ± 0.056     | 0.984 ± 0.005     |
| Penobscot | FCM         | -0.039 ± 0.077       | -0.039 ± 0.077     | 2049.5 ± 465.7      | 2.423 ± 0.303     | 0.607 ± 0.008     |
| Penobscot | SOM         | 0.112 ± 0.016        | 0.112 ± 0.016      | 3019.6 ± 125.2      | 1.747 ± 0.033     | 0.959 ± 0.019     |
| Penobscot | Ward-HC     | 0.109 ± 0.011        | 0.109 ± 0.011      | 2932.3 ± 100.2      | 1.819 ± 0.099     | 0.966 ± 0.013     |
| Penobscot | DBSCAN      | **0.239 ± 0.061**    | 0.239 ± 0.061      | 33.6 ± 25.1         | **0.845 ± 0.175** | 0.005 ± 0.004     |
| Penobscot | PCA+K-Means | 0.018 ± 0.001        | 0.148 ± 0.002      | 1340.7 ± 1.5        | 2.735 ± 0.015     | 0.944 ± 0.000     |
| Penobscot | AE+K-Means  | 0.019 ± 0.004        | 0.133 ± 0.009      | 1138.1 ± 75.4       | 3.821 ± 0.757     | 0.992 ± 0.005     |
| Penobscot | CAE+K-Means | 0.014 ± 0.015        | 0.143 ± 0.012      | 1166.4 ± 244.7      | 3.651 ± 0.583     | 0.978 ± 0.014     |
| Penobscot | VAE+GMM     | 0.004 ± 0.008        | 0.076 ± 0.006      | 1012.5 ± 176.0      | 3.861 ± 0.440     | 0.988 ± 0.010     |
| Penobscot | IDEC        | 0.015 ± 0.016        | **0.872 ± 0.020**  | 1154.7 ± 244.4      | 4.129 ± 0.788     | **0.997 ± 0.002** |
| Volve     | K-Means     | **0.166 ± 0.001**    | 0.166 ± 0.001      | **3967.0 ± 0.2**    | 1.538 ± 0.000     | **0.997 ± 0.000** |
| Volve     | GMM         | 0.119 ± 0.001        | 0.119 ± 0.001      | 3050.1 ± 0.3        | 1.847 ± 0.000     | 0.990 ± 0.000     |
| Volve     | FCM         | 0.071 ± 0.008        | 0.071 ± 0.008      | 2702.5 ± 310.8      | 2.720 ± 0.242     | 0.797 ± 0.033     |
| Volve     | SOM         | 0.116 ± 0.012        | 0.116 ± 0.012      | 3088.8 ± 108.6      | 1.800 ± 0.063     | 0.974 ± 0.012     |
| Volve     | Ward-HC     | 0.113 ± 0.007        | 0.113 ± 0.007      | 3075.7 ± 130.6      | 1.765 ± 0.087     | 0.964 ± 0.015     |
| Volve     | DBSCAN      | 0.129 ± 0.100        | 0.129 ± 0.100      | 12.3 ± 7.2          | **0.806 ± 0.074** | 0.003 ± 0.003     |
| Volve     | PCA+K-Means | 0.038 ± 0.002        | 0.151 ± 0.001      | 1643.5 ± 2.8        | 3.338 ± 0.013     | 0.977 ± 0.000     |
| Volve     | AE+K-Means  | 0.035 ± 0.005        | 0.159 ± 0.006      | 1414.3 ± 75.4       | 4.342 ± 1.386     | 0.963 ± 0.010     |
| Volve     | CAE+K-Means | 0.045 ± 0.004        | 0.216 ± 0.021      | 1452.9 ± 101.0      | 4.091 ± 0.747     | 0.899 ± 0.006     |
| Volve     | VAE+GMM     | 0.038 ± 0.003        | 0.100 ± 0.003      | 1448.5 ± 41.7       | 3.879 ± 0.536     | 0.942 ± 0.008     |
| Volve     | IDEC        | 0.039 ± 0.005        | **0.866 ± 0.002**  | 1435.6 ± 79.6       | 4.461 ± 0.272     | 0.978 ± 0.005     |

*Best value per dataset in bold.*


**Table5a_F3_bright_spot.** F3: map-level detection of the interpreted shallow-gas bright spot by the HC-candidate cluster (mean ± s.d. over seeds).

| Family       | Method      | Precision         | Recall            | F1                | IoU               | MCC               | Oracle F1         | HC volume frac.   |
|:-------------|:------------|:------------------|:------------------|:------------------|:------------------|:------------------|:------------------|:------------------|
| Conventional | K-Means     | 0.693 ± 0.023     | 0.983 ± 0.003     | 0.813 ± 0.015     | 0.684 ± 0.021     | 0.778 ± 0.016     | 0.813 ± 0.015     | 0.035 ± 0.004     |
| Conventional | GMM         | 0.539 ± 0.041     | 0.990 ± 0.004     | 0.697 ± 0.032     | 0.536 ± 0.039     | 0.650 ± 0.035     | 0.697 ± 0.032     | 0.078 ± 0.004     |
| Conventional | FCM         | 0.193 ± 0.000     | **1.000 ± 0.000** | 0.323 ± 0.000     | 0.193 ± 0.000     | 0.053 ± 0.002     | 0.323 ± 0.000     | 0.453 ± 0.004     |
| Conventional | SOM         | 0.517 ± 0.181     | 0.988 ± 0.008     | 0.663 ± 0.154     | 0.512 ± 0.176     | 0.607 ± 0.178     | 0.663 ± 0.154     | 0.082 ± 0.046     |
| Conventional | Ward-HC     | 0.572 ± 0.267     | 0.966 ± 0.026     | 0.683 ± 0.220     | 0.552 ± 0.248     | 0.621 ± 0.260     | 0.710 ± 0.195     | 0.075 ± 0.049     |
| Conventional | DBSCAN      | **0.977 ± 0.016** | 0.464 ± 0.261     | 0.589 ± 0.264     | 0.455 ± 0.252     | 0.609 ± 0.211     | 0.694 ± 0.212     | 0.003 ± 0.001     |
| Conventional | PCA+K-Means | 0.298 ± 0.006     | 0.994 ± 0.001     | 0.459 ± 0.007     | 0.298 ± 0.006     | 0.362 ± 0.010     | 0.469 ± 0.002     | 0.104 ± 0.004     |
| Autoencoder  | AE+K-Means  | 0.744 ± 0.143     | 0.929 ± 0.064     | **0.819 ± 0.099** | **0.702 ± 0.137** | **0.781 ± 0.114** | **0.819 ± 0.099** | 0.038 ± 0.035     |
| Autoencoder  | CAE+K-Means | 0.706 ± 0.325     | 0.939 ± 0.047     | 0.761 ± 0.223     | 0.654 ± 0.279     | 0.719 ± 0.256     | 0.761 ± 0.223     | 0.061 ± 0.064     |
| Autoencoder  | VAE+GMM     | 0.542 ± 0.099     | 0.967 ± 0.014     | 0.691 ± 0.073     | 0.532 ± 0.092     | 0.638 ± 0.082     | 0.719 ± 0.061     | 0.046 ± 0.011     |
| Autoencoder  | IDEC        | 0.535 ± 0.169     | 0.979 ± 0.008     | 0.678 ± 0.147     | 0.528 ± 0.164     | 0.623 ± 0.169     | 0.683 ± 0.141     | 0.096 ± 0.039     |

*Oracle F1 = best single cluster chosen with the reference (upper bound, not label-free).*


**Table5b_Volve_petrophysical.** Volve 3D: agreement with the CPI petrophysical classes of 1,260 voxels along 18 well paths (mean ± s.d. over seeds).

| Family       | Method      | ARI               | NMI               | V-measure         | HC F1 (DHI rule)   | MCC                | Oracle HC F1      |
|:-------------|:------------|:------------------|:------------------|:------------------|:-------------------|:-------------------|:------------------|
| Conventional | K-Means     | 0.029 ± 0.000     | **0.053 ± 0.000** | **0.053 ± 0.000** | 0.047 ± 0.002      | -0.159 ± 0.002     | 0.480 ± 0.001     |
| Conventional | GMM         | 0.027 ± 0.000     | 0.047 ± 0.000     | 0.047 ± 0.000     | **0.081 ± 0.000**  | -0.111 ± 0.000     | 0.518 ± 0.001     |
| Conventional | FCM         | **0.039 ± 0.003** | 0.046 ± 0.001     | 0.046 ± 0.001     | 0.006 ± 0.009      | **-0.074 ± 0.065** | **0.548 ± 0.001** |
| Conventional | SOM         | 0.027 ± 0.009     | 0.047 ± 0.004     | 0.047 ± 0.004     | 0.038 ± 0.013      | -0.160 ± 0.020     | 0.507 ± 0.018     |
| Conventional | Ward-HC     | 0.029 ± 0.009     | 0.048 ± 0.009     | 0.048 ± 0.009     | 0.051 ± 0.032      | -0.167 ± 0.022     | 0.506 ± 0.034     |
| Conventional | DBSCAN      | -0.000 ± 0.001    | 0.001 ± 0.001     | 0.001 ± 0.001     | 0.500 ± 0.000      | 0.006 ± 0.009      | 0.500 ± 0.000     |
| Conventional | PCA+K-Means | 0.020 ± 0.000     | 0.042 ± 0.000     | 0.042 ± 0.000     | 0.068 ± 0.002      | -0.136 ± 0.001     | 0.503 ± 0.001     |
| Autoencoder  | AE+K-Means  | 0.010 ± 0.007     | 0.033 ± 0.007     | 0.033 ± 0.007     | 0.071 ± 0.017      | -0.124 ± 0.009     | 0.504 ± 0.034     |
| Autoencoder  | CAE+K-Means | 0.000 ± 0.003     | 0.046 ± 0.006     | 0.046 ± 0.006     | 0.024 ± 0.022      | -0.123 ± 0.009     | 0.545 ± 0.016     |
| Autoencoder  | VAE+GMM     | 0.003 ± 0.007     | 0.035 ± 0.009     | 0.035 ± 0.009     | 0.064 ± 0.015      | -0.125 ± 0.023     | 0.524 ± 0.027     |
| Autoencoder  | IDEC        | 0.006 ± 0.004     | 0.033 ± 0.004     | 0.033 ± 0.004     | 0.050 ± 0.010      | -0.114 ± 0.008     | 0.490 ± 0.020     |

*Classes from the operator's CPI: non-reservoir if VSH > 0.5 or PHIF < 0.08; otherwise HC-bearing if SW < 0.6, else water-bearing (non-reservoir: 583, water-bearing reservoir: 257, HC-bearing reservoir: 420). Oracle HC F1 = best single cluster or pair chosen with the labels (upper bound, not label-free). Prevalence baseline (every voxel labelled HC): F1 = 0.500. DBSCAN: degenerate partition (HC-candidate cluster ≥ 95% of the voxels); its scores reflect class prevalence, not detection, and it is not marked as best.*


**Table6_stability_runtime.** Run-to-run stability (pairwise ARI between seeds on identical evaluation voxels) and CPU run time.

| Dataset   | Method      | Stability ARI     | Fit time (s)   | Predict (s / 10⁵ voxels)   |
|:----------|:------------|:------------------|:---------------|:---------------------------|
| F3        | K-Means     | 0.910 ± 0.042     | 2.0 ± 1.3      | 0.08 ± 0.02                |
| F3        | GMM         | 0.790 ± 0.232     | 12.7 ± 1.7     | 0.19 ± 0.02                |
| F3        | FCM         | **0.961 ± 0.013** | 10.9 ± 1.4     | 0.15 ± 0.01                |
| F3        | SOM         | 0.324 ± 0.046     | 3.6 ± 0.3      | 0.14 ± 0.01                |
| F3        | Ward-HC     | 0.299 ± 0.031     | 3.4 ± 0.2      | 9.99 ± 0.72                |
| F3        | DBSCAN      | 0.693 ± 0.074     | 87.2 ± 1.5     | 11.84 ± 1.04               |
| F3        | PCA+K-Means | 0.930 ± 0.045     | 0.9 ± 0.1      | 0.18 ± 0.01                |
| F3        | AE+K-Means  | 0.236 ± 0.055     | 162.8 ± 26.6   | 0.56 ± 0.17                |
| F3        | CAE+K-Means | 0.529 ± 0.094     | 1165.8 ± 290.2 | 1.74 ± 0.68                |
| F3        | VAE+GMM     | 0.377 ± 0.045     | 196.1 ± 17.3   | 0.55 ± 0.10                |
| F3        | IDEC        | 0.435 ± 0.102     | 1837.0 ± 332.5 | 1.84 ± 0.74                |
| Penobscot | K-Means     | **0.986 ± 0.006** | 1.3 ± 0.3      | 0.06 ± 0.01                |
| Penobscot | GMM         | 0.588 ± 0.205     | 11.8 ± 2.1     | 0.18 ± 0.02                |
| Penobscot | FCM         | 0.928 ± 0.031     | 12.0 ± 1.0     | 0.17 ± 0.01                |
| Penobscot | SOM         | 0.270 ± 0.030     | 4.1 ± 0.2      | 0.15 ± 0.02                |
| Penobscot | Ward-HC     | 0.244 ± 0.034     | 3.7 ± 0.2      | 9.95 ± 1.47                |
| Penobscot | DBSCAN      | 0.054 ± 0.097     | 87.8 ± 1.6     | 10.66 ± 0.40               |
| Penobscot | PCA+K-Means | 0.985 ± 0.007     | 0.9 ± 0.2      | 0.20 ± 0.01                |
| Penobscot | AE+K-Means  | 0.288 ± 0.059     | 220.3 ± 28.3   | 0.59 ± 0.15                |
| Penobscot | CAE+K-Means | 0.229 ± 0.065     | 1113.3 ± 412.2 | 1.40 ± 0.30                |
| Penobscot | VAE+GMM     | 0.229 ± 0.069     | 214.5 ± 24.4   | 0.69 ± 0.17                |
| Penobscot | IDEC        | 0.205 ± 0.084     | 1051.8 ± 206.5 | 1.52 ± 0.27                |
| Volve     | K-Means     | 0.989 ± 0.003     | 1.1 ± 0.6      | 0.06 ± 0.01                |
| Volve     | GMM         | **0.998 ± 0.001** | 11.4 ± 2.3     | 0.12 ± 0.01                |
| Volve     | FCM         | 0.914 ± 0.024     | 6.4 ± 1.3      | 0.11 ± 0.04                |
| Volve     | SOM         | 0.294 ± 0.017     | 2.4 ± 0.7      | 0.10 ± 0.04                |
| Volve     | Ward-HC     | 0.292 ± 0.035     | 2.0 ± 0.9      | 4.54 ± 1.76                |
| Volve     | DBSCAN      | 0.023 ± 0.069     | 86.2 ± 1.1     | 9.05 ± 0.48                |
| Volve     | PCA+K-Means | 0.986 ± 0.008     | 0.6 ± 0.1      | 0.19 ± 0.02                |
| Volve     | AE+K-Means  | 0.476 ± 0.036     | 236.3 ± 54.7   | 0.54 ± 0.20                |
| Volve     | CAE+K-Means | 0.650 ± 0.058     | 837.7 ± 271.3  | 1.21 ± 0.36                |
| Volve     | VAE+GMM     | 0.592 ± 0.055     | 190.1 ± 40.7   | 0.67 ± 0.28                |
| Volve     | IDEC        | 0.596 ± 0.055     | 1309.5 ± 416.4 | 1.59 ± 0.78                |

**Table7a_statistical_tests.** Pooled tests over datasets (supplementary): Friedman test with Nemenyi post-hoc, and paired Wilcoxon test of best autoencoder vs best conventional method per block.

| Test                                  |   Blocks (dataset × seed) |   Methods |   Friedman χ² |   p-value |   Nemenyi CD (α=0.05) |   Best-AE vs best-conventional (Wilcoxon p) |   Median difference (AE − conv.) |
|:--------------------------------------|--------------------------:|----------:|--------------:|----------:|----------------------:|--------------------------------------------:|---------------------------------:|
| Silhouette (attribute space)          |                        15 |        10 |        107.8  |  4.12e-19 |                  3.5  |                                     6.1e-05 |                           -0.136 |
| HC detection (F3 F1, Volve oracle F1) |                        10 |        10 |         16.1  |  0.0648   |                  4.28 |                                     0.0645  |                            0.019 |
| Silhouette (own representation)       |                        15 |        10 |        118.99 |  2.16e-21 |                  3.5  |                                     6.1e-05 |                            0.697 |

*Blocks are dataset × seed; seeds of one survey are repeated runs, not independent surveys, and the detection test pools two different metrics, so these p-values overstate the evidence. The per-dataset analysis (Table 18) and the effect sizes (Table 19) are the primary results. Left out of the rankings: DBSCAN (degenerate partitions).*


**Table7b_average_ranks.** Average Friedman ranks (1 = best).

| Test                                  | Method      |   Average rank |
|:--------------------------------------|:------------|---------------:|
| Silhouette (attribute space)          | K-Means     |           1    |
| Silhouette (attribute space)          | SOM         |           2.67 |
| Silhouette (attribute space)          | Ward-HC     |           3.07 |
| Silhouette (attribute space)          | GMM         |           3.27 |
| Silhouette (attribute space)          | CAE+K-Means |           6.07 |
| Silhouette (attribute space)          | AE+K-Means  |           7.4  |
| Silhouette (attribute space)          | PCA+K-Means |           7.73 |
| Silhouette (attribute space)          | VAE+GMM     |           7.87 |
| Silhouette (attribute space)          | IDEC        |           7.93 |
| Silhouette (attribute space)          | FCM         |           8    |
| HC detection (F3 F1, Volve oracle F1) | CAE+K-Means |           2.7  |
| HC detection (F3 F1, Volve oracle F1) | VAE+GMM     |           4.8  |
| HC detection (F3 F1, Volve oracle F1) | GMM         |           4.9  |
| HC detection (F3 F1, Volve oracle F1) | AE+K-Means  |           5.1  |
| HC detection (F3 F1, Volve oracle F1) | Ward-HC     |           5.6  |
| HC detection (F3 F1, Volve oracle F1) | SOM         |           5.6  |
| HC detection (F3 F1, Volve oracle F1) | FCM         |           6    |
| HC detection (F3 F1, Volve oracle F1) | K-Means     |           6.3  |
| HC detection (F3 F1, Volve oracle F1) | IDEC        |           6.5  |
| HC detection (F3 F1, Volve oracle F1) | PCA+K-Means |           7.5  |
| Silhouette (own representation)       | IDEC        |           1    |
| Silhouette (own representation)       | K-Means     |           2.6  |
| Silhouette (own representation)       | CAE+K-Means |           2.87 |
| Silhouette (own representation)       | PCA+K-Means |           4.8  |
| Silhouette (own representation)       | AE+K-Means  |           4.87 |
| Silhouette (own representation)       | SOM         |           6.27 |
| Silhouette (own representation)       | Ward-HC     |           6.53 |
| Silhouette (own representation)       | GMM         |           7.13 |
| Silhouette (own representation)       | VAE+GMM     |           9    |
| Silhouette (own representation)       | FCM         |           9.93 |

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

**Table8b_noise_F3_oracle_f1.** F3: oracle map F1 (best cluster) versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.820     | 0.808     | 0.690     | 0.459     | 0.453     |
| GMM         | 0.699     | 0.689     | 0.672     | 0.562     | 0.459     |
| FCM         | 0.324     | 0.324     | 0.328     | 0.330     | 0.336     |
| SOM         | **0.821** | 0.749     | 0.556     | 0.606     | 0.398     |
| Ward-HC     | 0.675     | **0.825** | 0.564     | 0.430     | 0.400     |
| DBSCAN      | 0.814     | 0.647     | 0.664     | 0.547     | 0.320     |
| PCA+K-Means | 0.469     | 0.467     | 0.469     | 0.478     | 0.448     |
| AE+K-Means  | 0.712     | 0.779     | 0.633     | 0.480     | 0.481     |
| CAE+K-Means | 0.660     | 0.654     | 0.727     | 0.718     | **0.502** |
| VAE+GMM     | 0.722     | 0.703     | **0.779** | **0.782** | 0.402     |
| IDEC        | 0.574     | 0.564     | 0.588     | 0.641     | 0.462     |

**Table8c_noise_Volve_ari.** Volve: ARI against the CPI well-path classes versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise).

| Method      | 30 dB     | 20 dB     | 10 dB     | 5 dB      | 0 dB      |
|:------------|:----------|:----------|:----------|:----------|:----------|
| K-Means     | 0.028     | 0.026     | 0.018     | 0.012     | 0.002     |
| GMM         | 0.030     | 0.025     | 0.015     | 0.008     | 0.004     |
| FCM         | **0.039** | **0.035** | **0.036** | 0.015     | 0.009     |
| SOM         | 0.031     | 0.020     | 0.016     | 0.012     | 0.005     |
| Ward-HC     | 0.039     | 0.021     | 0.014     | 0.003     | 0.002     |
| DBSCAN      | 0.000     | 0.000     | -0.000    | -0.000    | 0.000     |
| PCA+K-Means | 0.020     | 0.017     | 0.010     | **0.016** | 0.008     |
| AE+K-Means  | 0.010     | 0.010     | 0.009     | 0.012     | **0.009** |
| CAE+K-Means | 0.006     | 0.002     | 0.003     | 0.007     | 0.004     |
| VAE+GMM     | 0.009     | 0.006     | 0.004     | 0.011     | 0.007     |
| IDEC        | 0.009     | 0.007     | 0.005     | 0.006     | 0.002     |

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

**Table9_k_sensitivity_f3.** F3: F1 as a function of k (seed 0).

| Method      |   k=3 |   k=4 |   k=5 |   k=6 |   k=7 |   k=8 |   k=10 |   Best k |
|:------------|------:|------:|------:|------:|------:|------:|-------:|---------:|
| AE+K-Means  | 0.344 | 0.355 | 0.77  | 0.765 | 0.727 | 0.858 |  0.858 |       10 |
| Ward-HC     | 0.321 | 0.404 | 0.399 | 0.899 | 0.898 | 0.898 |  0.918 |       10 |
| CAE+K-Means | 0.418 | 0.498 | 0.517 | 0.922 | 0.88  | 0.876 |  0.871 |        6 |
| DBSCAN      | 0.498 | 0.751 | 0.751 | 0.764 | 0.809 | 0.809 |  0.809 |        7 |
| FCM         | 0.325 | 0.324 | 0.323 | 0.323 | 0.324 | 0.324 |  0.323 |        3 |
| GMM         | 0.336 | 0.339 | 0.542 | 0.681 | 0.794 | 0.548 |  0.705 |        7 |
| K-Means     | 0.325 | 0.335 | 0.427 | 0.811 | 0.869 | 0.885 |  0.912 |       10 |
| PCA+K-Means | 0.435 | 0.442 | 0.445 | 0.465 | 0.539 | 0.535 |  0.564 |       10 |
| SOM         | 0.39  | 0.39  | 0.632 | 0.632 | 0.632 | 0.807 |  0.807 |        8 |
| VAE+GMM     | 0.606 | 0.595 | 0.67  | 0.647 | 0.864 | 0.571 |  0.852 |        7 |

**Table9_k_sensitivity_volve.** Volve: oracle HC F1 as a function of k (seed 0).

| Method      |   k=3 |   k=4 |   k=5 |   k=6 |   k=7 |   k=8 |   k=10 |   Best k |
|:------------|------:|------:|------:|------:|------:|------:|-------:|---------:|
| AE+K-Means  | 0.537 | 0.517 | 0.541 | 0.56  | 0.552 | 0.56  |  0.472 |        8 |
| Ward-HC     | 0.565 | 0.559 | 0.48  | 0.482 | 0.482 | 0.481 |  0.478 |        3 |
| CAE+K-Means | 0.535 | 0.543 | 0.55  | 0.563 | 0.528 | 0.563 |  0.562 |        8 |
| DBSCAN      | 0.5   | 0.5   | 0.5   | 0.5   | 0.5   | 0.5   |  0.501 |       10 |
| FCM         | 0.543 | 0.537 | 0.562 | 0.548 | 0.524 | 0.506 |  0.521 |        5 |
| GMM         | 0.552 | 0.504 | 0.503 | 0.518 | 0.489 | 0.463 |  0.414 |        3 |
| K-Means     | 0.543 | 0.569 | 0.488 | 0.479 | 0.472 | 0.442 |  0.418 |        4 |
| PCA+K-Means | 0.534 | 0.527 | 0.498 | 0.503 | 0.495 | 0.454 |  0.432 |        3 |
| SOM         | 0.576 | 0.576 | 0.576 | 0.532 | 0.532 | 0.532 |  0.484 |        3 |
| VAE+GMM     | 0.518 | 0.513 | 0.547 | 0.49  | 0.513 | 0.507 |  0.536 |        5 |

**TableA1_Penobscot_wells.** Penobscot: fraction of HC-candidate voxels in a 3 × 3-trace column at L-30 (oil and gas shows) and B-41 (dry hole) over the analysis window.

| Family       | Method      | HC frac. L-30   | HC frac. B-41   | Contrast (shows − dry)   | HC volume frac.   |
|:-------------|:------------|:----------------|:----------------|:-------------------------|:------------------|
| Conventional | K-Means     | 0.143 ± 0.000   | 0.162 ± 0.001   | -0.019 ± 0.000           | 0.126 ± 0.000     |
| Conventional | GMM         | 0.174 ± 0.006   | 0.184 ± 0.019   | -0.010 ± 0.015           | 0.162 ± 0.013     |
| Conventional | FCM         | 0.190 ± 0.257   | 0.187 ± 0.250   | 0.003 ± 0.008            | 0.157 ± 0.209     |
| Conventional | SOM         | 0.196 ± 0.063   | 0.189 ± 0.057   | 0.007 ± 0.013            | 0.159 ± 0.061     |
| Conventional | Ward-HC     | 0.174 ± 0.043   | 0.163 ± 0.028   | **0.011 ± 0.016**        | 0.144 ± 0.034     |
| Conventional | DBSCAN      | 0.999 ± 0.002   | 0.999 ± 0.001   | -0.000 ± 0.001           | 0.999 ± 0.001     |
| Conventional | PCA+K-Means | 0.132 ± 0.001   | 0.183 ± 0.002   | -0.051 ± 0.002           | 0.117 ± 0.000     |
| Autoencoder  | AE+K-Means  | 0.146 ± 0.016   | 0.162 ± 0.010   | -0.016 ± 0.020           | 0.141 ± 0.011     |
| Autoencoder  | CAE+K-Means | 0.139 ± 0.028   | 0.172 ± 0.027   | -0.033 ± 0.017           | 0.144 ± 0.034     |
| Autoencoder  | VAE+GMM     | 0.160 ± 0.032   | 0.181 ± 0.062   | -0.021 ± 0.041           | 0.150 ± 0.030     |
| Autoencoder  | IDEC        | 0.145 ± 0.015   | 0.158 ± 0.030   | -0.013 ± 0.018           | 0.159 ± 0.016     |

*Weak, qualitative validation: two wells only. DBSCAN: degenerate partition (HC-candidate cluster ≥ 95% of the voxels); its scores reflect class prevalence, not detection, and it is not marked as best.*


**TableA2_k_sensitivity_penobscot.** Penobscot: silhouette as a function of k (seed 0).

| Method      |   k=3 |   k=4 |   k=5 |    k=6 |    k=7 |    k=8 |   k=10 |   Best k |
|:------------|------:|------:|------:|-------:|-------:|-------:|-------:|---------:|
| AE+K-Means  | 0.046 | 0.052 | 0.02  |  0.02  |  0.008 |  0.004 | -0.018 |        4 |
| Ward-HC     | 0.139 | 0.128 | 0.132 |  0.117 |  0.115 |  0.104 |  0.09  |        3 |
| CAE+K-Means | 0.024 | 0.004 | 0.006 |  0.005 |  0     | -0.01  | -0.026 |        3 |
| DBSCAN      | 0.368 | 0.138 | 0.138 |  0.138 |  0.138 |  0.134 |  0.015 |        3 |
| FCM         | 0.142 | 0.102 | 0.082 | -0.043 | -0.068 | -0.108 | -0.074 |        3 |
| GMM         | 0.146 | 0.139 | 0.129 |  0.109 |  0.102 |  0.104 |  0.098 |        3 |
| K-Means     | 0.171 | 0.181 | 0.168 |  0.16  |  0.153 |  0.148 |  0.151 |        4 |
| PCA+K-Means | 0.075 | 0.067 | 0.04  |  0.018 | -0.007 | -0.015 | -0.029 |        3 |
| SOM         | 0.127 | 0.113 | 0.101 |  0.088 |  0.098 |  0.095 |  0.105 |        3 |
| VAE+GMM     | 0.036 | 0.025 | 0.009 |  0.008 | -0.007 | -0.017 | -0.033 |        3 |

# Tables

- **Table1_datasets** — Datasets, regions of interest and reference information. (`Table1_datasets.csv`, `Table1_datasets.tex`, `Table1_datasets.md`)
- **Table2_attributes** — Seismic attributes used as clustering features. (`Table2_attributes.csv`, `Table2_attributes.tex`, `Table2_attributes.md`)
- **Table3_methods** — Clustering methods and hyper-parameters (k = 6 for all methods; seeds = [0, 1, 2, 3, 4]). (`Table3_methods.csv`, `Table3_methods.tex`, `Table3_methods.md`)
- **Table4_internal_validity** — Internal cluster validity (mean ± s.d. over seeds). 'attr.' = common standardized attribute space; 'own' = each method's clustered representation. (`Table4_internal_validity.csv`, `Table4_internal_validity.tex`, `Table4_internal_validity.md`)
- **Table5a_F3_bright_spot** — F3: map-level detection of the interpreted shallow-gas bright spot by the HC-candidate cluster (mean ± s.d. over seeds). (`Table5a_F3_bright_spot.csv`, `Table5a_F3_bright_spot.tex`, `Table5a_F3_bright_spot.md`)
- **Table5b_Volve_petrophysical** — Volve 3D: agreement with the CPI petrophysical classes of 1,260 voxels along 18 well paths (mean ± s.d. over seeds). (`Table5b_Volve_petrophysical.csv`, `Table5b_Volve_petrophysical.tex`, `Table5b_Volve_petrophysical.md`)
- **TableA1_Penobscot_wells** — Penobscot: fraction of HC-candidate voxels in a 3 × 3-trace column at L-30 (oil and gas shows) and B-41 (dry hole) over the analysis window. (`TableA1_Penobscot_wells.csv`, `TableA1_Penobscot_wells.tex`, `TableA1_Penobscot_wells.md`)
- **Table6_stability_runtime** — Run-to-run stability (pairwise ARI between seeds on identical evaluation voxels) and CPU run time. (`Table6_stability_runtime.csv`, `Table6_stability_runtime.tex`, `Table6_stability_runtime.md`)
- **Table7a_statistical_tests** — Pooled tests over datasets (supplementary): Friedman test with Nemenyi post-hoc, and paired Wilcoxon test of best autoencoder vs best conventional method per block. (`Table7a_statistical_tests.csv`, `Table7a_statistical_tests.tex`, `Table7a_statistical_tests.md`)
- **Table7b_average_ranks** — Average Friedman ranks (1 = best). (`Table7b_average_ranks.csv`, `Table7b_average_ranks.tex`, `Table7b_average_ranks.md`)
- **Table8a_noise_F3_f1** — F3: map F1 of the label-free DHI rule against the interpreted bright spot versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise). (`Table8a_noise_F3_f1.csv`, `Table8a_noise_F3_f1.tex`, `Table8a_noise_F3_f1.md`)
- **Table8b_noise_F3_oracle_f1** — F3: oracle map F1 (best cluster) versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise). (`Table8b_noise_F3_oracle_f1.csv`, `Table8b_noise_F3_oracle_f1.tex`, `Table8b_noise_F3_oracle_f1.md`)
- **Table8c_noise_Volve_ari** — Volve: ARI against the CPI well-path classes versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise). (`Table8c_noise_Volve_ari.csv`, `Table8c_noise_Volve_ari.tex`, `Table8c_noise_Volve_ari.md`)
- **Table8d_noise_Volve_oracle_f1** — Volve: oracle HC F1 against the CPI well-path labels versus the SNR of added spectrally shaped random noise (mean over seeds; columns ordered from least to most noise). (`Table8d_noise_Volve_oracle_f1.csv`, `Table8d_noise_Volve_oracle_f1.tex`, `Table8d_noise_Volve_oracle_f1.md`)
- **Table9_k_sensitivity_f3** — F3: F1 as a function of k (seed 0). (`Table9_k_sensitivity_f3.csv`, `Table9_k_sensitivity_f3.tex`, `Table9_k_sensitivity_f3.md`)
- **Table9_k_sensitivity_volve** — Volve: oracle HC F1 as a function of k (seed 0). (`Table9_k_sensitivity_volve.csv`, `Table9_k_sensitivity_volve.tex`, `Table9_k_sensitivity_volve.md`)
- **TableA2_k_sensitivity_penobscot** — Penobscot: silhouette as a function of k (seed 0). (`TableA2_k_sensitivity_penobscot.csv`, `TableA2_k_sensitivity_penobscot.tex`, `TableA2_k_sensitivity_penobscot.md`)
- **Table10_number_of_clusters** — Data-driven indications of the number of clusters compared with the k used for all methods. (`Table10_number_of_clusters.csv`, `Table10_number_of_clusters.tex`, `Table10_number_of_clusters.md`)
- **Table11a_ablation_F3_f1** — Representation × clustering-algorithm ablation: F3 map F1 (label-free DHI rule) (mean ± s.d.; over seeds). (`Table11a_ablation_F3_f1.csv`, `Table11a_ablation_F3_f1.tex`, `Table11a_ablation_F3_f1.md`)
- **Table11b_ablation_Volve_oracle_f1** — Representation × clustering-algorithm ablation: Volve oracle HC F1 (mean ± s.d.; over seeds). (`Table11b_ablation_Volve_oracle_f1.csv`, `Table11b_ablation_Volve_oracle_f1.tex`, `Table11b_ablation_Volve_oracle_f1.md`)
- **Table11c_ablation_stability** — Representation × clustering-algorithm ablation: stability (ARI across seeds), mean over datasets (mean ± s.d.; s.d. over datasets). (`Table11c_ablation_stability.csv`, `Table11c_ablation_stability.tex`, `Table11c_ablation_stability.md`)
- **Table11d_ablation_silhouette** — Representation × clustering-algorithm ablation: silhouette in the common attribute space, mean over datasets (mean ± s.d.; s.d. over datasets). (`Table11d_ablation_silhouette.csv`, `Table11d_ablation_silhouette.tex`, `Table11d_ablation_silhouette.md`)
- **Table11e_ablation_tests** — Ablation statistics per detection dataset and pooled: Friedman tests of the representation effect (blocks = dataset × seed × algorithm) and of the algorithm effect (blocks = dataset × seed × representation), paired Wilcoxon tests of each learned representation against the attribute vector, and the best cell against the best main-comparison cell. (`Table11e_ablation_tests.csv`, `Table11e_ablation_tests.tex`, `Table11e_ablation_tests.md`)
- **Table12_training_convergence** — Training convergence of the autoencoder methods (main comparison, all seeds). (`Table12_training_convergence.csv`, `Table12_training_convergence.tex`, `Table12_training_convergence.md`)
- **Table13_latent_sensitivity** — Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; training until the early-stopping rule or the epoch cap). (`Table13_latent_sensitivity.csv`, `Table13_latent_sensitivity.tex`, `Table13_latent_sensitivity.md`)
- **Table14_convergence_effect** — Effect of training the autoencoders to convergence: mean over seeds with the previous 60-epoch models → with the converged models (same voxels, seeds, k and evaluation). (`Table14_convergence_effect.csv`, `Table14_convergence_effect.tex`, `Table14_convergence_effect.md`)
- **Table15_attribute_autoencoder** — Autoencoder on the 11-D attribute vector (same input as the conventional methods): clustering the raw attributes, their PCA scores and the attribute-AE latent code with the same algorithms (mean ± s.d. over seeds). (`Table15_attribute_autoencoder.csv`, `Table15_attribute_autoencoder.tex`, `Table15_attribute_autoencoder.md`)
- **Table16_dhi_threshold_baseline** — Baseline without clustering: voxels flagged HC by thresholding the DHI score (or envelope / sweetness alone), scored like the HC-candidate clusters. (`Table16_dhi_threshold_baseline.csv`, `Table16_dhi_threshold_baseline.tex`, `Table16_dhi_threshold_baseline.md`)
- **Table17_cross_k** — Results across the number of clusters: every method and selected ablation cells re-clustered at k = 3, 4, 5, 6, 7, 8, 9, 10 for all seeds (trained representations reused). (`Table17_cross_k.csv`, `Table17_cross_k.tex`, `Table17_cross_k.md`)
- **Table18_per_dataset_tests** — Primary analysis per dataset: Friedman test of the detection score over the methods, with the seeds as blocks. (`Table18_per_dataset_tests.csv`, `Table18_per_dataset_tests.tex`, `Table18_per_dataset_tests.md`)
- **Table19_effect_sizes** — Effect sizes of pre-specified comparisons per dataset (paired over seeds). (`Table19_effect_sizes.csv`, `Table19_effect_sizes.tex`, `Table19_effect_sizes.md`)
- **Table20_f3_scoring_variants** — F3: sensitivity of the score to the reference and to the ±band restriction (mean ± s.d. over seeds). (`Table20_f3_scoring_variants.csv`, `Table20_f3_scoring_variants.tex`, `Table20_f3_scoring_variants.md`)
- **Table21_volve_well_robustness** — Volve: robustness of the oracle HC F1 to well-position errors and to the dependence between voxels of the same well (mean over seeds). (`Table21_volve_well_robustness.csv`, `Table21_volve_well_robustness.tex`, `Table21_volve_well_robustness.md`)
- **Table22_volve_checkshots** — Volve: independent check of the time-depth conversion of the well-path reference with checkshot and VSP time-depth pairs (08.VSP_VELOCITY). (`Table22_volve_checkshots.csv`, `Table22_volve_checkshots.tex`, `Table22_volve_checkshots.md`)
- **Table23_avo_input** — Volve: clustering with angle (AVO) information from the near / mid / far PSDM stacks compared with the post-stack input of the main comparison (same voxels, methods and seeds). (`Table23_avo_input.csv`, `Table23_avo_input.tex`, `Table23_avo_input.md`)
- **Table23b_avo_attribute_threshold** — Volve: HC F1 of single-attribute thresholds on the well-path voxels (threshold chosen on the labels, an upper bound like the oracle F1). (`Table23b_avo_attribute_threshold.csv`, `Table23b_avo_attribute_threshold.tex`, `Table23b_avo_attribute_threshold.md`)


## 4. Figures

### Fig01_workflow

![Fig01_workflow](figures/Fig01_workflow.png)

Workflow of the comparative study. Top: main comparison. All methods share the voxels, the number of clusters k (a target for DBSCAN) and the label-free hydrocarbon (HC) rule; point inputs feed the attribute-based conventional methods and window inputs feed PCA+K-Means and the autoencoder family. Bottom: controls and further experiments, by research question (RQ).

### Fig02_study_areas

![Fig02_study_areas](figures/Fig02_study_areas.png)

Study areas. Survey outlines (grey), analysis regions of interest (blue), interpreted F3 shallow-gas bright-spot outline (orange), Penobscot wells L-30 (oil and gas shows) and B-41 (dry), and Volve well paths (from the definitive directional surveys) of the wells with CPI petrophysics used as reference; filled end markers = wells with HC-bearing voxels. Coordinates in km: F3 and Volve in ED50 / UTM zone 31N; Penobscot in the projected grid of the survey file.

### Fig03_seismic_data

![Fig03_seismic_data](figures/Fig03_seismic_data.png)

Input seismic. (a) F3 inline through the shallow-gas bright spot with interpreted horizons and the reference band (±half-window around the interpreted bright-spot time); (b) Penobscot inline through well L-30; (c) Volve inline (mean of the near, mid and far PSDM angle stacks) with the BCU and the top/base Hugin horizons; squares = CPI petrophysical class of the well-path voxels within ±5 inlines.

### Fig04_attributes_f3

![Fig04_attributes_f3](figures/Fig04_attributes_f3.png)

Selected seismic attributes on F3 inline 200; black lines bound the bright-spot reference band. Signed attributes use a diverging scale with a neutral midpoint, magnitudes a single-hue sequential scale.

### Fig05_attribute_correlation

![Fig05_attribute_correlation](figures/Fig05_attribute_correlation.png)

Pearson correlation between the (log-transformed) attributes on the evaluation voxels; only |r| ≥ 0.8 is annotated. Strong redundancy among amplitude-magnitude attributes motivates learned low-dimensional representations.

### Fig06_training_curves

![Fig06_training_curves](figures/Fig06_training_curves.png)

Autoencoder training (seed 0): reconstruction loss on training and held-out validation windows (early stopping on validation), and KL divergence during IDEC refinement.

### Fig07_k_sensitivity

![Fig07_k_sensitivity](figures/Fig07_k_sensitivity.png)

Sensitivity to the number of clusters k (seed 0; trained representations re-clustered). Thin lines: individual methods; thick lines: family medians; vertical line: k used for the main comparison.

### Fig08a_cluster_sections_f3

![Fig08a_cluster_sections_f3](figures/Fig08a_cluster_sections_f3.png)

Cluster sections on F3 (Dutch North Sea) inline 200 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Black lines bound the bright-spot reference band; F1 = map-level detection score (mean over seeds).

### Fig08c_cluster_sections_volve

![Fig08c_cluster_sections_volve](figures/Fig08c_cluster_sections_volve.png)

Cluster sections on Volve (Central North Sea) inline 10150 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Black dots: CPI-labelled well-path voxels within ±5 inlines (mainly 15/9-F-11 B); F1 = HC-candidate cluster vs HC-bearing CPI voxels (mean over seeds).

### Fig09a_cluster_maps_f3

![Fig09a_cluster_maps_f3](figures/Fig09a_cluster_maps_f3.png)

Map view of clusters on F3 (Dutch North Sea) along the interpreted bright-spot surface (black outline = interpreted extent); seed 0, colours as in Fig. 8.

### Fig09c_cluster_maps_volve

![Fig09c_cluster_maps_volve](figures/Fig09c_cluster_maps_volve.png)

Map view of clusters on Volve (Central North Sea) along the Top Hugin horizon shifted 8 ms down (inside the reservoir); black lines = well paths of the CPI wells, white dots = HC-bearing voxels; seed 0, colours as in Fig. 8.

### Fig10_hc_detection_maps_f3

![Fig10_hc_detection_maps_f3](figures/Fig10_hc_detection_maps_f3.png)

F3 hydrocarbon-candidate detection maps: a trace is flagged when ≥ 2 voxels of the HC-candidate cluster fall inside the ±24 ms band around the interpreted bright-spot time. F1 (mean ± s.d. over seeds) is computed against the interpreted outline.

### Fig11_volve_well_strips

![Fig11_volve_well_strips](figures/Fig11_volve_well_strips.png)

Volve well paths: CPI petrophysical class of each well-path voxel (left strip, voxels in measured-depth order) versus the HC-candidate cluster selected by the label-free DHI rule for each method (seed 0).

### Fig12_latent_embeddings

![Fig12_latent_embeddings](figures/Fig12_latent_embeddings.png)

t-SNE projections of the representation each method clusters (F3 and Volve, evaluation voxels). Coloured by cluster (DHI-ordered as in Fig. 8; orange = HC candidate).

### Fig13_performance_summary

![Fig13_performance_summary](figures/Fig13_performance_summary.png)

Performance summary (mean ± s.d. over seeds): (a) F3 map-level F1 of the label-free DHI rule; (b) Volve ARI against the CPI petrophysical classes of the well-path voxels; (c) Volve oracle HC F1; (d) Penobscot HC-candidate fraction at L-30 minus B-41; (e) silhouette in the common attribute space; (f) run-to-run stability (ARI). Dashed line in (c): F1 of labelling every Volve well-path voxel HC (prevalence baseline, 0.50). Colour = method family; marker shape = dataset in (e)–(f).

### Fig14_noise_robustness

![Fig14_noise_robustness](figures/Fig14_noise_robustness.png)

Robustness to noise: random noise with the mean amplitude spectrum of each dataset added at a prescribed SNR (signal RMS / noise RMS in the analysis window; one noise realisation scaled per level), all methods refitted, mean over seeds. F3: map-level detection of the interpreted bright spot; Volve: metrics against the CPI well-path labels (dashed line = F1 of labelling every well-path voxel HC). Noise increases to the right; the best method at the lowest SNR is labelled and its curve drawn stronger.

### Fig15_critical_difference

![Fig15_critical_difference](figures/Fig15_critical_difference.png)

Critical-difference diagrams pooled over datasets (supplementary; Friedman test with Nemenyi post-hoc, α = 0.05; blocks = dataset × seed, which treats repeated runs on one survey as replicates). Lower average rank is better; methods joined by a black bar are not significantly different. Dot colour = family. DBSCAN left out (degenerate partitions).

### Fig16_runtime_tradeoff

![Fig16_runtime_tradeoff](figures/Fig16_runtime_tradeoff.png)

Accuracy–cost trade-off: mean fit time on the training voxels (CPU) versus detection score (mean over seeds). Dashed line (Volve): all-HC prevalence baseline F1 = 0.50.

### Fig17_ablation_representation_algorithm

![Fig17_ablation_representation_algorithm](figures/Fig17_ablation_representation_algorithm.png)

Representation × clustering-algorithm ablation (mean over seeds; (c)–(d) averaged over datasets). Rows: the representation that is clustered (standardised attributes, PCA scores, AE/CAE/VAE latent codes of the trained main-comparison models); columns: the clustering algorithm. Framed cells are methods of the main comparison; the best value per panel is bold. In (b) triangles mark the cells above the all-HC prevalence baseline (F1 = 0.50, orange line on the colour bar); the other cells score no better than labelling every voxel HC.

### Fig18_latent_sensitivity

![Fig18_latent_sensitivity](figures/Fig18_latent_sensitivity.png)

Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; models trained to convergence). Solid: the method's own clustering head (K-Means for AE/CAE, GMM for VAE); dashed: the same latent code clustered with Ward-HC. The main comparison uses latent dimension 8. Dotted line in (b): all-HC prevalence baseline (F1 = 0.50).

### Fig19_attribute_autoencoder

![Fig19_attribute_autoencoder](figures/Fig19_attribute_autoencoder.png)

Same input, different representation: the 11-D attribute vector clustered directly (blue), after PCA to 3/5/8 dimensions (light blue) and after an autoencoder trained on the same attribute vectors (orange shades), each with the same clustering algorithms (mean ± s.d. over seeds, error bars clipped to the valid range of F1). Hatched: the waveform-window AE of the main comparison clustered with the same algorithms (ablation). Dotted line in (b): all-HC prevalence baseline (F1 = 0.50).

### Fig20_dhi_threshold_baseline

![Fig20_dhi_threshold_baseline](figures/Fig20_dhi_threshold_baseline.png)

Baseline without clustering: F1 of the voxels flagged HC by a threshold on the DHI score (solid), envelope (dashed) or sweetness (dotted), against the flagged volume. Black markers: label-free DHI thresholds; dots: HC-candidate clusters of the main comparison (k = 6, mean over seeds; labelled: the method whose volume the 'same volume' threshold copies, the best method and the best autoencoder method). In (b) dotted line: all-HC prevalence baseline (F1 = 0.50); dashed: best cluster oracle F1 of the main comparison.

### Fig21_cross_k

![Fig21_cross_k](figures/Fig21_cross_k.png)

Robustness to the number of clusters: every main-comparison method (except DEC) and selected ablation cells re-clustered at k = 3, 4, 5, 6, 7, 8, 9, 10 for all seeds, with the trained representations reused. (a)–(b) score against k (shaded: summary range k = 4–10; dashed vertical line: k = 6 of the main comparison). (c)–(d) mean over the summary range ± s.d. over seeds; hatched bars are ablation cells (representation × algorithm), blue conventional, orange autoencoder-based. Dotted line: all-HC prevalence baseline (F1 = 0.50).

### Fig22_f3_scoring_variants

![Fig22_f3_scoring_variants](figures/Fig22_f3_scoring_variants.png)

F3 scoring variants. (a) Mean DHI score of the band around the interpreted bright-spot time, with the interpreted outline (black) and the bright zone outside it (dashed orange: traces at least as bright as the 25th-percentile quantile of the traces inside the outline). (b) Map-level detection of one method against the outline: false positives inside the bright zone may be uninterpreted gas. (c) Map F1 as in the main comparison, with the bright zone left unscored, and the voxel-level F1 over the whole 3-D ROI (false positives above or below the band count).

### Fig23_avo_input

![Fig23_avo_input](figures/Fig23_avo_input.png)

Volve: does angle information help? Oracle HC F1 along the well paths (mean ± s.d. over seeds) with the 11 post-stack attributes of the main comparison, with four AVO attributes added (two-term Shuey intercept, gradient, their product and the far–near envelope difference), with the AVO attributes alone and after an attribute autoencoder (a); window autoencoders trained on post-stack channels (main) or on the near/mid/far angle-stack waveforms (b). Dotted: all-HC prevalence baseline.

### FigA1_cluster_sections_penobscot

![FigA1_cluster_sections_penobscot](figures/FigA1_cluster_sections_penobscot.png)

Cluster sections on Penobscot (Scotian Shelf) inline 1177 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Vertical line: well L-30 (oil and gas shows).

### FigA2_cluster_maps_penobscot

![FigA2_cluster_maps_penobscot](figures/FigA2_cluster_maps_penobscot.png)

Map view of clusters on Penobscot (Scotian Shelf) on the 2300 ms time slice (wells marked); seed 0, colours as in Fig. 8.

## 5. Reproducibility

```bash
pip install -r requirements.txt
python -m hcclust run --config configs\default.yaml
```

- Resolved configuration: `metadata/config_resolved.yaml`; run metadata: `metadata/run_metadata.json`.
- Per-run predictions: `predictions/<dataset>/<method>/seed<k>.npz`; trained models: `models/`.
- All metrics in long format: `metrics/metrics_long.csv` (one row per dataset × method × seed).
- Environment: Python 3.11.9, numpy 2.4.6, scikit-learn 1.6.1, PyTorch 2.12.0+cpu, Windows-10-10.0.26300-SP0.

## 6. Limitations

- References are partial: the F3 bright-spot outline is an interpretation, Penobscot has only two wells, and the Volve labels are sparse (voxels along the well paths only); the wells are positioned with the definitive directional surveys (Well_technical_data) and converted to TWT with each well's picks as a time-depth relation, so the remaining uncertainty is the time-depth tie (checked by the mis-tie sensitivity, Table 21). For the 4 CPI wells with their own checkshot/VSP (15/9-19A, 15/9-19BT2, 15/9-F-11T2, 15/9-F-15A) the program TWT differs from the checkshot TWT by at most 5.5 ms (median |Δ| ≤ 2.3 ms; 14 % of 14533 samples off by a full 4 ms sample or more), i.e. within the ±2-sample time shifts of the mis-tie test (Table 21), whereas the TWT at 3000 m TVDSS varies by 33 ms between the checkshot wells, so the per-well tie is more accurate than one field-wide checkshot function (Table 22).
- The HC-candidate rule (highest mean envelope + sweetness) encodes the bright-spot DHI; reservoirs without a bright-amplitude response are not expected to be found by it — the oracle F1 reports how separable the HC class is irrespective of the rule. On the Volve well-path voxels the mean envelope per class is: non-reservoir 1.45, water-bearing reservoir 1.02, HC-bearing reservoir 0.76 (RMS-normalised units), i.e. the HC-bearing (oil) sands are the dimmest class and do not form a bright spot.
- Attributes are trace-wise (no lateral coherence attributes); the main comparison uses post-stack inputs only. Adding four AVO attributes from the Volve near/mid/far stacks (two-term Shuey A, B, A·B, far–near envelope) changes the oracle HC F1 by -0.033 to +0.064 over 3 algorithms; window autoencoders on the angle-stack waveforms differ from the post-stack windows by -0.033 to +0.002; 18 of 20 input × algorithm cells exceed the all-HC baseline (0.500; best 0.578); with the wells resampled (block bootstrap as in Table 21) the interval of the difference to the baseline excludes zero for AVO only K-Means (+0.078 [+0.026, +0.134]), AVO only Ward-HC (+0.062 [+0.015, +0.118]) (2 of 16 cells, no correction for multiple comparisons) (Table 23).
- k is fixed for all methods in the main comparison (every method at k = 3–10: Table17). DBSCAN has no k: its eps (and min_samples) is tuned so that at least k clusters exist and the k largest are kept, with noise points assigned to the nearest kept core point.
- The ablation clusters the representations of the trained main-comparison models without retuning them per algorithm; with 5 seeds a paired test of a single cell has a smallest attainable two-sided Wilcoxon p of 0.0625, so per-cell advantages are reported as consistency across seeds.
- Penobscot is reported in the appendix (tables TableA*, figures FigA*): the data release holds only an AGC-processed 3-D stack (plus a steering cube and 2-D gathers), and two wells give a qualitative check only; it does not separate the methods.
