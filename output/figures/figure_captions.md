# Figure captions

**Fig01_workflow** — Workflow of the comparative study. Top: main comparison. All methods share the voxels, the number of clusters k (a target for DBSCAN) and the label-free hydrocarbon (HC) rule; point inputs feed the attribute-based conventional methods and window inputs feed PCA+K-Means and the autoencoder family. Bottom: controls and further experiments, by research question (RQ).

**Fig02_study_areas** — Study areas. Survey outlines (grey), analysis regions of interest (blue), interpreted F3 shallow-gas bright-spot outline (orange), Penobscot wells L-30 (oil and gas shows) and B-41 (dry), and Volve well paths (from the definitive directional surveys) of the wells with CPI petrophysics used as reference; filled end markers = wells with HC-bearing voxels. Coordinates in km: F3 and Volve in ED50 / UTM zone 31N; Penobscot in the projected grid of the survey file.

**Fig03_seismic_data** — Input seismic. (a) F3 inline through the shallow-gas bright spot with interpreted horizons and the reference band (±half-window around the interpreted bright-spot time); (b) Penobscot inline through well L-30; (c) Volve inline (mean of the near, mid and far PSDM angle stacks) with the BCU and the top/base Hugin horizons; squares = CPI petrophysical class of the well-path voxels within ±5 inlines.

**Fig04_attributes_f3** — Selected seismic attributes on F3 inline 200; black lines bound the bright-spot reference band. Signed attributes use a diverging scale with a neutral midpoint, magnitudes a single-hue sequential scale.

**Fig05_attribute_correlation** — Pearson correlation between the (log-transformed) attributes on the evaluation voxels; only |r| ≥ 0.8 is annotated. Strong redundancy among amplitude-magnitude attributes motivates learned low-dimensional representations.

**Fig06_training_curves** — Autoencoder training (seed 0): reconstruction loss on training and held-out validation windows (early stopping on validation), and KL divergence during IDEC refinement.

**Fig07_k_sensitivity** — Sensitivity to the number of clusters k (seed 0; trained representations re-clustered). Thin lines: individual methods; thick lines: family medians; vertical line: k used for the main comparison.

**Fig08a_cluster_sections_f3** — Cluster sections on F3 (Dutch North Sea) inline 200 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Black lines bound the bright-spot reference band; F1 = map-level detection score (mean over seeds).

**FigA1_cluster_sections_penobscot** — Cluster sections on Penobscot (Scotian Shelf) inline 1177 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Vertical line: well L-30 (oil and gas shows).

**Fig08c_cluster_sections_volve** — Cluster sections on Volve (Central North Sea) inline 10150 (seed 0). Clusters are re-ordered by mean DHI score so that colours are comparable between methods; orange = HC-candidate cluster. Black dots: CPI-labelled well-path voxels within ±5 inlines (mainly 15/9-F-11 B); F1 = HC-candidate cluster vs HC-bearing CPI voxels (mean over seeds).

**Fig09a_cluster_maps_f3** — Map view of clusters on F3 (Dutch North Sea) along the interpreted bright-spot surface (black outline = interpreted extent); seed 0, colours as in Fig. 8.

**FigA2_cluster_maps_penobscot** — Map view of clusters on Penobscot (Scotian Shelf) on the 2300 ms time slice (wells marked); seed 0, colours as in Fig. 8.

**Fig09c_cluster_maps_volve** — Map view of clusters on Volve (Central North Sea) along the Top Hugin horizon shifted 8 ms down (inside the reservoir); black lines = well paths of the CPI wells, white dots = HC-bearing voxels; seed 0, colours as in Fig. 8.

**Fig10_hc_detection_maps_f3** — F3 hydrocarbon-candidate detection maps: a trace is flagged when ≥ 2 voxels of the HC-candidate cluster fall inside the ±24 ms band around the interpreted bright-spot time. F1 (mean ± s.d. over seeds) is computed against the interpreted outline.

**Fig11_volve_well_strips** — Volve well paths: CPI petrophysical class of each well-path voxel (left strip, voxels in measured-depth order) versus the HC-candidate cluster selected by the label-free DHI rule for each method (seed 0).

**Fig12_latent_embeddings** — t-SNE projections of the representation each method clusters (F3 and Volve, evaluation voxels). Coloured by cluster (DHI-ordered as in Fig. 8; orange = HC candidate).

**Fig13_performance_summary** — Performance summary (mean ± s.d. over seeds): (a) F3 map-level F1 of the label-free DHI rule; (b) Volve ARI against the CPI petrophysical classes of the well-path voxels; (c) Volve oracle HC F1; (d) Penobscot HC-candidate fraction at L-30 minus B-41; (e) silhouette in the common attribute space; (f) run-to-run stability (ARI). Dashed line in (c): F1 of labelling every Volve well-path voxel HC (prevalence baseline, 0.50). Colour = method family; marker shape = dataset in (e)–(f).

**Fig14_noise_robustness** — Robustness to noise: random noise with the mean amplitude spectrum of each dataset added at a prescribed SNR (signal RMS / noise RMS in the analysis window; one noise realisation scaled per level), all methods refitted, mean over seeds. F3: map-level detection of the interpreted bright spot; Volve: metrics against the CPI well-path labels (dashed line = F1 of labelling every well-path voxel HC). Noise increases to the right; the best method at the lowest SNR is labelled and its curve drawn stronger.

**Fig15_critical_difference** — Critical-difference diagrams pooled over datasets (supplementary; Friedman test with Nemenyi post-hoc, α = 0.05; blocks = dataset × seed, which treats repeated runs on one survey as replicates). Lower average rank is better; methods joined by a black bar are not significantly different. Dot colour = family. DBSCAN left out (degenerate partitions).

**Fig16_runtime_tradeoff** — Accuracy–cost trade-off: mean fit time on the training voxels (CPU) versus detection score (mean over seeds). Dashed line (Volve): all-HC prevalence baseline F1 = 0.50.

**Fig17_ablation_representation_algorithm** — Representation × clustering-algorithm ablation (mean over seeds; (c)–(d) averaged over datasets). Rows: the representation that is clustered (standardised attributes, PCA scores, AE/CAE/VAE latent codes of the trained main-comparison models); columns: the clustering algorithm. Framed cells are methods of the main comparison; the best value per panel is bold. In (b) triangles mark the cells above the all-HC prevalence baseline (F1 = 0.50, orange line on the colour bar); the other cells score no better than labelling every voxel HC.

**Fig18_latent_sensitivity** — Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; models trained to convergence). Solid: the method's own clustering head (K-Means for AE/CAE, GMM for VAE); dashed: the same latent code clustered with Ward-HC. The main comparison uses latent dimension 8. Dotted line in (b): all-HC prevalence baseline (F1 = 0.50).

**Fig19_attribute_autoencoder** — Same input, different representation: the 11-D attribute vector clustered directly (blue), after PCA to 3/5/8 dimensions (light blue) and after an autoencoder trained on the same attribute vectors (orange shades), each with the same clustering algorithms (mean ± s.d. over seeds, error bars clipped to the valid range of F1). Hatched: the waveform-window AE of the main comparison clustered with the same algorithms (ablation). Dotted line in (b): all-HC prevalence baseline (F1 = 0.50).

**Fig20_dhi_threshold_baseline** — Baseline without clustering: F1 of the voxels flagged HC by a threshold on the DHI score (solid), envelope (dashed) or sweetness (dotted), against the flagged volume. Black markers: label-free DHI thresholds; dots: HC-candidate clusters of the main comparison (k = 6, mean over seeds; labelled: the method whose volume the 'same volume' threshold copies, the best method and the best autoencoder method). In (b) dotted line: all-HC prevalence baseline (F1 = 0.50); dashed: best cluster oracle F1 of the main comparison.

**Fig21_cross_k** — Robustness to the number of clusters: every main-comparison method (except DEC) and selected ablation cells re-clustered at k = 3, 4, 5, 6, 7, 8, 9, 10 for all seeds, with the trained representations reused. (a)–(b) score against k (shaded: summary range k = 4–10; dashed vertical line: k = 6 of the main comparison). (c)–(d) mean over the summary range ± s.d. over seeds; hatched bars are ablation cells (representation × algorithm), blue conventional, orange autoencoder-based. Dotted line: all-HC prevalence baseline (F1 = 0.50).

**Fig22_f3_scoring_variants** — F3 scoring variants. (a) Mean DHI score of the band around the interpreted bright-spot time, with the interpreted outline (black) and the bright zone outside it (dashed orange: traces at least as bright as the 25th-percentile quantile of the traces inside the outline). (b) Map-level detection of one method against the outline: false positives inside the bright zone may be uninterpreted gas. (c) Map F1 as in the main comparison, with the bright zone left unscored, and the voxel-level F1 over the whole 3-D ROI (false positives above or below the band count).

**Fig23_avo_input** — Volve: does angle information help? Oracle HC F1 along the well paths (mean ± s.d. over seeds) with the 11 post-stack attributes of the main comparison, with four AVO attributes added (two-term Shuey intercept, gradient, their product and the far–near envelope difference), with the AVO attributes alone and after an attribute autoencoder (a); window autoencoders trained on post-stack channels (main) or on the near/mid/far angle-stack waveforms (b). Dotted: all-HC prevalence baseline.

