**Table14_convergence_effect.** Effect of training the autoencoders to convergence: mean over seeds with the previous 60-epoch models → with the converged models (same voxels, seeds, k and evaluation).

| Method      | F3 map F1     | F3 oracle F1   | Volve oracle F1 (earlier well ref.)   | Volve ARI (earlier well ref.)   | Stability (ARI)   | F3 fit time (s)   |
|:------------|:--------------|:---------------|:--------------------------------------|:--------------------------------|:------------------|:------------------|
| AE+K-Means  | 0.720 → 0.819 | 0.720 → 0.819  | 0.591 → 0.590                         | 0.016 → 0.020                   | 0.344 → 0.333     | 62 → 163          |
| CAE+K-Means | 0.605 → 0.761 | 0.611 → 0.761  | 0.621 → 0.621                         | 0.006 → 0.013                   | 0.513 → 0.469     | 341 → 1166        |
| VAE+GMM     | 0.718 → 0.691 | 0.776 → 0.719  | 0.557 → 0.588                         | -0.006 → 0.006                  | 0.397 → 0.400     | 94 → 196          |
| IDEC        | 0.557 → 0.678 | 0.573 → 0.683  | 0.571 → 0.557                         | 0.009 → 0.012                   | 0.485 → 0.412     | 211 → 1837        |

*Previous results are kept in the archive folder named in the configuration (convergence.archive). Volve: the 60-epoch models were scored against an earlier well reference (picks-based well trajectories, 825 voxels) and were not archived, so they cannot be rescored against the current reference (1260 voxels); the Volve columns compare both model versions against that earlier reference (archived as volve_picks/tables_before_survey). Current-reference values: Table 5b and Table 21.*
