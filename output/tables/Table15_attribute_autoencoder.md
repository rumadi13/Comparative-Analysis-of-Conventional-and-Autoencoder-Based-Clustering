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
