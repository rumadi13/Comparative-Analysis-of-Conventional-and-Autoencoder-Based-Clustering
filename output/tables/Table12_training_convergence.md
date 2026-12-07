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
