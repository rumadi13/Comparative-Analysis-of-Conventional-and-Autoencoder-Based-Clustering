**Table23b_avo_attribute_threshold.** Volve: HC F1 of single-attribute thresholds on the well-path voxels (threshold chosen on the labels, an upper bound like the oracle F1).

| Attribute              | Best threshold rule   | Flagged voxels   |    F1 |   Δ vs all-HC baseline |
|:-----------------------|:----------------------|:-----------------|------:|-----------------------:|
| AVO intercept A        | <= 0.831              | 78 %             | 0.56  |                  0.06  |
| AVO gradient B         | >= -4.71              | 92 %             | 0.524 |                  0.024 |
| A·B                    | >= -3.88              | 64 %             | 0.587 |                  0.087 |
| Envelope far − near    | >= -1.66              | 76 %             | 0.559 |                  0.059 |
| dhi_score (post-stack) | <= 0.484              | 74 %             | 0.564 |                  0.064 |

*Thresholds: quantiles 1–99 % of the attribute on the well path, both signs. AVO attributes: AVO intercept A, AVO gradient B, A·B, Envelope far − near; DHI score: the post-stack rule of the main comparison (mean of standardised envelope and sweetness).*
