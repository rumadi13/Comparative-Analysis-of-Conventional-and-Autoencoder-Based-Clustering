"""Friedman test with Nemenyi post-hoc (Demšar, 2006) for multi-method comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

# Studentized range statistic / sqrt(2), alpha = 0.05 (Demšar 2006, Table 5a)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
       10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}


def friedman_nemenyi(df: pd.DataFrame, block_cols, method_col: str, value_col: str,
                     higher_is_better: bool = True) -> dict:
    """``df`` long format: one row per (block, method). Returns ranks, statistic, p, CD."""
    wide = df.pivot_table(index=block_cols, columns=method_col, values=value_col, aggfunc="mean")
    wide = wide.dropna(axis=0, how="any")
    methods = list(wide.columns)
    n, k = wide.shape
    if n < 2 or k < 2:
        return {"n_blocks": n, "k": k, "avg_ranks": {}, "statistic": np.nan, "p_value": np.nan,
                "cd": np.nan}
    vals = wide.to_numpy()
    ranks = np.vstack([rankdata(-r if higher_is_better else r) for r in vals])
    avg = dict(zip(methods, ranks.mean(0)))
    try:
        stat, p = friedmanchisquare(*[vals[:, j] for j in range(k)])
    except ValueError:
        stat, p = np.nan, np.nan
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"n_blocks": int(n), "k": int(k), "avg_ranks": avg, "statistic": float(stat),
            "p_value": float(p), "cd": float(cd), "wide": wide}


def family_wilcoxon(df: pd.DataFrame, block_cols, family_col: str, value_col: str) -> dict:
    """Paired Wilcoxon signed-rank test: best conventional vs best AE per block."""
    g = df.groupby(block_cols + [family_col])[value_col].max().unstack(family_col).dropna()
    if g.shape[0] < 3 or not {"conventional", "autoencoder"} <= set(g.columns):
        return {"n": int(g.shape[0]), "statistic": np.nan, "p_value": np.nan}
    a, b = g["conventional"].to_numpy(), g["autoencoder"].to_numpy()  # diff = AE - conventional
    if np.allclose(a, b):
        return {"n": int(g.shape[0]), "statistic": np.nan, "p_value": 1.0}
    res = wilcoxon(a, b)
    return {"n": int(g.shape[0]), "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "median_diff": float(np.median(b - a)), "columns": list(g.columns)}
