"""Per-dataset statistics with effect sizes.

* Primary analysis per dataset: Friedman test over the methods with the seeds as blocks. Seeds of one survey are
  repeated runs, so the test speaks to run-to-run variation on that survey, not to other surveys; Kendall's W
  (= chi2 / (n (k - 1))) is reported as its effect size.
* Pre-specified comparisons instead of "best of 8 vs best of 4" (which favours the larger family): same
  clustering algorithm with a different representation (K-Means vs AE+K-Means, ...), the same encoder with and
  without refinement (IDEC vs CAE+K-Means), and family medians (median over the methods of each family, per seed).
* Each comparison: mean paired difference over seeds with a t interval, wins, exact Wilcoxon p (smallest
  attainable value 2^(1-n)), and two one-sided t tests (TOST) against an equivalence margin. Verdict: "higher" /
  "lower" when the interval excludes 0, "equivalent" when the 90 % interval lies inside +-margin (TOST p < 0.05),
  otherwise "inconclusive" (not significant is not evidence of equality).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from scipy.stats import wilcoxon

from .stats import friedman_nemenyi

DETECT = {"f3": ("f1", "F3 map F1"), "volve": ("oracle_f1", "Volve oracle F1"),
          "penobscot": ("well_contrast", "Penobscot well contrast")}


def paired_effect(a, b, margin: float = 0.05, confidence: float = 0.95) -> dict:
    """Paired comparison a - b (arrays aligned by block)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    n = len(d)
    out = {"n": n, "mean_a": float(a.mean()) if n else np.nan, "mean_b": float(b.mean()) if n else np.nan,
           "mean_diff": float(d.mean()) if n else np.nan, "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    if n < 2:
        return dict(out, ci_low=np.nan, ci_high=np.nan, p_wilcoxon=np.nan, p_tost=np.nan, dz=np.nan,
                    verdict="insufficient data")
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    if se > 0:
        h = tdist.ppf(0.5 + confidence / 2, n - 1) * se
        lo, hi = d.mean() - h, d.mean() + h
        p_lo = 1 - tdist.cdf((d.mean() + margin) / se, n - 1)   # H0: diff <= -margin
        p_hi = tdist.cdf((d.mean() - margin) / se, n - 1)       # H0: diff >= +margin
        p_tost = float(max(p_lo, p_hi))
        dz = float(d.mean() / sd)
    else:  # identical differences in every block
        lo = hi = float(d.mean())
        p_tost = 0.0 if abs(d.mean()) < margin else 1.0
        dz = np.inf * np.sign(d.mean()) if d.mean() else 0.0
    try:
        pw = float(wilcoxon(a, b).pvalue) if n >= 5 and not np.allclose(d, 0) else np.nan
    except ValueError:
        pw = np.nan
    if lo > 0:
        verdict = "higher"
    elif hi < 0:
        verdict = "lower"
    elif p_tost < 0.05:
        verdict = f"equivalent (±{margin:g})"
    else:
        verdict = "inconclusive"
    return dict(out, ci_low=float(lo), ci_high=float(hi), p_wilcoxon=pw, p_tost=p_tost, dz=dz, verdict=verdict)


def per_dataset_tests(metrics: pd.DataFrame, exclude=(), keys=None) -> dict:
    """Friedman test per dataset (blocks = seeds) of the detection metric, ranked methods only."""
    out = {}
    d0 = metrics[~metrics.method.isin(list(exclude))]
    for key, (col, lab) in DETECT.items():
        if keys is not None and key not in keys:
            continue
        d = d0[d0.dataset == key].dropna(subset=[col]) if col in d0 else pd.DataFrame()
        if d.empty:
            continue
        res = friedman_nemenyi(d, ["seed"], "method", col, True)
        n, k = res["n_blocks"], res["k"]
        w = res["statistic"] / (n * (k - 1)) if n and k > 1 and np.isfinite(res["statistic"]) else np.nan
        ranks = sorted(res["avg_ranks"].items(), key=lambda kv: kv[1])
        mu = d.groupby("method")[col].mean()
        out[key] = {"metric": col, "label": lab, "n_blocks": n, "k": k, "statistic": res["statistic"],
                    "p_value": res["p_value"], "cd": res["cd"], "kendall_w": float(w), "avg_ranks": dict(ranks),
                    "means": {m: float(v) for m, v in mu.items()},
                    "min_p_attainable_pair": float(2.0 ** (1 - n)) if n else np.nan}
    return out


def effect_sizes(metrics: pd.DataFrame, pairs, families: dict, margin=0.05, confidence=0.95,
                 exclude=(), keys=None) -> pd.DataFrame:
    """Pre-specified pairs and family medians per dataset (blocks = seeds)."""
    rows = []
    for key, (col, lab) in DETECT.items():
        if keys is not None and key not in keys:
            continue
        d = metrics[metrics.dataset == key].dropna(subset=[col]) if col in metrics else pd.DataFrame()
        if d.empty:
            continue
        wide = d.pivot_table(index="seed", columns="method", values=col, aggfunc="mean")
        for a, b in pairs:
            if a in wide and b in wide:
                pr = wide[[a, b]].dropna()
                rows.append({"dataset": key, "metric": col, "comparison": f"{a} vs {b}", "a": a, "b": b,
                             "kind": "pre-specified pair", **paired_effect(pr[a], pr[b], margin, confidence)})
        ranked = [m for m in wide.columns if m not in set(exclude)]
        conv = [m for m in ranked if families.get(m) == "conventional"]
        ae = [m for m in ranked if families.get(m) == "autoencoder"]
        if conv and ae:
            ma, mc = wide[ae].median(axis=1), wide[conv].median(axis=1)
            rows.append({"dataset": key, "metric": col, "comparison": "autoencoder median vs conventional median",
                         "a": "family:autoencoder", "b": "family:conventional", "kind": "family median",
                         **paired_effect(ma, mc, margin, confidence)})
            xa, xc = wide[ae].max(axis=1), wide[conv].max(axis=1)
            rows.append({"dataset": key, "metric": col, "comparison": "best autoencoder vs best conventional",
                         "a": "best:autoencoder", "b": "best:conventional", "kind": "best of family (biased)",
                         **paired_effect(xa, xc, margin, confidence)})
    return pd.DataFrame(rows)
