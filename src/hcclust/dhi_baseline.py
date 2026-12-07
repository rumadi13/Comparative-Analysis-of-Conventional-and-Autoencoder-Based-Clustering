"""Baseline without clustering: threshold the DHI score directly.

The HC-candidate rule of every clustering method picks the cluster with the highest mean DHI score
(standardised log envelope + log sweetness). Both attributes are also part of the clustered attribute vector,
and the F3 reference is an interpreted bright-spot outline. This baseline asks how much of the F3 result is
already obtained by ranking voxels by the DHI score (or by envelope / sweetness alone), with no clustering.

Label-free thresholds, set on the training voxels: the top 1/k of the voxels, mean + 1 s.d., mean + 2 s.d.,
Otsu's threshold, and a threshold flagging the same volume fraction as the HC cluster of a clustering method
(default K-Means, per seed; same size, so only the ranking differs). A sweep of thresholds (quantile grid) gives
the best attainable threshold F1, which uses the labels (upper bound, comparable to the oracle F1 of clusters).
All scores use the same evaluation code as the main comparison.

Outputs: ``metrics/dhi_baseline.csv`` (one row per dataset x score x rule [x seed]) and
``metrics/dhi_baseline_curve.csv`` (threshold sweep).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ablation import _score_sets
from .data.volve_real import reference_rows
from .evaluation.metrics import binary_metrics, hc_presence_map
from .utils import atomic_write

SCORE_LABELS = {"dhi": "DHI score (envelope + sweetness)", "envelope": "Envelope", "sweetness": "Sweetness"}
RULE_LABELS = {"top_1_over_k": "Top 1/k of voxels", "mean_plus_1sd": "Mean + 1 s.d.",
               "mean_plus_2sd": "Mean + 2 s.d.", "otsu": "Otsu threshold", "matched": "Same volume as HC cluster",
               "oracle": "Best threshold (uses labels)"}


def otsu_threshold(x, bins: int = 256) -> float:
    """Otsu's threshold (maximum between-class variance) of a 1-D sample."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=bins)
    p = hist / max(hist.sum(), 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * c)
    between = (m0[-1] * w0 - m0) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return float(edges[int(np.argmax(between[:-1])) + 1])


def scores(pipe, ctx, P, names) -> dict:
    out = {}
    for n in names:
        if n == "dhi":
            out[n] = pipe.dhi_score(ctx, P)
        elif n in ctx.fs.point_names:
            out[n] = P[:, ctx.fs.point_names.index(n)]
    return out


def detect(pipe, ctx, masks: dict) -> dict:
    """Detection scores of a binary HC mask per scoring set (same formulas as ``Pipeline._score``)."""
    ref = ctx.ds.reference or {}
    row = {"hc_volume_frac": float(np.mean(masks["eval"]))}
    if ref.get("type") == "polygon_window" and "band" in masks:
        pres, seen = hc_presence_map(ctx.sets["band"], masks["band"], ctx.ds.amp.shape[:2], ref.get("min_voxels", 2))
        row.update(binary_metrics(pres[seen], ref["mask2d"][seen]))
    elif ref.get("type") == "well_logs" and "wellpath" in masks and len(masks["wellpath"]):
        cls = ref["label"][reference_rows(ref, ctx.sets["wellpath"])]
        row.update(binary_metrics(masks["wellpath"], cls == ref.get("hc_class", 2)))
    elif ref.get("type") == "wells":
        fr = {}
        for w in ref["wells"]:
            s = f"well_{w['name']}"
            if s in masks and len(masks[s]):
                fr[w["name"]] = float(np.mean(masks[s]))
                row[f"hc_frac_{w['name']}"] = fr[w["name"]]
        pos = [fr[w["name"]] for w in ref["wells"] if w["name"] in fr and w["expected"] in ("hc", "hc_shows")]
        neg = [fr[w["name"]] for w in ref["wells"] if w["name"] in fr and w["expected"] == "dry"]
        if pos and neg:
            row["well_contrast"] = float(np.mean(pos) - np.mean(neg))
    return row


def _matched_fracs(pipe, key, method):
    p = pipe.out / "metrics" / f"metrics_{key}.csv"
    if not p.exists():
        return {}
    m = pd.read_csv(p)
    m = m[(m.method == method) & m.hc_volume_frac.notna()] if "hc_volume_frac" in m else m.iloc[0:0]
    return dict(zip(m.seed.astype(int), m.hc_volume_frac.astype(float)))


def run_dhi_baseline(pipe, datasets):
    bcfg = pipe.cfg.get("dhi_baseline", {})
    if not bcfg.get("enabled", True):
        return None
    names = list(bcfg.get("scores", ["dhi", "envelope", "sweetness"]))
    rules = list(bcfg.get("rules", ["top_1_over_k", "mean_plus_1sd", "mean_plus_2sd", "otsu", "matched"]))
    matched = bcfg.get("matched_method", "kmeans")
    qg = bcfg.get("sweep_quantiles", {"start": 0.50, "stop": 0.995, "n": 100})
    qgrid = np.linspace(float(qg["start"]), float(qg["stop"]), int(qg["n"]))
    rows, curve = [], []
    for key in [k for k in bcfg.get("datasets", datasets) if k in datasets]:
        ctx = pipe.prepare(key)
        snames = _score_sets(ctx)
        P = {s: ctx.fs.points(ctx.sets[s]) for s in ["train"] + snames}
        S = {n: {s: scores(pipe, ctx, P[s], [n])[n] for s in P} for n in names
             if n == "dhi" or n in ctx.fs.point_names}
        fracs = _matched_fracs(pipe, key, matched)
        checked = False
        for n, sv in S.items():
            tr = sv["train"]
            thr = {"top_1_over_k": [(None, float(np.quantile(tr, 1 - 1 / pipe.k)))],
                   "mean_plus_1sd": [(None, float(tr.mean() + tr.std()))],
                   "mean_plus_2sd": [(None, float(tr.mean() + 2 * tr.std()))],
                   "otsu": [(None, otsu_threshold(tr))],
                   "matched": [(s, float(np.quantile(tr, 1 - f))) for s, f in sorted(fracs.items())]}
            for rule in rules:
                for seed, t in thr.get(rule, []):
                    masks = {s: sv[s] > t for s in snames}
                    row = {"dataset": key, "score": n, "rule": rule, "seed": -1 if seed is None else seed,
                           "threshold": t, "threshold_quantile": float(np.mean(tr <= t))}
                    row.update(detect(pipe, ctx, masks))
                    if not checked:  # the binary mask scored by the pipeline's own evaluation must agree
                        lab = {s: m.astype(np.int16) for s, m in masks.items()}
                        ref_row = pipe._score(ctx, lab, P["eval"], None, 2, 0)
                        for c in ("f1", "well_contrast"):
                            if c in row and c in ref_row and ref_row.get("hc_cluster") == 1 \
                                    and not np.isclose(row[c], ref_row[c]):
                                pipe.log.warning(f"[{key}] DHI baseline {c} {row[c]:.4f} differs from the pipeline "
                                                 f"evaluation {ref_row[c]:.4f}")
                        checked = True
                    rows.append(row)
            for q in qgrid:
                t = float(np.quantile(tr, q))
                r = {"dataset": key, "score": n, "quantile": float(q), "threshold": t}
                r.update(detect(pipe, ctx, {s: sv[s] > t for s in snames}))
                curve.append(r)
            # best threshold (uses the labels): over the sweep and the thresholds of the label-free rules
            cand = [dict(c, threshold_quantile=c["quantile"]) for c in curve if c["dataset"] == key and c["score"] == n]
            cand += [r for r in rows if r["dataset"] == key and r["score"] == n and r["rule"] != "oracle"]
            cv = pd.DataFrame(cand)
            col = "f1" if "f1" in cv else ("well_contrast" if "well_contrast" in cv else None)
            if col and cv[col].notna().any():
                b = cv.loc[cv[col].idxmax()]
                r = {"dataset": key, "score": n, "rule": "oracle", "seed": -1, "threshold": float(b["threshold"]),
                     "threshold_quantile": float(b["threshold_quantile"])}
                r.update({c: b[c] for c in cv.columns if c not in ("dataset", "score", "quantile", "threshold",
                                                                   "threshold_quantile", "rule", "seed")})
                rows.append(r)
        msg = [f"{r['score']}/{r['rule']}={r.get('f1', r.get('well_contrast', np.nan)):.3f}"
               for r in rows if r["dataset"] == key and r["seed"] in (-1, 0)]
        pipe.log.info(f"[{key}] DHI threshold baseline: " + ", ".join(msg))
        del ctx, P, S
    if not rows:
        return None
    df = pd.DataFrame(rows)
    with atomic_write(pipe.out / "metrics" / "dhi_baseline.csv", "w") as fh:
        df.to_csv(fh, index=False)
    with atomic_write(pipe.out / "metrics" / "dhi_baseline_curve.csv", "w") as fh:
        pd.DataFrame(curve).to_csv(fh, index=False)
    return df


def dhi_facts(df: pd.DataFrame, metrics: pd.DataFrame | None = None) -> dict:
    """Numbers for the report: F3 F1 of each rule (DHI score), best label-free rule, matched-volume F1 against the
    clustering method's F1 (same seeds)."""
    facts = {}
    for key, col in (("f3", "f1"), ("volve", "f1"), ("penobscot", "well_contrast")):
        d = df[(df.dataset == key)] if col in df else pd.DataFrame()
        if d.empty or d[col].isna().all():
            continue
        g = d.groupby(["score", "rule"])[col].mean()
        lf = g.drop("oracle", level=1, errors="ignore")
        f = {"metric": col, "by_rule": {f"{s}|{r}": float(v) for (s, r), v in g.items()},
             "best_label_free": list(lf.idxmax()) if len(lf) else None,
             "best_label_free_value": float(lf.max()) if len(lf) else np.nan}
        if metrics is not None and not metrics.empty and col in metrics:
            mm = metrics[metrics.dataset == key].groupby("method")[col].mean()
            if len(mm):
                f["best_method"], f["best_method_value"] = mm.idxmax(), float(mm.max())
        facts[key] = f
    return facts
