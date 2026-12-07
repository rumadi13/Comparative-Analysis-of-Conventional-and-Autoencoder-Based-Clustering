"""Representation × clustering-algorithm ablation (main experiment, all seeds).

Separates the effect of the *representation* (standardised attribute vector, PCA scores of the
waveform windows, AE / CAE / VAE latent codes) from that of the *clustering algorithm* (K-Means,
GMM, FCM, Ward-HC, SOM). The PCA and autoencoder models trained for the main comparison are
reloaded (no retraining), so every representation is exactly the one evaluated there and only the
clustering step changes. Cells that coincide with a main-comparison method (e.g. AE latent ×
K-Means = AE+K-Means) reuse its predictions. All cells are scored with the same code as the main
comparison. Output: ``metrics/ablation_long.csv`` (one row per dataset × representation × algorithm
× seed); new predictions are stored under ``predictions/ablation/`` (atomic, resumable).
"""
from __future__ import annotations

import gc
import json
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch

from .evaluation.metrics import stability
from .models import build_method
from .utils import atomic_write, set_seed, timer

REP_LABELS = {"attributes": "Attributes (11-D)", "pca": "PCA scores (8-D)", "ae": "AE latent (8-D)",
              "cae": "CAE latent (8-D)", "vae": "VAE latent (8-D)"}
REP_SOURCE = {"pca": "pca_kmeans", "ae": "ae_kmeans", "cae": "cae_kmeans", "vae": "vae_gmm"}
LATENT_EXISTING = {("pca", "kmeans"): "pca_kmeans", ("ae", "kmeans"): "ae_kmeans",
                   ("cae", "kmeans"): "cae_kmeans", ("vae", "gmm"): "vae_gmm"}


def existing_method(rep: str, alg: str):
    """Main-comparison method that is identical to this cell, or None."""
    if rep == "attributes":
        return alg
    return LATENT_EXISTING.get((rep, alg))


class Representer:
    """Maps voxel indices to the representation produced by a trained main-comparison model."""

    def __init__(self, pipe, ctx, rep: str, seed: int):
        self.ctx, self.rep = ctx, rep
        if rep == "attributes":
            self.f = ctx.fs.points
            return
        key = ctx.key
        m = REP_SOURCE[rep]
        mdir = pipe.out / "models" / key
        if rep == "pca":
            st = joblib.load(mdir / f"{m}_seed{seed}.joblib")["state"]
            comps, mean = np.asarray(st["components"]), np.asarray(st["mean"])
            self.f = lambda idx: ((ctx.fs.windows(idx).reshape(len(idx), -1) - mean) @ comps.T).astype(np.float32)
            return
        obj = torch.load(mdir / f"{m}_seed{seed}.pt", weights_only=False)
        model = build_method(m, pipe.k, seed, pipe.cfg["methods"][m])
        model.net = model._make_net(tuple(obj["input_shape"]))
        model.net.load_state_dict(obj["state"]["state_dict"])
        model.net.eval()
        self.f = lambda idx: model.embed(ctx.fs.windows(idx)).astype(np.float32)

    def __call__(self, idx):
        if len(idx) == 0:
            return np.zeros((0, 1), np.float32)
        return np.concatenate([self.f(idx[s:s + 100_000]) for s in range(0, len(idx), 100_000)])


def _score_sets(ctx):
    return ["eval"] + [s for s in ctx.sets if s in ("band", "wellpath") or s.startswith("well_")]


def _valid(path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return "labels__eval" in z.files and "z_eval" in z.files
    except Exception:
        return False


def run_ablation(pipe, datasets):
    acfg = pipe.cfg.get("ablation", {})
    if not acfg.get("enabled", True):
        return None
    reps = list(acfg.get("representations", list(REP_LABELS)))
    algs = list(acfg.get("algorithms", ["kmeans", "gmm", "fcm", "agglomerative", "som"]))
    seeds = list(acfg.get("seeds", pipe.seeds))
    log = pipe.log
    rows = []
    for key in datasets:
        ctx = pipe.prepare(key)
        P_eval = ctx.fs.points(ctx.sets["eval"])
        snames = _score_sets(ctx)
        eval_sets = defaultdict(list)
        for seed in seeds:
            emb = {}                                    # rep -> {set: array}, computed lazily
            for rep in reps:
                for alg in algs:
                    src = existing_method(rep, alg)
                    path = pipe.out / "predictions" / "ablation" / key / f"{rep}__{alg}" / f"seed{seed}.npz"
                    if src is not None:              # identical to a main-comparison method
                        with np.load(pipe._pred_path(key, src, seed), allow_pickle=False) as z:
                            labels = {s: z[f"labels__{s}"] for s in snames}
                            z_eval, fit_t = z["z_eval"], float(z["fit_time"])
                    elif path.exists() and _valid(path):
                        with np.load(path, allow_pickle=False) as z:
                            labels = {s: z[f"labels__{s}"] for s in snames}
                            z_eval, fit_t = z["z_eval"], float(z["fit_time"])
                    else:
                        if rep not in emb:
                            R = Representer(pipe, ctx, rep, seed)
                            emb[rep] = {s: R(ctx.sets[s]) for s in ["train"] + snames}
                        E = emb[rep]
                        mcfg = dict(pipe.cfg["methods"][alg], input="point")
                        set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
                        model = build_method(alg, pipe.k, seed, mcfg)
                        with timer() as tf:
                            model.fit(E["train"])
                        labels = {s: (model.predict(E[s]) if len(E[s]) else np.zeros(0)).astype(np.int16)
                                  for s in snames}
                        z_eval, fit_t = E["eval"], tf["elapsed"]
                        with atomic_write(path) as fh:
                            np.savez_compressed(fh, **{f"labels__{s}": v for s, v in labels.items()},
                                                z_eval=z_eval, fit_time=fit_t, k=pipe.k)
                        log.info(f"[{key}] ablation {rep:>10s} x {alg:<13s} seed={seed} fit={fit_t:.1f}s")
                        del model
                    row = {"dataset": key, "representation": rep, "algorithm": alg, "seed": seed,
                           "main_method": src or "", "fit_time_s": fit_t}
                    row.update(pipe._score(ctx, labels, P_eval, z_eval, pipe.k, seed))
                    rows.append(row)
                    eval_sets[(rep, alg)].append(labels["eval"])
            del emb
            gc.collect()
        for (rep, alg), sets_ in eval_sets.items():
            st = stability(sets_)
            for r in rows:
                if r["dataset"] == key and r["representation"] == rep and r["algorithm"] == alg:
                    r.update(st)
        del ctx
        gc.collect()
    df = pd.DataFrame(rows)
    with atomic_write(pipe.out / "metrics" / "ablation_long.csv", "w") as fh:
        df.to_csv(fh, index=False)
    log.info(f"ablation: {len(df)} rows ({df.groupby(['representation', 'algorithm']).ngroups} cells) written")
    return df


DEGENERATE_FRAC = 0.95       # HC-candidate cluster covering >= this fraction of voxels = degenerate partition
DETECTION = {"f3": ("f1", "F3 map F1"), "volve": ("oracle_f1", "Volve oracle F1")}
POOLED = "HC detection, pooled (F3 F1, Volve oracle F1)"


def detection_label(key: str) -> str:
    return f"HC detection: {DETECTION[key][1]}"


def volve_baseline(out):
    """F1 obtained by labelling every Volve reference voxel HC (prevalence baseline), or None."""
    p = out / "metadata" / "dataset_volve.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        cnt = json.load(fh).get("reference_class_counts") or {}
    n = sum(cnt.values())
    if not n:
        return None
    prev = cnt.get("HC-bearing reservoir", 0) / n
    return 2 * prev / (1 + prev)


def _wilcoxon(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.allclose(a, b):
        return np.nan
    return float(wilcoxon(a, b).pvalue)


def _effects(dd, col, per_seed=True):
    """Friedman tests of the representation and algorithm effects plus paired Wilcoxon tests of
    each learned representation against the attribute vector (blocks = dataset x seed x other factor)."""
    from .evaluation.stats import friedman_nemenyi
    blocks_r = ["dataset", "seed", "algorithm"] if per_seed else ["dataset", "algorithm"]
    blocks_a = ["dataset", "seed", "representation"] if per_seed else ["dataset", "representation"]
    res_r = friedman_nemenyi(dd, blocks_r, "representation", col, True)
    res_a = friedman_nemenyi(dd, blocks_a, "algorithm", col, True)
    wil = {}
    wide = dd.pivot_table(index=blocks_r, columns="representation", values=col, aggfunc="mean")
    if "attributes" in wide:
        for rep in [r for r in wide.columns if r != "attributes"]:
            pair = wide[["attributes", rep]].dropna()
            diff = pair[rep] - pair["attributes"]
            wil[rep] = {"n": int(len(pair)), "median_diff": float(np.median(diff)) if len(diff) else np.nan,
                        "p_value": _wilcoxon(pair[rep], pair["attributes"]),
                        "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum())}
    return {"representation": {k: v for k, v in res_r.items() if k != "wide"},
            "algorithm": {k: v for k, v in res_a.items() if k != "wide"}, "latent_vs_attributes": wil}


def best_cell(dd, col) -> dict:
    """Best ablation cell (mean over seeds) against the best cell that is a main-comparison method,
    paired over seeds. Degenerate cells (HC-candidate cluster >= DEGENERATE_FRAC of the voxels) are
    excluded from both."""
    if dd.empty or dd[col].isna().all():
        return {}
    g = dd.groupby(["representation", "algorithm"])
    mu = g[col].mean()
    if "hc_volume_frac" in dd:
        mu = mu[~(g["hc_volume_frac"].median() >= DEGENERATE_FRAC).reindex(mu.index).fillna(False)]
    main = mu[[existing_method(r, a) is not None for r, a in mu.index]]
    if mu.dropna().empty or main.dropna().empty:
        return {}
    best, bm = mu.idxmax(), main.idxmax()
    w = dd.pivot_table(index="seed", columns=["representation", "algorithm"], values=col, aggfunc="mean")
    pair = w[[best, bm]].dropna() if best != bm else w[[best]].dropna()
    diff = (pair[best] - pair[bm]) if best != bm else pair[best] * 0
    return {"best": list(best), "best_mean": float(mu[best]), "best_main": list(bm),
            "best_main_method": existing_method(*bm), "best_main_mean": float(mu[bm]), "n": int(len(diff)),
            "mean_diff": float(diff.mean()) if len(diff) else np.nan, "wins": int((diff > 0).sum()),
            "p_value": _wilcoxon(pair[best], pair[bm]) if best != bm else np.nan,
            "n_cells": int(mu.notna().sum())}


def ablation_tests(df: pd.DataFrame) -> dict:
    """Ablation statistics.

    * per detection dataset (F3 map F1, Volve oracle F1): Friedman tests of the representation and
      algorithm effects (blocks = seed x other factor), paired Wilcoxon latent vs attributes, and the
      best cell against the best main-comparison cell (paired over seeds);
    * pooled detection (F3 + Volve), silhouette in the attribute space and stability across seeds.
    """
    out = {}
    d = df.copy()
    for key, (col, _lab) in DETECTION.items():
        dd = d[d.dataset == key].dropna(subset=[col]) if col in d else pd.DataFrame()
        if dd.empty:
            continue
        r = _effects(dd, col)
        r["best_cell"] = best_cell(dd, col)
        r["dataset"], r["metric"] = key, col
        out[detection_label(key)] = r
    det = pd.Series(np.nan, index=d.index)
    for key, (col, _lab) in DETECTION.items():
        if col in d:
            det[d.dataset == key] = d.loc[d.dataset == key, col]
    d["detection"] = det
    for col, lab in [("detection", POOLED), ("silhouette", "Silhouette (attribute space)"),
                     ("stability_ari_mean", "Stability (ARI across seeds)")]:
        if col not in d:
            continue
        dd = d.dropna(subset=[col])
        if dd.empty:
            continue
        out[lab] = _effects(dd, col, per_seed=col != "stability_ari_mean")
    return out


LATENT = ("ae", "cae", "vae")


def min_wilcoxon_p(n: int) -> float:
    """Smallest attainable two-sided exact Wilcoxon signed-rank p-value with n pairs."""
    return float(2.0 ** (1 - n)) if n > 0 else np.nan


def ablation_summary(df: pd.DataFrame, out=None, res=None) -> dict:
    """Facts used to word the ablation interpretation in the report."""
    res = res if res is not None else ablation_tests(df)
    f3 = res.get(detection_label("f3"), {})
    vo = res.get(detection_label("volve"), {})
    w3 = f3.get("latent_vs_attributes", {})
    bc = f3.get("best_cell", {})
    s = {"tests": res, "f3_best": bc,
         "f3_better": [k for k, v in w3.items() if v["median_diff"] > 0 and v["p_value"] < 0.05],
         "f3_worse": [k for k, v in w3.items() if v["median_diff"] < 0 and v["p_value"] < 0.05]}
    s["f3_ns"] = [k for k in w3 if k not in s["f3_better"] + s["f3_worse"]]
    s["latent_best_f3"] = bool(bc and bc["best"][0] in LATENT and bc["best"] != bc["best_main"]
                               and bc["n"] > 0 and bc["wins"] == bc["n"])
    s["f3_failing_algs"] = []
    d3 = df[df.dataset == "f3"]
    if not d3.empty and "f1" in d3:
        mu3 = d3.groupby(["algorithm", "representation"])["f1"].mean().unstack()
        top = np.nanmax(mu3.to_numpy())
        s["f3_failing_algs"] = [a for a in mu3.index if mu3.loc[a].max() < 0.5 * top]
    s["volve_base"] = volve_baseline(out) if out is not None else None
    dv = df[df.dataset == "volve"]
    if not dv.empty and "oracle_f1" in dv:
        muv = dv.groupby(["representation", "algorithm"])["oracle_f1"].mean()
        s["volve_n_cells"], s["volve_max"] = int(muv.notna().sum()), float(muv.max())
        s["volve_max_cell"] = list(muv.idxmax())
        s["volve_n_above"] = int((muv > s["volve_base"]).sum()) if s["volve_base"] is not None else None
    wv = vo.get("latent_vs_attributes", {})
    pooled = res.get(POOLED, {}).get("latent_vs_attributes", {})
    s["pooled_better"] = [k for k, v in pooled.items() if v["median_diff"] > 0 and v["p_value"] < 0.05]
    s["pooled_driven_by_volve"] = [k for k in s["pooled_better"] if k not in s["f3_better"]
                                   and wv.get(k, {}).get("p_value", 1.0) < 0.05]
    st = res.get("Stability (ARI across seeds)", {}).get("latent_vs_attributes", {})
    s["less_stable"] = [k for k, v in st.items() if v["median_diff"] < 0 and v["p_value"] < 0.05]
    s["stability_diff"] = {k: v["median_diff"] for k, v in st.items()}
    return s


def save_tests(pipe, df):
    res = ablation_tests(df)
    with atomic_write(pipe.out / "metrics" / "ablation_tests.json", "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    return res
