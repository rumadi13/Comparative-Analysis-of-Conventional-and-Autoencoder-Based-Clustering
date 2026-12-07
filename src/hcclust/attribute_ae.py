"""Autoencoder on the attribute vector.

In the main comparison the conventional methods cluster the standardised 11-D attribute vector, whereas the
autoencoders encode 3-channel waveform windows, so input and representation change together. This experiment
keeps the input fixed: a fully connected autoencoder is trained on the same 11-D attribute vectors (same training
voxels, same convergence criterion as the window autoencoders) and its latent code is clustered with the same
algorithms (default K-Means, GMM, Ward-HC) as the raw attributes. PCA of the attribute vector to the same
size is the linear control. Latent sizes ``attribute_ae.dims`` (default 3 / 5 / 8: strong bottleneck, about the
90 % linear-variance size, and the latent size of the window autoencoders).

Outputs: ``metrics/attribute_ae.csv`` (one row per dataset x representation x latent size x algorithm x seed);
models under ``models/attribute_ae/``, predictions under ``predictions/attribute_ae/`` (atomic, resumable).
The raw-attribute rows reuse the predictions of the main comparison.
"""
from __future__ import annotations

import gc
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from .ablation import _score_sets
from .evaluation.metrics import stability
from .models import build_method
from .models.autoencoders import MLPAE, _apply, train_autoencoder
from .utils import atomic_write, ensure_dir, set_seed, timer

REP_LABELS = {"attributes": "Attributes", "pca_attr": "PCA of attributes", "ae_attr": "AE on attributes"}
TRAIN_KEYS = ("epochs", "batch_size", "lr", "weight_decay", "patience", "min_rel_delta", "val_frac")


def _valid(path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return "labels__eval" in z.files and "z_eval" in z.files
    except Exception:
        return False


def train_params(pipe) -> dict:
    """Training settings: those of the window AE (``methods.ae_kmeans``), overridden by ``attribute_ae.train``."""
    acfg = pipe.cfg.get("attribute_ae", {})
    base = {k: v for k, v in pipe.cfg["methods"].get("ae_kmeans", {}).items() if k in TRAIN_KEYS}
    base.update(acfg.get("train", {}) or {})
    return base


def _ae_model(pipe, key, P_train, dim, seed, hidden):
    """Trained attribute AE for (dataset, latent size, seed): loaded if saved, else trained and saved."""
    path = pipe.out / "models" / "attribute_ae" / key / f"ae_attr_z{dim}_seed{seed}.pt"
    torch.manual_seed(seed)
    net = MLPAE((P_train.shape[1],), dim, tuple(hidden))
    if path.exists():
        try:
            obj = torch.load(path, weights_only=False, map_location="cpu")
            net.load_state_dict(obj["state"]["state_dict"])
            net.eval()
            return net, obj.get("history", {}), False
        except Exception as e:  # truncated by an interrupted run
            pipe.log.warning(f"[{key}] attribute AE {path.name} unreadable ({e}); retraining")
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    torch.manual_seed(seed)
    net = MLPAE((P_train.shape[1],), dim, tuple(hidden))
    with timer() as t:
        hist = train_autoencoder(net, np.ascontiguousarray(P_train, np.float32), train_params(pipe), seed, kind="ae")
    hist["fit_time_s"] = t["elapsed"]
    net.eval()
    ensure_dir(path.parent)
    with atomic_write(path) as fh:
        torch.save({"state": {"state_dict": net.state_dict()}, "history": hist,
                    "params": {"latent_dim": dim, "hidden": list(hidden), **train_params(pipe)},
                    "input_shape": (int(P_train.shape[1]),)}, fh)
    pipe.log.info(f"[{key}] attribute AE z={dim} seed={seed}: {hist['epochs_run']} epochs "
                  f"(best {hist['best_epoch']}, {hist['stop_reason']}), val MSE {hist['best_val_loss']:.4f}, "
                  f"{t['elapsed']:.0f}s")
    return net, hist, True


def run_attribute_ae(pipe, datasets):
    acfg = pipe.cfg.get("attribute_ae", {})
    if not acfg.get("enabled", True):
        return None
    dims = [int(d) for d in acfg.get("dims", [3, 5, 8])]
    algs = list(acfg.get("algorithms", ["kmeans", "gmm", "agglomerative"]))
    hidden = list(acfg.get("hidden", [64, 32]))
    seeds = list(acfg.get("seeds", pipe.seeds))
    log, out = pipe.log, pipe.out
    rows = []
    for key in [k for k in acfg.get("datasets", datasets) if k in datasets]:
        ctx = pipe.prepare(key)
        snames = _score_sets(ctx)
        P = {s: ctx.fs.points(ctx.sets[s]) for s in ["train"] + snames}
        P_eval = P["eval"]
        n_attr = P["train"].shape[1]
        cells = defaultdict(list)
        pcas = {}
        for dim in dims:  # linear control: deterministic, shared by all seeds
            pca = PCA(n_components=dim, svd_solver="full").fit(P["train"])
            E = {s: (pca.transform(x) if len(x) else np.zeros((0, dim))).astype(np.float32) for s, x in P.items()}
            rec = float(np.mean((pca.inverse_transform(E["eval"]) - P_eval) ** 2))
            pcas[dim] = (E, {"recon_mse_eval": rec, "explained_variance": float(pca.explained_variance_ratio_.sum())})
        for seed in seeds:
            for alg in algs:  # raw attributes = the main-comparison method (same predictions)
                mp = pipe._pred_path(key, alg, seed)
                if not mp.exists():
                    continue
                with np.load(mp, allow_pickle=False) as z:
                    labels = {s: z[f"labels__{s}"] for s in snames}
                    fit_t = float(z["fit_time"])
                row = {"dataset": key, "representation": "attributes", "latent_dim": n_attr, "algorithm": alg,
                       "seed": seed, "fit_time_s": fit_t, "recon_mse_eval": 0.0, "explained_variance": 1.0}
                row.update(pipe._score(ctx, labels, P_eval, P_eval, pipe.k, seed))
                rows.append(row)
                cells[("attributes", n_attr, alg)].append(labels["eval"])
            for dim in dims:
                net, hist, _new = _ae_model(pipe, key, P["train"], dim, seed, hidden)
                Ea = {s: (_apply(net.encode, x) if len(x) else np.zeros((0, dim))).astype(np.float32)
                      for s, x in P.items()}
                rec_ae = float(np.mean((_apply(lambda x, m=net: m(x)[0], P_eval) - P_eval) ** 2))
                ae_info = {"recon_mse_eval": rec_ae, "epochs_run": hist.get("epochs_run", np.nan),
                           "best_epoch": hist.get("best_epoch", np.nan), "stop_reason": hist.get("stop_reason", ""),
                           "best_val_loss": hist.get("best_val_loss", np.nan),
                           "train_time_s": hist.get("fit_time_s", np.nan)}
                for rep, E, info in (("pca_attr", pcas[dim][0], pcas[dim][1]), ("ae_attr", Ea, ae_info)):
                    for alg in algs:
                        path = out / "predictions" / "attribute_ae" / key / f"{rep}_z{dim}__{alg}" / f"seed{seed}.npz"
                        if path.exists() and _valid(path):
                            with np.load(path, allow_pickle=False) as z:
                                labels = {s: z[f"labels__{s}"] for s in snames}
                                fit_t = float(z["fit_time"])
                        else:
                            set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
                            model = build_method(alg, pipe.k, seed, dict(pipe.cfg["methods"][alg], input="point"))
                            with timer() as tf:
                                model.fit(E["train"])
                            fit_t = tf["elapsed"]
                            labels = {s: (model.predict(E[s]) if len(E[s]) else np.zeros(0)).astype(np.int16)
                                      for s in snames}
                            with atomic_write(path) as fh:
                                np.savez_compressed(fh, **{f"labels__{s}": v for s, v in labels.items()},
                                                    z_eval=E["eval"], fit_time=fit_t, k=pipe.k)
                            del model
                        row = {"dataset": key, "representation": rep, "latent_dim": dim, "algorithm": alg,
                               "seed": seed, "fit_time_s": fit_t, **info}
                        row.update(pipe._score(ctx, labels, P_eval, E["eval"], pipe.k, seed))
                        rows.append(row)
                        cells[(rep, dim, alg)].append(labels["eval"])
                log.info(f"[{key}] attribute AE z={dim} seed={seed}: clustered with {', '.join(algs)}")
                del Ea, net
                gc.collect()
        for (rep, dim, alg), sets_ in cells.items():
            st = stability(sets_)
            for r in rows:
                if (r["dataset"] == key and r["representation"] == rep and r["latent_dim"] == dim
                        and r["algorithm"] == alg):
                    r.update(st)
        del ctx, P, pcas
        gc.collect()
    if not rows:
        return None
    df = pd.DataFrame(rows)
    with atomic_write(out / "metrics" / "attribute_ae.csv", "w") as fh:
        df.to_csv(fh, index=False)
    log.info(f"attribute AE: {len(df)} rows written")
    return df


# ----------------------------------------------------------------------------- summary
DETECT = {"f3": ("f1", "F3 map F1"), "volve": ("oracle_f1", "Volve oracle F1"),
          "penobscot": ("well_contrast", "Penobscot well contrast")}


def compare_to_attributes(df: pd.DataFrame, key: str, col: str) -> pd.DataFrame:
    """Each (representation, latent size, algorithm) against the raw attributes with the same algorithm,
    paired over seeds: mean difference, 95 % t interval, wins."""
    from .k_cross import _t_ci
    d = df[df.dataset == key].dropna(subset=[col]) if col in df else pd.DataFrame()
    if d.empty:
        return pd.DataFrame()
    base = d[d.representation == "attributes"].set_index(["algorithm", "seed"])[col]
    rows = []
    for (rep, dim, alg), g in d[d.representation != "attributes"].groupby(["representation", "latent_dim",
                                                                            "algorithm"]):
        b = base.reindex(pd.MultiIndex.from_arrays([[alg] * len(g), g.seed])).to_numpy()
        diff = g[col].to_numpy() - b
        ok = np.isfinite(diff)
        ci = _t_ci(diff[ok])
        rows.append({"representation": rep, "latent_dim": int(dim), "algorithm": alg,
                     "mean": float(g[col].mean()), "std": float(g[col].std()),
                     "attributes_mean": float(np.nanmean(b)) if ok.any() else np.nan,
                     "mean_diff": float(diff[ok].mean()) if ok.any() else np.nan, "ci_low": ci[0], "ci_high": ci[1],
                     "wins": int((diff[ok] > 0).sum()), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def attribute_ae_facts(df: pd.DataFrame) -> dict:
    facts = {}
    for key, (col, _lab) in DETECT.items():
        c = compare_to_attributes(df, key, col)
        if c.empty:
            continue
        d = df[df.dataset == key]
        mu = d.groupby(["representation", "latent_dim", "algorithm"])[col].mean()
        best = mu.idxmax()
        att = mu.loc["attributes"] if "attributes" in mu.index.get_level_values(0) else pd.Series(dtype=float)
        ae = c[c.representation == "ae_attr"]
        facts[key] = {"metric": col, "best": [best[0], int(best[1]), best[2]], "best_mean": float(mu.max()),
                      "attributes_best": (list(att.idxmax()) if len(att) else None),
                      "attributes_best_mean": float(att.max()) if len(att) else np.nan,
                      "ae_better": int(((ae.ci_low > 0)).sum()), "ae_worse": int(((ae.ci_high < 0)).sum()),
                      "ae_cells": int(len(ae)),
                      "ae_best": (ae.sort_values("mean", ascending=False).iloc[0][["latent_dim", "algorithm", "mean",
                                                                                     "mean_diff"]].to_dict()
                                  if len(ae) else {})}
    if "recon_mse_eval" in df:
        r = df[df.representation.isin(["pca_attr", "ae_attr"])].drop_duplicates(
            ["dataset", "representation", "latent_dim", "seed"])
        facts["recon"] = {f"{k[0]}|{k[1]}|{int(k[2])}": float(v)
                          for k, v in r.groupby(["dataset", "representation", "latent_dim"])["recon_mse_eval"]
                          .mean().items()}
    return facts
