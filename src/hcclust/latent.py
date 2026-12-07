"""Latent-dimension sensitivity of the autoencoder methods.

For AE+K-Means, CAE+K-Means and VAE+GMM the latent size is varied (``latent_sensitivity.dims``, default
8 / 16 / 32) with everything else unchanged: same training voxels, same convergence criterion, same k and
seeds. Each latent code is clustered with the method's own algorithm (K-Means or GMM head) and, in
addition, with Ward-HC (``extra_algorithms``) to check whether the AE latent x Ward-HC result of the
ablation holds at other latent sizes. The main-comparison models are reused for the main latent size.

Epoch cap: ``latent_sensitivity.max_epochs`` (optional) raises the cap of the latent-size trainings (other
than the main size) above the method's ``epochs``. A saved model that stopped at a lower cap
(``stop_reason == "max_epochs"``) is then retrained from scratch with the same seed; its old model, predictions
and the old ``latent_sensitivity.csv`` are first copied to ``<output>/archive/latent_cap<old cap>/``. Training
uses no learning-rate schedule, so the cap does not change the trajectory before it is reached: runs that
early-stopped below the old cap would end identically and are kept.

Outputs: ``metrics/latent_sensitivity.csv`` (one row per dataset x method x latent size x algorithm x seed),
predictions under ``predictions/latent/`` and models under ``models/latent/`` (atomic, resumable).
"""
from __future__ import annotations

import gc
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from .ablation import _score_sets
from .evaluation.metrics import stability
from .models import build_method
from .utils import atomic_write, ensure_dir, set_seed, timer

DEFAULT_ALG = {"ae_kmeans": "kmeans", "cae_kmeans": "kmeans", "vae_gmm": "gmm"}


def _valid(path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return "labels__eval" in z.files and "z_eval" in z.files
    except Exception:
        return False


def _hist_summary(hist: dict) -> dict:
    h = hist or {}
    return {"epochs_run": h.get("epochs_run", np.nan), "best_epoch": h.get("best_epoch", np.nan),
            "stop_reason": h.get("stop_reason", ""), "best_val_loss": h.get("best_val_loss", np.nan),
            "max_epochs": h.get("max_epochs", np.nan)}


def _capped_below(path, cap) -> int:
    """Old cap of a saved latent model that stopped at its epoch cap below ``cap`` (0: keep the model)."""
    if not cap or not path.exists():
        return 0
    try:
        h = torch.load(path, weights_only=False, map_location="cpu").get("history", {}) or {}
    except Exception:
        return 0
    old = int(h.get("max_epochs", 0) or 0)
    return old if h.get("stop_reason") == "max_epochs" and 0 < old < int(cap) else 0


def _archive_capped(out, key, m, dim, seed, mpath, paths, old_cap) -> None:
    """Copy a capped latent model, its predictions and (once) the current metrics to archive/latent_cap<old>."""
    arch = out / "archive" / f"latent_cap{old_cap}"
    items = [(mpath, arch / "models" / "latent" / key / mpath.name),
             (out / "metrics" / "latent_sensitivity.csv", arch / "metrics" / "latent_sensitivity.csv")]
    items += [(p, arch / "predictions" / "latent" / key / p.parent.name / p.name) for p in paths.values()]
    for src, dst in items:
        if src.exists() and not dst.exists():  # keep the oldest copy
            ensure_dir(dst.parent)
            shutil.copy2(src, dst)


def _load_model(pipe, m, seed, dim, path):
    """Rebuild an autoencoder clusterer from a saved .pt (network only; the head is refitted by the caller)."""
    obj = torch.load(path, weights_only=False, map_location="cpu")
    mcfg = dict(pipe.cfg["methods"][m], latent_dim=dim)
    model = build_method(m, pipe.k, seed, mcfg)
    model.net = model._make_net(tuple(obj["input_shape"]))
    model.net.load_state_dict(obj["state"]["state_dict"])
    model.net.eval()
    model.history = obj.get("history", {})
    return model


def run_latent_sensitivity(pipe, datasets):
    lcfg = pipe.cfg.get("latent_sensitivity", {})
    if not lcfg.get("enabled", True):
        return None
    dims = [int(d) for d in lcfg.get("dims", [8, 16, 32])]
    methods = [m for m in lcfg.get("methods", list(DEFAULT_ALG)) if m in DEFAULT_ALG]
    extra = [a for a in lcfg.get("extra_algorithms", ["agglomerative"])]
    seeds = list(lcfg.get("seeds", pipe.seeds))
    cap = int(lcfg.get("max_epochs", 0) or 0)  # optional higher epoch cap for the latent-size trainings
    log, out = pipe.log, pipe.out
    rows = []
    for key in [k for k in lcfg.get("datasets", datasets) if k in datasets]:
        ctx = pipe.prepare(key)
        P_eval = ctx.fs.points(ctx.sets["eval"])
        snames = _score_sets(ctx)
        cells = defaultdict(list)
        for seed in seeds:
            for m in methods:
                base_dim = int(pipe.cfg["methods"][m].get("latent_dim", 8))
                algs = [DEFAULT_ALG[m]] + [a for a in extra if a != DEFAULT_ALG[m]]
                for dim in dims:
                    paths = {a: out / "predictions" / "latent" / key / f"{m}_z{dim}__{a}" / f"seed{seed}.npz"
                             for a in algs}
                    todo = [a for a in algs if not (paths[a].exists() and _valid(paths[a]))]
                    hist, fit_t, model = {}, np.nan, None
                    lpath = out / "models" / "latent" / key / f"{m}_z{dim}_seed{seed}.pt"
                    old_cap = _capped_below(lpath, cap) if dim != base_dim else 0
                    if old_cap:  # stopped at the old cap: archive, then retrain with the higher cap
                        _archive_capped(out, key, m, dim, seed, lpath, paths, old_cap)
                        log.info(f"[{key}] latent {m} z={dim} seed={seed}: stopped at the {old_cap}-epoch cap, "
                                 f"retrained with cap {cap}")
                        lpath.unlink()
                        for p_ in paths.values():
                            p_.unlink(missing_ok=True)
                        todo = list(algs)
                    if dim == base_dim:  # main-comparison model of the same seed
                        mpath = out / "models" / key / f"{m}_seed{seed}.pt"
                        main_pred = pipe._pred_path(key, m, seed)
                        if mpath.exists():
                            hist = torch.load(mpath, weights_only=False, map_location="cpu").get("history", {})
                        if main_pred.exists():
                            with np.load(main_pred, allow_pickle=False) as z:
                                fit_t = float(z["fit_time"])
                        if todo:
                            model = _load_model(pipe, m, seed, dim, mpath)
                    elif todo:
                        mpath = ensure_dir(out / "models" / "latent" / key) / f"{m}_z{dim}_seed{seed}.pt"
                        if mpath.exists():
                            try:
                                model = _load_model(pipe, m, seed, dim, mpath)
                                hist = model.history
                                fit_t = float(hist.get("fit_time_s", np.nan))
                            except Exception:
                                model = None
                        if model is None:
                            set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
                            mcfg = dict(pipe.cfg["methods"][m], latent_dim=dim)
                            if cap > int(mcfg.get("epochs", 0)):
                                mcfg["epochs"] = cap
                            model = build_method(m, pipe.k, seed, mcfg)
                            X = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
                            with timer() as tf:
                                model.fit(X)
                            fit_t = tf["elapsed"]
                            hist = dict(model.history, fit_time_s=fit_t)
                            with atomic_write(mpath) as fh:
                                torch.save({"state": model.state(), "history": hist,
                                            "params": mcfg,
                                            "input_shape": tuple(X.shape[1:])}, fh)
                            log.info(f"[{key}] latent {m} z={dim} seed={seed} fit={fit_t:.1f}s "
                                     f"epochs={hist.get('epochs_run')} ({hist.get('stop_reason')})")
                    else:  # all predictions exist: read the training summary from the saved model
                        mpath = out / "models" / "latent" / key / f"{m}_z{dim}_seed{seed}.pt"
                        if mpath.exists():
                            hist = torch.load(mpath, weights_only=False, map_location="cpu").get("history", {})
                            fit_t = float(hist.get("fit_time_s", np.nan))
                    if todo:
                        Xtr = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
                        E = {s: model.embed(ctx.fs.inputs(model.input_kind, ctx.sets[s])).astype(np.float32)
                             for s in ["train"] + snames}
                        for a in todo:
                            if a == DEFAULT_ALG[m] and dim == base_dim:  # identical to the main method
                                with np.load(pipe._pred_path(key, m, seed), allow_pickle=False) as z:
                                    labels = {s: z[f"labels__{s}"] for s in snames}
                            elif a == DEFAULT_ALG[m]:  # the method's own head (K-Means / GMM)
                                if not hasattr(model, "head"):
                                    model._fit_head(Xtr)
                                labels = {s: model.head.predict(E[s]).astype(np.int16) if len(E[s])
                                          else np.zeros(0, np.int16) for s in snames}
                            else:  # another algorithm on the same latent code
                                set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
                                alg = build_method(a, pipe.k, seed, dict(pipe.cfg["methods"][a], input="point"))
                                alg.fit(E["train"])
                                labels = {s: (alg.predict(E[s]) if len(E[s]) else np.zeros(0)).astype(np.int16)
                                          for s in snames}
                            with atomic_write(paths[a]) as fh:
                                np.savez_compressed(fh, **{f"labels__{s}": v for s, v in labels.items()},
                                                    z_eval=E["eval"], fit_time=fit_t, k=pipe.k)
                    for a in algs:
                        with np.load(paths[a], allow_pickle=False) as z:
                            labels = {s: z[f"labels__{s}"] for s in snames}
                            z_eval = z["z_eval"]
                        row = {"dataset": key, "method": m, "latent_dim": dim, "algorithm": a, "seed": seed,
                               "main_latent_dim": base_dim, "fit_time_s": fit_t, **_hist_summary(hist)}
                        row.update(pipe._score(ctx, labels, P_eval, z_eval, pipe.k, seed))
                        rows.append(row)
                        cells[(m, dim, a)].append(labels["eval"])
                    del model
                    gc.collect()
        for (m, dim, a), sets_ in cells.items():
            st = stability(sets_)
            for r in rows:
                if r["dataset"] == key and r["method"] == m and r["latent_dim"] == dim and r["algorithm"] == a:
                    r.update(st)
        del ctx
        gc.collect()
    df = pd.DataFrame(rows)
    with atomic_write(out / "metrics" / "latent_sensitivity.csv", "w") as fh:
        df.to_csv(fh, index=False)
    log.info(f"latent sensitivity: {len(df)} rows written")
    return df


def convergence_table(out, methods=("ae_kmeans", "cae_kmeans", "vae_gmm", "dec")) -> pd.DataFrame:
    """Training summary of the saved main-comparison autoencoder models (one row per dataset x method x seed)."""
    rows = []
    for p in sorted((out / "models").glob("*/*.pt")):
        key = p.parent.name
        if "_snr" in key or key == "latent":
            continue
        m, _, seed = p.stem.rpartition("_seed")
        if m not in methods:
            continue
        try:
            h = torch.load(p, weights_only=False, map_location="cpu").get("history", {}) or {}
        except Exception:
            continue
        row = {"dataset": key, "method": m, "seed": int(seed)}
        if m == "dec":
            dec = h.get("dec", {})
            dl = dec.get("delta_label", [])
            row.update({"epochs_run": len(dec.get("kl", [])), "max_epochs": dec.get("max_epochs", np.nan),
                        "stop_reason": dec.get("stop_reason", "converged" if dl and dl[-1] < 1e-3 else "max_epochs"),
                        "final_label_change": dl[-1] if dl else np.nan})
        else:
            vl = h.get("val_loss", [])
            row.update({"epochs_run": h.get("epochs_run", len(vl)),
                        "best_epoch": h.get("best_epoch", int(np.argmin(vl)) + 1 if vl else np.nan),
                        "max_epochs": h.get("max_epochs", np.nan),
                        "stop_reason": h.get("stop_reason", "max_epochs" if len(vl) >= 60 else "early_stop"),
                        "best_val_loss": h.get("best_val_loss", np.nan)})
        rows.append(row)
    return pd.DataFrame(rows)
