"""AVO input for Volve (extension): does the angle dependence of the reflectivity help the clustering?

Volve has three PSDM angle stacks in PP time (EBCDIC header: near 3-17.67 deg, mid 17.67-32.34 deg, far
32.34-47 deg). The main comparison uses their mean (full-stack equivalent) so that all three surveys enter as one
post-stack volume. This experiment keeps the main training / evaluation voxels, methods and seeds and only adds the
angle information:

* AVO attributes. The stacks are normalised with the common RMS of the full-stack equivalent (relative amplitudes
  between the stacks are kept) and fitted sample by sample with the two-term Shuey approximation
  R(theta) = A + B sin^2(theta) (least squares over the three stacks; sin^2 of each stack = its mean over the angle
  range): ``avo_intercept`` A, ``avo_gradient`` B, ``avo_product`` A*B (smoothed over ``attributes.smooth_s``) and
  ``far_near_env`` = envelope(far) - envelope(near).
* Inputs compared (algorithms ``avo.algorithms``, default K-Means, GMM, Ward-HC):
  ``post`` the 11 post-stack attributes (= main comparison, predictions reused), ``post_avo`` 11 + 4 AVO attributes,
  ``avo`` the 4 AVO attributes alone, ``ae_post_avo`` an MLP autoencoder on ``post_avo`` (latent ``avo.ae_dim``,
  same training settings as the attribute AE) clustered with the same algorithms;
  ``angle_windows``: the window autoencoders ``avo.window_methods`` (default AE+K-Means, CAE+K-Means) trained on
  waveform windows of the three angle stacks instead of the post-stack channels (main predictions reused).
* Single-attribute check: the best threshold of each AVO attribute (and of the post-stack DHI score) on the
  well-path voxels (both signs, label-optimised, so an upper bound like the oracle F1).

* Uncertainty: paired differences over seeds (``avo_effects.csv``) and, because the voxels of one well are not
  independent, the block bootstrap over wells of Table 21 (same replicates) for every input x algorithm
  (``avo_bootstrap.csv``: oracle F1 minus the all-HC baseline with its 95 % interval;
  ``avo_bootstrap_parent.csv``: the same with the parent wells of the sidetracks as blocks).

Outputs: ``metrics/avo.csv`` (representation x algorithm x seed), ``metrics/avo_effects.csv`` (paired differences
across seeds), ``metrics/avo_bootstrap.csv``, ``metrics/avo_bootstrap_parent.csv``,
``metrics/avo_attribute_oracle.csv``, ``metrics/avo_summary.json``; predictions under
``predictions/avo/volve/``, models under ``models/avo/volve/`` (atomic, resumable). The angle-stack ROI is cached
once in ``cache/volve/angle_stacks_<hash>.npz``.
"""
from __future__ import annotations

import gc
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert

from .ablation import _score_sets
from .attribute_ae import train_params
from .attributes import _smooth, amplitude_rms
from .config import section_hash
from .data.volve_real import reference_rows
from .evaluation.effects import paired_effect
from .evaluation.metrics import binary_metrics, stability
from .features import FeatureSpace
from .models import build_method
from .models.autoencoders import MLPAE, _apply, train_autoencoder
from .utils import atomic_write, ensure_dir, set_seed, timer

AVO_NAMES = ["avo_intercept", "avo_gradient", "avo_product", "far_near_env"]
STACKS = ("near", "mid", "far")
STACK_CH = [f"stack_{s}" for s in STACKS]
DEFAULT_RANGES = {"near": [3.0, 17.67], "mid": [17.67, 32.34], "far": [32.34, 47.0]}
REP_LABELS = {"post": "Post-stack attributes (11)", "post_avo": "Post-stack + AVO (15)", "avo": "AVO only (4)",
              "ae_post_avo": "AE on post-stack + AVO", "post_windows": "Post-stack windows",
              "angle_windows": "Angle-stack windows"}


# ----------------------------------------------------------------------------- AVO attributes
def mean_sin2(lo_deg: float, hi_deg: float) -> float:
    """Mean of sin^2(theta) over a uniformly weighted angle range."""
    a, b = np.deg2rad(lo_deg), np.deg2rad(hi_deg)
    if b <= a:
        return float(np.sin(a) ** 2)
    return float(0.5 - (np.sin(2 * b) - np.sin(2 * a)) / (4 * (b - a)))


def shuey_fit(stacks: np.ndarray, sin2: np.ndarray):
    """Least-squares A, B of R = A + B sin^2(theta) for stacks (n_stack, ...)."""
    X = np.column_stack([np.ones_like(sin2), sin2])
    P = np.linalg.pinv(X)  # (2, n_stack)
    A = np.tensordot(P[0], stacks, axes=1)
    B = np.tensordot(P[1], stacks, axes=1)
    return A, B


def avo_attributes(stacks: np.ndarray, dt: float, sin2: np.ndarray, smooth_s: float, norm: float) -> dict:
    """stacks (3, ..., n_t) near/mid/far -> AVO attributes and the normalised stacks (float32, NaN kept)."""
    nan = np.isnan(stacks).any(axis=0)
    x = np.where(np.isnan(stacks), 0.0, stacks).astype(np.float64) / max(norm, 1e-12)
    A, B = shuey_fit(x, sin2)
    sm = max(1, int(round(smooth_s / dt)))
    env = np.abs(hilbert(x, axis=-1))
    out = {"avo_intercept": A, "avo_gradient": B, "avo_product": _smooth(A * B, sm),
           "far_near_env": env[2] - env[0]}
    out.update({c: x[i] for i, c in enumerate(STACK_CH)})
    res = {}
    for k, v in out.items():
        v = np.asarray(v, np.float32)
        v[nan] = np.nan
        res[k] = v
    return res


def _stack_paths(dcfg, vroot):
    paths = {}
    for p in dcfg["segy"]["paths"]:
        m = re.search(r"(NEAR|MID|FAR)_OFFSET", os.path.basename(p).upper())
        if m:
            paths[m.group(1).lower()] = os.path.join(vroot, p)
    missing = [s for s in STACKS if s not in paths]
    if missing:
        raise ValueError(f"AVO: angle stacks {missing} not found in datasets.volve.segy.paths")
    return paths


def load_angle_stacks(pipe, ctx) -> np.ndarray:
    """(3, n_il, n_xl, n_t) near/mid/far ROI of the main Volve cube (cached); checked against the main cube."""
    from .data.datasets import _load_3d_roi, volve_root
    dcfg = pipe.cfg["datasets"]["volve"]
    seg = dcfg["segy"]
    vroot = volve_root(dcfg, pipe.cfg["project"]["data_root"])
    h = section_hash({k: seg.get(k) for k in ("paths", "roi", "pad_t", "il_byte", "xl_byte")}, vroot, "avo1")
    path = pipe.cache / ctx.key / f"angle_stacks_{h}.npz"
    cubes = None
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                cubes = np.stack([z[s] for s in STACKS])
        except Exception as e:  # truncated by an interrupted run
            pipe.log.warning(f"[{ctx.key}] AVO: angle-stack cache unreadable ({e}); re-reading")
    if cubes is None:
        paths = _stack_paths(dcfg, vroot)
        cubes = []
        for s in STACKS:
            pipe.log.info(f"[{ctx.key}] AVO: reading the {s} stack ROI from {paths[s]}")
            with timer() as t:
                c, ils, xls, tt, _ = _load_3d_roi(paths[s], "segy", seg["roi"], seg.get("pad_t", 0.1),
                                                  seg.get("il_byte", 189), seg.get("xl_byte", 193))
            pipe.log.info(f"[{ctx.key}] AVO: {s} stack {c.shape} read in {t['elapsed']:.0f}s")
            if c.shape != ctx.ds.amp.shape or not np.allclose(ils, ctx.ds.ils) or not np.allclose(xls, ctx.ds.xls):
                raise ValueError(f"AVO: {s} stack geometry {c.shape} differs from the main cube {ctx.ds.amp.shape}")
            cubes.append(c.astype(np.float32))
        cubes = np.stack(cubes)
        ensure_dir(path.parent)
        with atomic_write(path) as fh:
            np.savez(fh, **{s: cubes[i] for i, s in enumerate(STACKS)})
    mean = np.mean(cubes, axis=0)
    ok = np.isfinite(mean) & np.isfinite(ctx.ds.amp)
    if not np.allclose(mean[ok], ctx.ds.amp[ok], rtol=1e-5, atol=1e-6 * float(np.nanstd(ctx.ds.amp))):
        raise ValueError("AVO: the mean of the angle stacks does not reproduce the main Volve cube")
    return cubes


def compute_avo_volume(pipe, ctx, cubes) -> tuple:
    acfg = pipe.cfg.get("avo", {})
    ranges = {s: acfg.get("angle_ranges_deg", DEFAULT_RANGES).get(s, DEFAULT_RANGES[s]) for s in STACKS}
    sin2 = np.array([mean_sin2(*ranges[s]) for s in STACKS])
    norm = amplitude_rms(ctx.ds.amp)  # common normalisation (the main attributes use the same RMS)
    shape = cubes.shape[1:]
    out = {n: np.empty(shape, np.float32) for n in AVO_NAMES + STACK_CH}
    step = max(1, int(1_000_000 // max(1, shape[1] * shape[2])))
    for s in range(0, shape[0], step):
        a = avo_attributes(cubes[:, s:s + step], ctx.ds.dt, sin2, pipe.cfg["attributes"].get("smooth_s", 0.02), norm)
        for n in out:
            out[n][s:s + step] = a[n]
    return out, {"angle_ranges_deg": ranges, "sin2": sin2.tolist(), "norm": norm}


# ----------------------------------------------------------------------------- models
def _valid(path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return "labels__eval" in z.files and "z_eval" in z.files
    except Exception:
        return False


def _save_pred(path, labels, z_eval, fit_t, k):
    ensure_dir(path.parent)
    with atomic_write(path) as fh:
        np.savez_compressed(fh, **{f"labels__{s}": v for s, v in labels.items()}, z_eval=z_eval,
                            fit_time=fit_t, k=k)


def _load_pred(path, snames):
    with np.load(path, allow_pickle=False) as z:
        return {s: z[f"labels__{s}"] for s in snames}, float(z["fit_time"])


def _mlp_ae(pipe, mdir, X_train, dim, seed, hidden):
    path = mdir / f"ae_post_avo_z{dim}_seed{seed}.pt"
    torch.manual_seed(seed)
    net = MLPAE((X_train.shape[1],), dim, tuple(hidden))
    if path.exists():
        try:
            obj = torch.load(path, weights_only=False, map_location="cpu")
            net.load_state_dict(obj["state"]["state_dict"])
            net.eval()
            return net, obj.get("history", {})
        except Exception as e:  # noqa: BLE001
            pipe.log.warning(f"[volve] AVO: {path.name} unreadable ({e}); retraining")
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    torch.manual_seed(seed)
    net = MLPAE((X_train.shape[1],), dim, tuple(hidden))
    with timer() as t:
        hist = train_autoencoder(net, np.ascontiguousarray(X_train, np.float32), train_params(pipe), seed, kind="ae")
    hist["fit_time_s"] = t["elapsed"]
    net.eval()
    ensure_dir(mdir)
    with atomic_write(path) as fh:
        torch.save({"state": {"state_dict": net.state_dict()}, "history": hist,
                    "params": {"latent_dim": dim, "hidden": list(hidden), **train_params(pipe)},
                    "input_shape": (int(X_train.shape[1]),)}, fh)
    pipe.log.info(f"[volve] AVO: AE on post-stack + AVO z={dim} seed={seed}: {hist['epochs_run']} epochs "
                  f"({hist['stop_reason']}), {t['elapsed']:.0f}s")
    return net, hist


def _window_model(pipe, mdir, m, seed, X_train):
    """Window autoencoder m trained on angle-stack windows (loaded if saved; the clustering head is refitted)."""
    mcfg = pipe.cfg["methods"][m]
    path = mdir / f"{m}_angle_seed{seed}.pt"
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    model = build_method(m, pipe.k, seed, mcfg)
    if path.exists():
        try:
            obj = torch.load(path, weights_only=False, map_location="cpu")
            model.net = model._make_net(tuple(obj["input_shape"]))
            model.net.load_state_dict(obj["state"]["state_dict"])
            model.net.eval()
            model.history = obj.get("history", {})
            model.recluster(X_train, pipe.k)
            return model, float(model.history.get("fit_time_s", np.nan))
        except Exception as e:  # noqa: BLE001
            pipe.log.warning(f"[volve] AVO: {path.name} unreadable ({e}); retraining")
            set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
            model = build_method(m, pipe.k, seed, mcfg)
    with timer() as t:
        model.fit(X_train)
    hist = model.history if isinstance(model.history, dict) else {}
    ensure_dir(mdir)
    with atomic_write(path) as fh:
        torch.save({"state": model.state(), "history": hist, "params": mcfg,
                    "input_shape": tuple(X_train.shape[1:])}, fh)
    pipe.log.info(f"[volve] AVO: {m} on angle-stack windows seed={seed}: {hist.get('epochs_run', '?')} epochs "
                  f"({hist.get('stop_reason', '')}), {t['elapsed']:.0f}s")
    return model, t["elapsed"]


def _predict_sets(fn, sets, snames, chunk=100_000):
    out = {}
    for s in snames:
        idx = sets[s]
        out[s] = (np.concatenate([np.asarray(fn(idx[i:i + chunk])) for i in range(0, len(idx), chunk)])
                  if len(idx) else np.zeros(0)).astype(np.int16)
    return out


# ----------------------------------------------------------------------------- single-attribute oracle
def threshold_oracle(v: np.ndarray, true: np.ndarray, n_q: int = 99) -> dict:
    """Best F1 of 'v >= thr' or 'v <= thr' over the quantile thresholds of v (label-optimised upper bound)."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    v, true = v[ok], np.asarray(true, bool)[ok]
    best = {"f1": 0.0, "threshold": np.nan, "sign": "", "flagged_frac": np.nan}
    for thr in np.unique(np.quantile(v, np.linspace(0.01, 0.99, n_q))):
        for sign, pred in ((">=", v >= thr), ("<=", v <= thr)):
            f = binary_metrics(pred, true)["f1"]
            if f > best["f1"]:
                best = {"f1": float(f), "threshold": float(thr), "sign": sign, "flagged_frac": float(pred.mean())}
    return best


# ----------------------------------------------------------------------------- stage
def avo_well_bootstrap(pipe, ctx, key: str = "volve") -> pd.DataFrame | None:
    """Block bootstrap over wells (as Table 21, same replicates) of every AVO input x algorithm and of the post-stack
    references, from the stored well-path labels; writes ``metrics/avo_bootstrap.csv`` (returned) and, with the
    parent wells as blocks, ``metrics/avo_bootstrap_parent.csv``."""
    from .volve_wells import parent_well_ids, well_block_bootstrap
    acfg, ref = pipe.cfg.get("avo", {}), ctx.ds.reference or {}
    wp = ctx.sets["wellpath"].astype(np.int64)
    rows_ref = reference_rows(ref, wp)
    true = ref["label"][rows_ref] == ref.get("hc_class", 2)
    well = ref["well"][rows_ref].astype(int)
    algs = list(acfg.get("algorithms", ["kmeans", "gmm", "agglomerative"]))
    wmethods = [m for m in acfg.get("window_methods", ["ae_kmeans", "cae_kmeans"]) if m in pipe.cfg["methods"]]
    seeds = list(acfg.get("seeds", pipe.seeds))
    pdir = pipe.out / "predictions" / "avo" / key
    paths = {("post", a): [pipe._pred_path(key, a, s) for s in seeds] for a in algs}
    paths.update({(r, a): [pdir / f"{r}__{a}" / f"seed{s}.npz" for s in seeds]
                  for r in ("post_avo", "avo", "ae_post_avo") for a in algs})
    paths.update({("post_windows", m): [pipe._pred_path(key, m, s) for s in seeds] for m in wmethods})
    paths.update({("angle_windows", m): [pdir / f"angle_windows__{m}" / f"seed{s}.npz" for s in seeds]
                  for m in wmethods})
    groups = {}
    for (rep, alg), ps in paths.items():
        for p in ps:
            if p.exists():
                with np.load(p, allow_pickle=False) as z:
                    groups.setdefault(f"{rep}|{alg}", []).append((z["labels__wellpath"], int(z["k"])))
    if not groups:
        return None
    vcfg = pipe.cfg.get("volve_wells", {})
    res = {}
    for name, blocks in (("avo_bootstrap", well), ("avo_bootstrap_parent", parent_well_ids(ref, well))):
        bs = well_block_bootstrap(true, blocks, groups, int(vcfg.get("n_bootstrap", 2000)),
                                  int(vcfg.get("bootstrap_seed", 0)))
        sp = bs.method.str.split("|", n=1, expand=True)
        bs.insert(0, "representation", sp[0].where(bs.method != "__baseline__", "__baseline__"))
        bs.insert(1, "algorithm", sp[1] if sp.shape[1] > 1 else "")
        with atomic_write(pipe.out / "metrics" / f"{name}.csv", "w") as fh:
            bs.to_csv(fh, index=False)
        res[name] = bs
    return res["avo_bootstrap"]


def run_avo(pipe, datasets):
    acfg = pipe.cfg.get("avo", {})
    key = acfg.get("dataset", "volve")
    if not acfg.get("enabled", True) or key not in datasets:
        return None
    if pipe.cfg["datasets"].get(key, {}).get("mode", "segy") != "segy":
        return None
    log, out = pipe.log, pipe.out
    ctx = pipe.prepare(key)
    ref = ctx.ds.reference or {}
    if ref.get("type") != "well_logs":
        return None
    cubes = load_angle_stacks(pipe, ctx)
    with timer() as t:
        vol, avo_info = compute_avo_volume(pipe, ctx, cubes)
    del cubes
    gc.collect()
    log.info(f"[{key}] AVO attributes computed ({t['elapsed']:.0f}s); sin^2 near/mid/far "
             + "/".join(f"{x:.3f}" for x in avo_info["sin2"]))
    attrs = dict(ctx.attrs)
    attrs.update(vol)
    post_names = list(ctx.fs.point_names)
    fcfg = dict(pipe.cfg["features"])
    fcfg["window"] = dict(fcfg["window"], channels=STACK_CH)
    fs = FeatureSpace(ctx.ds, attrs, fcfg, dict(pipe.cfg["attributes"], list=post_names + AVO_NAMES))
    fs.fit(ctx.sets["train"])
    snames = _score_sets(ctx)
    P_eval = ctx.fs.points(ctx.sets["eval"])  # main 11-D space: DHI rule and shared internal metrics
    X = {s: fs.points(ctx.sets[s]) for s in ["train"] + snames}
    for s, x in X.items():
        if len(x) and not np.isfinite(x).all():
            raise ValueError(f"AVO: non-finite AVO attributes in the {s} voxels")
    n_post = len(post_names)
    algs = list(acfg.get("algorithms", ["kmeans", "gmm", "agglomerative"]))
    seeds = list(acfg.get("seeds", pipe.seeds))
    dim = int(acfg.get("ae_dim", 8))
    hidden = list(acfg.get("ae_hidden", [64, 32]))
    wmethods = [m for m in acfg.get("window_methods", ["ae_kmeans", "cae_kmeans"]) if m in pipe.cfg["methods"]]
    pdir = out / "predictions" / "avo" / key
    mdir = out / "models" / "avo" / key
    rows, cells = [], {}

    def add(rep, alg, seed, labels, z_eval, fit_t, extra=None):
        row = {"dataset": key, "representation": rep, "algorithm": alg, "seed": seed, "fit_time_s": fit_t,
               **(extra or {})}
        row.update(pipe._score(ctx, labels, P_eval, z_eval, pipe.k, seed))
        rows.append(row)
        cells.setdefault((rep, alg), []).append(labels["eval"])

    for seed in seeds:
        for alg in algs:  # post-stack attributes = the main comparison
            mp = pipe._pred_path(key, alg, seed)
            if mp.exists():
                labels, fit_t = _load_pred(mp, snames)
                add("post", alg, seed, labels, P_eval, fit_t, {"n_inputs": n_post})
        Z = {"post_avo": X, "avo": {s: x[:, n_post:] for s, x in X.items()}}
        net, hist = _mlp_ae(pipe, mdir, X["train"], dim, seed, hidden)
        Z["ae_post_avo"] = {s: (_apply(net.encode, x) if len(x) else np.zeros((0, dim))).astype(np.float32)
                            for s, x in X.items()}
        ae_extra = {"epochs_run": hist.get("epochs_run", np.nan), "stop_reason": hist.get("stop_reason", ""),
                    "train_time_s": hist.get("fit_time_s", np.nan)}
        del net
        for rep, E in Z.items():
            for alg in algs:
                path = pdir / f"{rep}__{alg}" / f"seed{seed}.npz"
                if path.exists() and _valid(path):
                    labels, fit_t = _load_pred(path, snames)
                else:
                    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
                    model = build_method(alg, pipe.k, seed, dict(pipe.cfg["methods"][alg], input="point"))
                    with timer() as tf:
                        model.fit(E["train"])
                    fit_t = tf["elapsed"]
                    labels = {s: (model.predict(E[s]) if len(E[s]) else np.zeros(0)).astype(np.int16)
                              for s in snames}
                    _save_pred(path, labels, E["eval"], fit_t, pipe.k)
                    del model
                extra = {"n_inputs": E["train"].shape[1], **(ae_extra if rep == "ae_post_avo" else {})}
                add(rep, alg, seed, labels, E["eval"], fit_t, extra)
        log.info(f"[{key}] AVO seed={seed}: point inputs clustered with {', '.join(algs)}")
        del Z
        gc.collect()
        for m in wmethods:  # window autoencoders: post-stack channels (main) vs angle-stack amplitudes
            mp = pipe._pred_path(key, m, seed)
            if mp.exists():
                labels, fit_t = _load_pred(mp, snames)
                add("post_windows", m, seed, labels, None, fit_t)
            path = pdir / f"angle_windows__{m}" / f"seed{seed}.npz"
            if path.exists() and _valid(path):
                labels, fit_t = _load_pred(path, snames)
                with np.load(path, allow_pickle=False) as z:
                    z_eval = z["z_eval"]
            else:
                model, fit_t = _window_model(pipe, mdir, m, seed, fs.windows(ctx.sets["train"]))
                labels = _predict_sets(lambda idx: model.predict(fs.windows(idx)), ctx.sets, snames)
                z_eval = model.embed(fs.windows(ctx.sets["eval"])).astype(np.float32)
                _save_pred(path, labels, z_eval, fit_t, pipe.k)
                del model
                gc.collect()
            add("angle_windows", m, seed, labels, z_eval, fit_t)
    for (rep, alg), lab in cells.items():
        st = stability(lab)
        for r in rows:
            if r["representation"] == rep and r["algorithm"] == alg:
                r.update(st)
    df = pd.DataFrame(rows)
    with atomic_write(out / "metrics" / "avo.csv", "w") as fh:
        df.to_csv(fh, index=False)
    # paired differences across seeds
    scfg = pipe.cfg.get("statistics", {})
    margin, conf = float(scfg.get("equivalence_margin", 0.05)), float(scfg.get("confidence", 0.95))
    comps = [(a, "post", alg) for a in ("post_avo", "avo", "ae_post_avo") for alg in algs]
    comps += [("angle_windows", "post_windows", m) for m in wmethods]
    eff = []
    for a, b, alg in comps:
        A = df[(df.representation == a) & (df.algorithm == alg)].set_index("seed")
        B = df[(df.representation == b) & (df.algorithm == alg)].set_index("seed")
        common = A.index.intersection(B.index)
        for metric in ("oracle_f1", "f1", "ari"):
            if metric not in df:
                continue
            e = paired_effect(A.loc[common, metric].to_numpy(), B.loc[common, metric].to_numpy(), margin, conf)
            eff.append({"comparison": f"{a} - {b}", "algorithm": alg, "metric": metric, **e})
    eff = pd.DataFrame(eff)
    with atomic_write(out / "metrics" / "avo_effects.csv", "w") as fh:
        eff.to_csv(fh, index=False)
    # single-attribute threshold oracle on the well path
    wp = ctx.sets["wellpath"]
    true = ref["label"][reference_rows(ref, wp)] == ref.get("hc_class", 2)
    i, j, k = wp[:, 0], wp[:, 1], wp[:, 2]
    orows = []
    n_q = int(acfg.get("oracle_quantiles", 99))
    for n in AVO_NAMES:
        orows.append({"attribute": n, **threshold_oracle(vol[n][i, j, k], true, n_q)})
    orows.append({"attribute": "dhi_score (post-stack)", **threshold_oracle(pipe.dhi_score(ctx, ctx.fs.points(wp)),
                                                                            true, n_q)})
    p = float(true.mean())
    base = 2 * p / (1 + p) if p > 0 else 0.0
    orc = pd.DataFrame(orows)
    orc["baseline_f1"] = base
    with atomic_write(out / "metrics" / "avo_attribute_oracle.csv", "w") as fh:
        orc.to_csv(fh, index=False)
    g = df.groupby(["representation", "algorithm"])["oracle_f1"].mean()
    summary = {"dataset": key, "n_wellpath_voxels": int(len(wp)), "hc_prevalence": p, "all_hc_baseline_f1": base,
               "avo": {k_: (v.tolist() if isinstance(v, np.ndarray) else v) for k_, v in avo_info.items()},
               "attributes": AVO_NAMES, "algorithms": algs, "window_methods": wmethods, "seeds": seeds,
               "ae_dim": dim, "oracle_f1_mean": {f"{r}|{a}": float(v) for (r, a), v in g.items()},
               "best": {"representation": g.idxmax()[0], "algorithm": g.idxmax()[1], "oracle_f1": float(g.max())}
               if len(g) else None,
               "n_above_baseline": int((g > base).sum()), "n_cells": int(len(g))}
    try:  # voxels of one well are dependent: block bootstrap over wells (as Table 21)
        bs = avo_well_bootstrap(pipe, ctx, key)
        if bs is not None:
            b = bs[bs.method != "__baseline__"].sort_values("oracle_f1", ascending=False).head(3)
            summary["well_bootstrap"] = {
                "n_significant_above_baseline": int((bs.diff_ci_low > 0).sum()),
                "top": [{"representation": r.representation, "algorithm": r.algorithm, "oracle_f1": r.oracle_f1,
                         "diff": r.diff, "diff_ci": [r.diff_ci_low, r.diff_ci_high], "p_above": r.p_above}
                        for r in b.itertuples()]}
    except Exception as e:  # noqa: BLE001
        log.warning(f"[{key}] AVO well bootstrap failed: {e!r}")
    with open(out / "metrics" / "avo_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    log.info(f"[{key}] AVO: {len(df)} rows; all-HC baseline {base:.3f}; best oracle F1 "
             + (f"{summary['best']['representation']}/{summary['best']['algorithm']} {summary['best']['oracle_f1']:.3f}"
                if summary["best"] else "-") + "; post_avo - post: " +
             ", ".join(f"{r.algorithm} {r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
                       for r in eff[(eff.comparison == "post_avo - post") & (eff.metric == "oracle_f1")].itertuples()))
    return df
