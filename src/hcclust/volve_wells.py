"""Volve well-path robustness.

1. Mis-tie sensitivity. Even with survey-based positions the time-depth tie (picks) and the bin assignment can be
   off by a sample or a trace (and by more with ``trajectory: picks``). Every method is re-fitted
   deterministically (same seed, same voxels; the refit reproduces the stored labels, which is checked) and labels
   the well-path voxels shifted by ``volve_wells.time_shifts`` samples and ``lateral_shifts`` traces; the CPI class
   stays with the original voxel. Oracle and rule-based HC F1 are recomputed for every shift.
2. Dependence between voxels of one well. Voxels along the same well are not independent, so the uncertainty of
   the oracle F1 is estimated with a block bootstrap over wells (wells resampled with replacement, the oracle
   cluster choice repeated in every replicate) and a leave-one-well-out range. The all-HC prevalence baseline is
   resampled with the same wells, giving an interval for the difference to the baseline. Several wellbores are
   sidetracks of one well, so the bootstrap is repeated with the parent wells as blocks (``parent_well``).

3. Time-depth check. The stage first runs ``volve_checkshots`` (program TWT vs checkshot / VSP TWT for the CPI
   wells that have one), which bounds the realistic size of the time mis-tie tested in 1.

Outputs: ``metrics/volve_wells.csv`` (method x seed x shift), ``metrics/volve_bootstrap.csv`` (method),
``metrics/volve_bootstrap_parent.csv`` (the same with parent wells as blocks) and
``metrics/volve_checkshots.csv`` / ``.json``.
"""
from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data.volve_real import reference_rows
from .evaluation.metrics import binary_metrics, hc_cluster_id, oracle_best_cluster
from .features import valid_center_mask
from .models import build_method
from .utils import atomic_write, set_seed, timer


def fitted_model(pipe, ctx, m, seed):
    """Method m (seed) at the main k, exactly as in the main comparison (deterministic refit of the conventional
    methods, saved network + refitted head of the autoencoders, IDEC from its saved state), or None."""
    from .latent import _load_model
    mcfg = pipe.cfg["methods"][m]
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    if m == "dec":
        path = pipe.out / "models" / ctx.key / f"dec_seed{seed}.pt"
        if not path.exists():
            return None
        obj = torch.load(path, weights_only=False, map_location="cpu")
        model = build_method("dec", pipe.k, seed, mcfg)
        model.net = model._make_net(tuple(obj["input_shape"]))
        model.net.load_state_dict(obj["state"]["state_dict"])
        model.net.eval()
        model.mu = nn.Parameter(torch.tensor(np.asarray(obj["state"]["centers"]), dtype=torch.float32))
        return model
    if mcfg.get("family") == "autoencoder":
        path = pipe.out / "models" / ctx.key / f"{m}_seed{seed}.pt"
        if not path.exists():
            return None
        model = _load_model(pipe, m, seed, int(mcfg.get("latent_dim", 8)), path)
        model.recluster(ctx.fs.windows(ctx.sets["train"]), pipe.k)
        return model
    model = build_method(m, pipe.k, seed, mcfg)
    model.fit(ctx.fs.inputs(model.input_kind, ctx.sets["train"]))
    return model


def _predictor(pipe, ctx, m, seed):
    """Callable idx -> labels of method m (seed), fitted exactly as in the main comparison, or None."""
    model = fitted_model(pipe, ctx, m, seed)
    if model is None:
        return None
    kind = getattr(model, "input_kind", "point")
    return lambda idx: model.predict(ctx.fs.inputs(kind, idx))


def _shifts(cfg):
    out = [("0", (0, 0, 0))]
    for s in cfg.get("time_shifts", [-2, -1, 1, 2]):
        out.append((f"t{int(s):+d}", (0, 0, int(s))))
    for di, dj in cfg.get("lateral_shifts", [[1, 0], [-1, 0], [0, 1], [0, -1]]):
        out.append(((f"il{int(di):+d}" if di else f"xl{int(dj):+d}"), (int(di), int(dj), 0)))
    return out


def _combos(k):
    rows = []
    for r in (1, 2):
        for c in itertools.combinations(range(k), r):
            v = np.zeros(k)
            v[list(c)] = 1
            rows.append(v)
    return np.array(rows)


def _oracle_from_counts(counts, M):
    """counts (..., k, 2) [non-HC, HC] -> best F1 over the cluster unions in M (n_combo, k)."""
    hc, non = counts[..., 1], counts[..., 0]
    tp = hc @ M.T
    fp = non @ M.T
    fn = hc.sum(-1, keepdims=True) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f1.max(-1)


def parent_well(name: str) -> str:
    """Parent well of a wellbore name: the sidetrack / technical suffix is dropped (15/9-F-11 T2 -> 15/9-F-11,
    15/9-19 BT2 -> 15/9-19). Names of another form are returned unchanged."""
    m = re.match(r"((?:\d+/\d+-)?(?:[A-Z]-)?\d+)(?![\d/])", str(name).strip())
    return m.group(1) if m else str(name)


def parent_well_ids(ref: dict, well) -> np.ndarray:
    """Parent-well id per voxel from the wellbore ids ``well`` (indices into ``ref['wells']``)."""
    parents = [parent_well(w["name"]) for w in ref["wells"]]
    ids = {p: i for i, p in enumerate(sorted(set(parents)))}
    return np.array([ids[p] for p in parents])[np.asarray(well, int)]


def well_block_bootstrap(true, well, groups: dict, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Block bootstrap over wells of the oracle HC F1 (Tables 21 and 23).

    ``true``: HC flag per well-path voxel, ``well``: well id per voxel, ``groups``: {name: [(labels, k), ...]}
    with one entry per seed (labels of the same voxels). Wells are resampled with replacement (the oracle cluster
    choice is repeated in every replicate, seeds averaged per replicate); the all-HC prevalence baseline is
    resampled with the same wells, so ``diff_ci_*`` is the interval of the difference to it. Also the
    leave-one-well-out range. The same ``seed`` gives the same replicates for every call (comparable tables).
    """
    true = np.asarray(true, bool)
    well = np.asarray(well)
    rng = np.random.default_rng(int(seed))
    B = int(n_boot)
    wells = np.unique(well)
    nw = len(wells)
    W = rng.multinomial(nw, np.full(nw, 1.0 / nw), size=B).astype(float)          # (B, n_wells)
    Wl = 1.0 - np.eye(nw)                                                           # leave one well out
    wi = np.searchsorted(wells, well)
    base_counts = np.zeros((nw, 2))
    np.add.at(base_counts, (wi, true.astype(int)), 1)

    def base_f1(Wm):
        c = Wm @ base_counts
        p = c[:, 1] / np.maximum(c.sum(1), 1)
        return 2 * p / (1 + p)

    base_b, base_full, base_l = base_f1(W), float(base_f1(np.ones((1, nw)))[0]), base_f1(Wl)
    out = []
    by_m = {}
    for m, lst in groups.items():
        for lw, k in lst:
            C = np.zeros((nw, k, 2))
            np.add.at(C, (wi, np.asarray(lw).astype(int), true.astype(int)), 1)
            M = _combos(k)
            f = lambda Wm: _oracle_from_counts(np.einsum("bw,wkc->bkc", Wm, C), M)  # noqa: E731
            by_m.setdefault(m, []).append((f(W), float(f(np.ones((1, nw)))[0]), f(Wl)))
    for m, lst in by_m.items():
        fb = np.mean([x[0] for x in lst], axis=0)
        ff = float(np.mean([x[1] for x in lst]))
        fl = np.mean([x[2] for x in lst], axis=0)
        d = fb - base_b
        out.append({"method": m, "n_seeds": len(lst), "oracle_f1": ff, "ci_low": float(np.quantile(fb, 0.025)),
                    "ci_high": float(np.quantile(fb, 0.975)), "diff": ff - base_full,
                    "diff_ci_low": float(np.quantile(d, 0.025)), "diff_ci_high": float(np.quantile(d, 0.975)),
                    "p_above": float(np.mean(d > 0)), "lowo_min": float(fl.min()), "lowo_max": float(fl.max())})
    out.append({"method": "__baseline__", "n_seeds": 0, "oracle_f1": base_full,
                "ci_low": float(np.quantile(base_b, 0.025)), "ci_high": float(np.quantile(base_b, 0.975)),
                "diff": 0.0, "diff_ci_low": np.nan, "diff_ci_high": np.nan, "p_above": np.nan,
                "lowo_min": float(base_l.min()), "lowo_max": float(base_l.max())})
    bs = pd.DataFrame(out)
    bs["n_wells"], bs["n_voxels"], bs["n_bootstrap"] = nw, int(len(true)), B
    return bs


def run_volve_wells(pipe, datasets):
    vcfg = pipe.cfg.get("volve_wells", {})
    if not vcfg.get("enabled", True) or "volve" not in datasets:
        return None
    ctx = pipe.prepare("volve")
    ref = ctx.ds.reference or {}
    if ref.get("type") != "well_logs":
        return None
    log = pipe.log
    try:  # independent time-depth check with checkshots / VSP (does not change the reference)
        from .volve_checkshots import run_volve_checkshots
        run_volve_checkshots(pipe, ctx)
    except Exception as e:  # noqa: BLE001
        log.warning(f"[volve] checkshot check failed: {e!r}")
    wp = ctx.sets["wellpath"].astype(np.int64)
    rows_ref = reference_rows(ref, wp)
    true = ref["label"][rows_ref] == ref.get("hc_class", 2)
    well = ref["well"][rows_ref].astype(int)
    vmask = valid_center_mask(ctx.ds, ctx.fs.h)
    shape = vmask.shape
    shifted = {}
    for name, (di, dj, dk) in _shifts(vcfg):
        idx = wp + np.array([di, dj, dk])
        ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
        ok[ok] &= vmask[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        shifted[name] = (idx[ok], ok)
    E = ctx.sets["eval"]
    dhi = pipe.dhi_score(ctx, ctx.fs.points(E))
    rows = []
    stored = {}
    methods = [m for m in vcfg.get("methods", pipe.enabled_methods()) if m in pipe.cfg["methods"]]
    for m in methods:
        for seed in pipe.seeds:
            p = pipe._pred_path("volve", m, seed)
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                le, lw, k = z["labels__eval"], z["labels__wellpath"], int(z["k"])
            stored[(m, seed)] = (lw, hc_cluster_id(le, dhi, k), k)
            with timer() as t:
                pred = _predictor(pipe, ctx, m, seed)
            if pred is None:
                continue
            lab_e = np.asarray(pred(E))
            hc = hc_cluster_id(lab_e, dhi, k)
            match = float(np.mean(lab_e == le))
            for name, (idx, ok) in shifted.items():
                lab = np.asarray(pred(idx))
                tr = true[ok]
                r = {"method": m, "seed": seed, "shift_label": name, "n_voxels": int(len(idx)),
                     "f1": binary_metrics(lab == hc, tr)["f1"],
                     "oracle_f1": oracle_best_cluster(lab, tr, k)["oracle_f1"],
                     "baseline_f1": 2 * tr.mean() / (1 + tr.mean()) if len(tr) else np.nan,
                     "refit_eval_match": match}
                if name == "0":
                    r["refit_wellpath_match"] = float(np.mean(lab == lw))
                rows.append(r)
            log.info(f"[volve] well robustness {m} seed={seed}: refit {t['elapsed']:.0f}s, eval labels identical "
                     f"{match:.4f}; oracle F1 " + ", ".join(f"{r['shift_label']} {r['oracle_f1']:.3f}" for r in rows
                                                           if r["method"] == m and r["seed"] == seed))
    sh = pd.DataFrame(rows)
    with atomic_write(pipe.out / "metrics" / "volve_wells.csv", "w") as fh:
        sh.to_csv(fh, index=False)
    # ---------------------------------------------------------------- block bootstrap over wells
    groups = {}
    for (m, _seed), (lw, _hc, k) in stored.items():
        groups.setdefault(m, []).append((lw, k))
    bs = well_block_bootstrap(true, well, groups, int(vcfg.get("n_bootstrap", 2000)),
                              int(vcfg.get("bootstrap_seed", 0)))
    nw, B = int(bs.n_wells.iloc[0]), int(bs.n_bootstrap.iloc[0])
    with atomic_write(pipe.out / "metrics" / "volve_bootstrap.csv", "w") as fh:
        bs.to_csv(fh, index=False)
    # sidetracks share the parent well: the same bootstrap with the parent wells as blocks
    bp = well_block_bootstrap(true, parent_well_ids(ref, well), groups, B, int(vcfg.get("bootstrap_seed", 0)))
    with atomic_write(pipe.out / "metrics" / "volve_bootstrap_parent.csv", "w") as fh:
        bp.to_csv(fh, index=False)
    log.info(f"[volve] bootstrap over {int(bp.n_wells.iloc[0])} parent wells: methods above the baseline: "
             + (", ".join(bp.method[bp.diff_ci_low > 0]) or "none"))
    top = bs[bs.method != "__baseline__"].sort_values("oracle_f1", ascending=False).head(3)
    log.info(f"[volve] well bootstrap ({nw} wells, {B} replicates): baseline {bs.iloc[-1].oracle_f1:.3f} "
             f"[{bs.iloc[-1].ci_low:.3f}, {bs.iloc[-1].ci_high:.3f}]; " +
             ", ".join(f"{r.method} {r.oracle_f1:.3f} (diff {r['diff']:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}])"
                       for _, r in top.iterrows()))
    return sh, bs
