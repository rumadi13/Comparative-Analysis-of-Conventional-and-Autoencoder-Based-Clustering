"""Well-log-constrained synthetic seismic for the Volve field with petrophysical ground truth.

The Volve 3D seismic is only distributed through Databricks Delta Sharing. When it is not
available locally, the Volve dataset is represented by zero-offset convolutional synthetics
computed from the five Volve wells (15/9-F-1 A/B/C, F-11 A/B), which provides the only
*measured* fluid labels in the study:

1. MD -> TVD from the official well picks (piecewise linear).
2. Vp from DT; wells without DT get a pseudo-sonic from a multivariate regression
   (ln DT ~ RHOB + NPHI + GR + log10 RT) fitted on wells with DT.
3. TWT(MD) by sonic integration over TVD, drift-corrected to pick TWTs.
4. Acoustic impedance blocked to the seismic sample interval; reflectivity; convolution
   with a Ricker wavelet; band-limited noise at a prescribed SNR (independent realizations).
5. Labels: Vsh (GR index), effective porosity (density-neutron), Archie Sw. Classes
   0 = non-reservoir, 1 = water-bearing reservoir, 2 = hydrocarbon-bearing reservoir
   (HC only inside the reservoir zone defined by picks).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from ..attributes import ricker
from ..io.wells import read_las, read_volve_picks

CLASS_NAMES = {0: "Non-reservoir", 1: "Water-bearing reservoir", 2: "HC-bearing reservoir"}


def _well_key_from_file(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return "15/9-" + stem.replace("15_9-", "").replace(" ", "")


def _interp_extrap(x, xp, fp):
    xp = np.asarray(xp, float)
    fp = np.asarray(fp, float)
    y = np.interp(x, xp, fp)
    if xp.size >= 2:
        lo = x < xp[0]
        hi = x > xp[-1]
        s0 = (fp[1] - fp[0]) / max(xp[1] - xp[0], 1e-9)
        s1 = (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-9)
        y = np.where(lo, fp[0] + s0 * (x - xp[0]), y)
        y = np.where(hi, fp[-1] + s1 * (x - xp[-1]), y)
    return y


def _first_pick(p: pd.DataFrame, names):
    for n in names:
        r = p[p.PICKS.str.strip().str.lower() == n.lower()]
        if len(r):
            return float(r.DEPTH.iloc[0])
    return None


def _resistivity(df):
    for c in ("RT", "RDEP", "RACEHM", "ILD"):
        if c in df.columns and df[c].notna().sum() > 100:
            return df[c]
    raise KeyError("no deep resistivity curve")


def load_wells(las_glob: str, picks_path: str, cfg: dict):
    picks = read_volve_picks(picks_path)
    wells = []
    for path in sorted(glob.glob(las_glob)):
        df, _ = read_las(path)
        df = df[~df.index.duplicated()].sort_index()
        key = _well_key_from_file(path)
        p = picks[picks.WELL_KEY == key.replace(" ", "")].copy()
        if p.empty:
            continue
        rt = _resistivity(df)
        w = pd.DataFrame({"MD": df.index.values.astype(float),
                          "RHOB": df.get("RHOB"), "GR": df.get("GR"), "NPHI": df.get("NPHI"),
                          "RT": rt.values, "DT": df["DT"].values if "DT" in df else np.nan})
        w = w.reset_index(drop=True)
        need = ["RHOB", "GR", "NPHI", "RT"]
        ok = w[need].notna().all(axis=1).to_numpy()
        if ok.sum() < 200:
            continue
        idx = np.nonzero(ok)[0]
        w = w.iloc[idx[0]:idx[-1] + 1].copy()
        w[need + ["DT"]] = w[need + ["DT"]].interpolate(limit=20, limit_area="inside")
        w = w[w[need].notna().all(axis=1)]
        wells.append({"name": key, "file": os.path.basename(path), "logs": w, "picks": p,
                      "has_dt": bool(w["DT"].notna().mean() > 0.8)})
    return wells


def fit_pseudo_sonic(wells):
    """ln(DT) = b0 + b1 RHOB + b2 NPHI + b3 GR/100 + b4 log10(RT); returns (coef, stats)."""
    rows = [w["logs"].dropna(subset=["DT"]) for w in wells if w["has_dt"]]
    d = pd.concat(rows)
    X = np.column_stack([np.ones(len(d)), d.RHOB, d.NPHI, d.GR / 100.0, np.log10(d.RT.clip(lower=0.05))])
    y = np.log(d.DT.to_numpy())
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rmse = float(np.sqrt(np.mean((np.exp(y) - np.exp(pred)) ** 2)))
    return coef, {"r2": float(r2), "rmse_us_ft": rmse, "n": int(len(d))}


def _apply_pseudo_sonic(w, coef):
    d = w["logs"]
    X = np.column_stack([np.ones(len(d)), d.RHOB, d.NPHI, d.GR / 100.0, np.log10(d.RT.clip(lower=0.05))])
    est = np.exp(X @ coef)
    dt = d.DT.to_numpy()
    d["DT_SRC"] = np.where(np.isfinite(dt), "measured", "pseudo")
    d["DT"] = np.where(np.isfinite(dt), dt, est)


def petrophysics(w, pp: dict):
    d = w["logs"]
    gr = d.GR.to_numpy()
    g0, g1 = np.nanpercentile(gr, 5), np.nanpercentile(gr, 95)
    vsh = np.clip((gr - g0) / max(g1 - g0, 1e-6), 0, 1)
    phid = np.clip((pp["rho_ma"] - d.RHOB.to_numpy()) / (pp["rho_ma"] - pp["rho_fl"]), 0, 0.45)
    phin = np.clip(d.NPHI.to_numpy(), 0, 0.6)
    phie = np.clip(np.sqrt((phid ** 2 + phin ** 2) / 2.0) * (1 - vsh), 1e-4, 0.45)
    rt = np.clip(d.RT.to_numpy(), 0.05, 1e5)
    sw = np.clip((pp["a"] * pp["rw"] / (phie ** pp["m"] * rt)) ** (1.0 / pp["n"]), 0, 1)
    p = w["picks"]
    top = _first_pick(p, pp["reservoir_top_picks"])
    base = _first_pick(p, pp["reservoir_base_picks"])
    md = d.MD.to_numpy()
    in_res = np.ones_like(md, bool)
    if top is not None:
        in_res &= md >= top
    if base is not None:
        in_res &= md < base
    reservoir = (vsh < pp["vsh_cut"]) & (phie >= pp["phi_cut"])
    cls = np.zeros(md.size, np.int8)
    cls[reservoir] = 1
    cls[reservoir & (sw < pp["sw_cut"]) & in_res] = 2
    d["VSH"], d["PHIE"], d["SW"], d["CLASS"], d["IN_RES"] = vsh, phie, sw, cls, in_res
    w["reservoir_md"] = (top, base)


def depth_to_time(w):
    d = w["logs"]
    p = w["picks"]
    md = d.MD.to_numpy()
    pt = p.dropna(subset=["DEPTH", "TVD"]).sort_values("DEPTH").drop_duplicates("DEPTH")
    tvd = _interp_extrap(md, pt.DEPTH.to_numpy(), pt.TVD.to_numpy())
    vp = 0.3048e6 / d.DT.to_numpy()                     # m/s
    dz = np.diff(tvd, prepend=tvd[0]).clip(min=0.0)
    t_int = np.cumsum(2.0 * dz / vp)                     # seconds, relative
    tw = p.dropna(subset=["DEPTH", "TWT"]).sort_values("DEPTH").drop_duplicates("DEPTH")
    inside = tw[(tw.DEPTH >= md[0]) & (tw.DEPTH <= md[-1])]
    if len(inside):
        off = inside.TWT.to_numpy() / 1000.0 - np.interp(inside.DEPTH.to_numpy(), md, t_int)
        corr = np.interp(md, inside.DEPTH.to_numpy(), off)   # constant extrapolation
        n_cal = len(inside)
    else:
        t_top = _interp_extrap(np.array([md[0]]), tw.DEPTH.to_numpy(), tw.TWT.to_numpy() / 1000.0)[0]
        corr = np.full_like(md, t_top - t_int[0])
        n_cal = 0
    d["TVD"], d["VP"], d["TWT"] = tvd, vp, t_int + corr
    d["AI"] = vp * d.RHOB.to_numpy() * 1000.0             # kg m-2 s-1
    w["n_twt_calibration_picks"] = n_cal


def block_to_time(w, dt: float, pad_s: float):
    d = w["logs"].sort_values("TWT")
    t = d.TWT.to_numpy()
    t0 = np.floor(t.min() / dt) * dt
    t1 = np.ceil(t.max() / dt) * dt
    grid = np.arange(t0, t1 + dt / 2, dt)
    b = np.clip(np.rint((t - t0) / dt).astype(int), 0, grid.size - 1)
    cnt = np.bincount(b, minlength=grid.size)
    has = cnt > 0
    out = {"t": grid}
    for c in ["AI", "VSH", "PHIE", "SW", "GR", "RHOB", "DT", "NPHI", "RT"]:
        s = np.bincount(b, weights=d[c].to_numpy(), minlength=grid.size)
        v = np.where(has, s / np.maximum(cnt, 1), np.nan)
        out[c] = np.interp(grid, grid[has], v[has])
    cls = d.CLASS.to_numpy().astype(int)
    votes = np.stack([np.bincount(b, weights=(cls == k).astype(float), minlength=grid.size)
                      for k in range(3)], 1)
    lab = np.where(has, votes.argmax(1), -1)
    if (~has).any():  # nearest filled bin
        idx = np.nonzero(has)[0]
        near = idx[np.abs(np.arange(grid.size)[:, None] - idx[None, :]).argmin(1)]
        lab = lab[near]
    out["CLASS"] = lab.astype(np.int8)
    # constant-impedance padding (no artificial edge reflection)
    npad = int(round(pad_s / dt))
    for k, v in list(out.items()):
        if k == "t":
            continue
        if k == "CLASS":
            out[k] = np.concatenate([np.full(npad, -1, np.int8), v, np.full(npad, -1, np.int8)])
        else:
            out[k] = np.concatenate([np.full(npad, v[0]), v, np.full(npad, v[-1])])
    out["t"] = np.concatenate([grid[0] - dt * np.arange(npad, 0, -1), grid,
                               grid[-1] + dt * np.arange(1, npad + 1)])
    return out


def synthetic_trace(ai, wavelet, snr_db, rng):
    ai = np.asarray(ai, float)
    r = np.zeros_like(ai)
    r[:-1] = (ai[1:] - ai[:-1]) / (ai[1:] + ai[:-1])
    s = fftconvolve(r, wavelet, mode="same")
    if snr_db is None or not np.isfinite(snr_db):
        return s, r
    noise = fftconvolve(rng.standard_normal(ai.size), wavelet, mode="same")
    sig_rms = np.sqrt(np.mean(s ** 2))
    noise *= sig_rms / (np.sqrt(np.mean(noise ** 2)) * 10 ** (snr_db / 20.0))
    return s + noise, r


def build_volve_synthetic(data_root: str, dcfg: dict, snr_db: float | None, seed: int = 0):
    scfg = dcfg["synthetic"]
    las_glob = scfg.get("las_glob", dcfg.get("las_glob"))
    picks = scfg.get("picks", dcfg.get("picks"))
    wells = load_wells(os.path.join(data_root, las_glob), os.path.join(data_root, picks), scfg)
    if not wells:
        raise FileNotFoundError("No usable Volve wells found")
    coef, ps_stats = fit_pseudo_sonic(wells)
    for w in wells:
        _apply_pseudo_sonic(w, coef)
        petrophysics(w, scfg["petrophysics"])
        depth_to_time(w)
    dt = float(scfg["dt"])
    wav, _ = ricker(scfg["wavelet"]["f_peak"], dt, scfg["wavelet"].get("length_s", 0.128))
    pad_s = float(scfg.get("pad_s", 0.15))
    blocked = [block_to_time(w, dt, pad_s) for w in wells]
    t0 = min(b["t"][0] for b in blocked)
    t1 = max(b["t"][-1] for b in blocked)
    t_axis = np.round(np.arange(t0, t1 + dt / 2, dt), 6)
    n_real = int(scfg.get("n_realizations", 20))
    ntr = len(wells) * n_real
    amp = np.full((ntr, 1, t_axis.size), np.nan, np.float32)
    lab = np.full((ntr, 1, t_axis.size), -1, np.int8)
    trace_well, trace_real = [], []
    rng = np.random.default_rng(seed)
    k = 0
    for wi, (w, b) in enumerate(zip(wells, blocked)):
        o = int(round((b["t"][0] - t0) / dt))
        n = b["t"].size
        for r in range(n_real):
            s, _ = synthetic_trace(b["AI"], wav, snr_db, rng)
            amp[k, 0, o:o + n] = s
            lab[k, 0, o:o + n] = b["CLASS"]
            trace_well.append(wi)
            trace_real.append(r)
            k += 1
    meta = {
        "wells": [{"name": w["name"], "file": w["file"], "has_dt": w["has_dt"],
                   "md_range": (float(w["logs"].MD.min()), float(w["logs"].MD.max())),
                   "twt_range": (float(w["logs"].TWT.min()), float(w["logs"].TWT.max())),
                   "reservoir_md": w["reservoir_md"],
                   "n_twt_calibration_picks": w["n_twt_calibration_picks"],
                   "hc_fraction_logs": float((w["logs"].CLASS == 2).mean())} for w in wells],
        "pseudo_sonic": {"coef": coef.tolist(), **ps_stats},
        "trace_well": np.asarray(trace_well), "trace_realization": np.asarray(trace_real),
        "blocked": blocked, "snr_db": snr_db, "wavelet_hz": scfg["wavelet"]["f_peak"],
        "class_names": CLASS_NAMES,
    }
    return amp, lab, t_axis, meta


def well_label_from_name(name: str) -> str:
    return re.sub(r"^15/9-", "", name)
