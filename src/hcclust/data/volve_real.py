"""Volve field: real 3D post-stack seismic with petrophysical (CPI) labels along well paths.

Data (Equinor Volve open data set):

* Seismic — ST0202 PZ PSDM angle stacks (near / mid / far offset) converted to PP time.
  The stacks share one geometry and are averaged into a full-stack equivalent so that the
  Volve input is a single post-stack amplitude volume like F3 and Penobscot.
* Wells — the operator's computed petrophysical interpretation (CPI: final porosity PHIF,
  water saturation SW, shale volume VSH) in measured depth (MD), read directly from the
  LAS files inside the ``05.PETROPHYSICAL INTERPRETATION`` zip archive.
* Positioning — ``wells.trajectory: surveys`` (default): each CPI sample is placed with the
  definitive directional survey of its wellbore (Well_technical_data/WellWellbore: MD, TVD, UTM E/N at every
  station, minimum curvature) and converted to TWT with the well's own picks as a time-depth relation in TVDSS
  (field-wide TWT–depth gradient beyond the picks). ``trajectory: picks`` (alternative for wells without
  surveys) interpolates the official well picks (MD, TVDSS, TWT, Easting, Northing at every formation
  top) piecewise-linearly in MD, extrapolating along the last pick segment for at most ``max_extrapolation_md``
  metres. ``positioning_check`` compares the two for every well.
* Labels — every CPI sample is classified with cut-offs (non-reservoir / water-bearing /
  HC-bearing reservoir) and voxels along the well path take the majority class of the log
  samples that fall inside them.
"""
from __future__ import annotations

import os
import re
import zipfile

import numpy as np
import pandas as pd

from ..io.archive import first_existing
from ..io.wells import read_las, read_petrel_horizon, read_volve_picks, read_volve_surveys, well_key

CLASS_NAMES = {0: "Non-reservoir", 1: "Water-bearing reservoir", 2: "HC-bearing reservoir"}


# ----------------------------------------------------------------------------- CPI logs
def read_cpi_zip(zip_path: str, pattern: str, wells: list | None = None) -> dict:
    """{well_key: DataFrame(MD index; PHIF, SW, VSH, ...)} for LAS (or DLIS) members matching ``pattern``; for a
    wellbore with several matching files the one with most complete PHIF/SW/VSH samples is kept."""
    out = {}
    rx = re.compile(pattern, re.I)
    keep = {well_key(w) for w in wells} if wells else None
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not rx.search(name):
                continue
            parts = name.replace("\\", "/").split("/")
            if len(parts) < 3:
                continue
            key = well_key(parts[1])
            if keep is not None and key not in keep:
                continue
            if name.upper().endswith(".DLIS"):
                df, info = read_dlis_cpi(z.read(name))
                if df is None:
                    continue
            else:
                df, info = read_las(text=z.read(name).decode("latin-1"))
            df.columns = [c.upper() for c in df.columns]
            if not {"PHIF", "SW", "VSH"} <= set(df.columns):
                continue
            df = df[~df.index.duplicated()].sort_index()
            if key in out and out[key][["PHIF", "SW", "VSH"]].notna().all(axis=1).sum() >= \
                    df[["PHIF", "SW", "VSH"]].notna().all(axis=1).sum():
                continue
            df.attrs["source"] = name
            df.attrs["well_name"] = info.get("WELL", parts[1])
            out[key] = df
    return out


_DLIS_DEPTH_M = {"m": 1.0, "0.1 in": 0.00254, "in": 0.0254, "ft": 0.3048, "0.1 ft": 0.03048, "cm": 0.01, "mm": 0.001}


def read_dlis_cpi(data: bytes):
    """CPI curves from a DLIS file (Volve ``WLC_PETRO_COMPUTED_OUTPUT_1.DLIS``, PETROLOG-to-DLIS export):
    the borehole-depth frame that holds PHIF, SW and VSH -> (DataFrame indexed by MD in metres, header dict), or
    (None, {}) if no such frame exists. The depth index is converted from its unit (Volve: 0.1 in); -999.25 and
    absent values become NaN. Needs ``dlisio``."""
    try:
        from dlisio import dlis
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("reading DLIS well logs needs the 'dlisio' package (pip install dlisio)") from e
    import logging
    import tempfile
    dlog = logging.getLogger("dlisio")  # the Volve exports violate the spec in header parameters (severity minor)
    level = dlog.level
    dlog.setLevel(logging.ERROR)
    fd, tmp = tempfile.mkstemp(suffix=".dlis")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        with dlis.load(tmp) as files:
            for lf in files:
                params = {p.name: (list(p.values) if p.values is not None else []) for p in lf.parameters}
                for fr in lf.frames:
                    names = [c.name for c in fr.channels]
                    if not {"PHIF", "SW", "VSH"} <= {n.upper() for n in names}:
                        continue
                    unit = str(fr.channels[0].units or "").strip().lower()
                    if unit not in _DLIS_DEPTH_M:
                        raise ValueError(f"DLIS depth unit {unit!r} not supported")
                    cur = fr.curves()
                    md = cur[names[0]].astype(float) * _DLIS_DEPTH_M[unit]
                    cols = {}
                    for n in names[1:]:
                        v = np.asarray(cur[n], dtype=float)
                        if v.ndim != 1:
                            continue
                        v[(v <= -999.0) | ~np.isfinite(v)] = np.nan
                        cols[n.upper()] = v
                    df = pd.DataFrame(cols, index=pd.Index(md, name="DEPTH"))
                    info = {"WELL": str(params.get("WN", [""])[0]) if params.get("WN") else "",
                            "DEPTH_UNIT": unit, "FRAME": fr.name, "ELZ": params.get("ELZ"), "PDAT": params.get("PDAT")}
                    return df, info
    finally:
        dlog.setLevel(level)
        try:
            os.remove(tmp)
        except OSError:
            pass
    return None, {}


def classify_cpi(df: pd.DataFrame, vsh_cut=0.5, phi_cut=0.08, sw_cut=0.6) -> np.ndarray:
    """Per-sample class: 0 non-reservoir, 1 water-bearing, 2 HC-bearing; -1 undefined."""
    phi, sw, vsh = (df[c].to_numpy(float) for c in ("PHIF", "SW", "VSH"))
    valid = np.isfinite(phi) & np.isfinite(sw) & np.isfinite(vsh)
    net = (vsh <= vsh_cut) & (phi >= phi_cut)
    if "COAL_FLAG" in df:
        net &= ~(np.nan_to_num(df["COAL_FLAG"].to_numpy(float)) > 0.5)
    cls = np.where(net, np.where(sw < sw_cut, 2, 1), 0).astype(np.int8)
    cls[~valid] = -1
    return cls


# ----------------------------------------------------------------------------- trajectories
def twt_depth_gradient(picks: pd.DataFrame, tvd_range=(2400.0, 3400.0)) -> float:
    """Field-wide dTWT/dTVD (ms per m) from picks within ``tvd_range`` (TVDSS, positive down)."""
    p = picks.dropna(subset=["TWT", "TVDSS"])
    z = -p.TVDSS.to_numpy(float)
    t = p.TWT.to_numpy(float)
    m = (z >= tvd_range[0]) & (z <= tvd_range[1])
    if m.sum() < 5:
        return 2000.0 / 3000.0
    return float(np.polyfit(z[m], t[m], 1)[0])


def _extrap_linear(x, xp, fp, max_ext):
    """np.interp with linear extrapolation from the end segments up to ``max_ext``; NaN beyond."""
    y = np.interp(x, xp, fp)
    if xp.size >= 2:
        s0 = (fp[1] - fp[0]) / max(xp[1] - xp[0], 1e-9)
        s1 = (fp[-1] - fp[-2]) / max(xp[-1] - xp[-2], 1e-9)
        y = np.where(x < xp[0], fp[0] + s0 * (x - xp[0]), y)
        y = np.where(x > xp[-1], fp[-1] + s1 * (x - xp[-1]), y)
    y = np.where((x < xp[0] - max_ext) | (x > xp[-1] + max_ext), np.nan, y)
    return y


def position_along_well(wp: pd.DataFrame, md: np.ndarray, grad_ms_per_m: float,
                        max_extrapolation_md: float = 150.0) -> dict:
    """Easting, Northing, TVD (positive down) and TWT (ms) at measured depths ``md``."""
    g = wp.dropna(subset=["DEPTH", "EASTING", "NORTHING", "TVDSS"]).sort_values("DEPTH")
    g = g.drop_duplicates(subset="DEPTH")
    if len(g) < 2:
        nan = np.full(md.shape, np.nan)
        return {"x": nan, "y": nan, "tvd": nan, "twt": nan, "extrapolated": np.ones(md.shape, bool)}
    gm = g.DEPTH.to_numpy(float)
    x = _extrap_linear(md, gm, g.EASTING.to_numpy(float), max_extrapolation_md)
    y = _extrap_linear(md, gm, g.NORTHING.to_numpy(float), max_extrapolation_md)
    tvd = _extrap_linear(md, gm, -g.TVDSS.to_numpy(float), max_extrapolation_md)
    gt = g.dropna(subset=["TWT"])
    twt = np.full(md.shape, np.nan)
    ext = (md < gm[0]) | (md > gm[-1])
    if len(gt):
        tm, tt, tz = gt.DEPTH.to_numpy(float), gt.TWT.to_numpy(float), -gt.TVDSS.to_numpy(float)
        inside = (md >= tm[0]) & (md <= tm[-1])
        if tm.size >= 2:
            twt[inside] = np.interp(md[inside], tm, tt)
        else:
            inside[:] = False
        below, above = md > tm[-1], md < tm[0]
        twt[below] = tt[-1] + grad_ms_per_m * (tvd[below] - tz[-1])
        twt[above] = tt[0] + grad_ms_per_m * (tvd[above] - tz[0])
        ext |= ~inside
    return {"x": x, "y": y, "tvd": tvd, "twt": twt, "extrapolated": ext}


def twt_depth_intercept(picks: pd.DataFrame, grad_ms_per_m: float, tvd_range=(2400.0, 3400.0)) -> float:
    """Intercept of the field-wide TWT(TVDSS) line with slope ``grad_ms_per_m`` (fallback time-depth relation)."""
    p = picks.dropna(subset=["TWT", "TVDSS"])
    z = -p.TVDSS.to_numpy(float)
    m = (z >= tvd_range[0]) & (z <= tvd_range[1])
    if m.sum() < 5:
        return 0.0
    return float(np.median(p.TWT.to_numpy(float)[m] - grad_ms_per_m * z[m]))


def position_from_survey(sv: pd.DataFrame, wp: pd.DataFrame, md: np.ndarray, grad_ms_per_m: float,
                         intercept_ms: float, max_extrapolation_md: float = 150.0) -> dict:
    """Easting, Northing, TVDSS (positive down) and TWT (ms) at measured depths ``md`` from the definitive
    directional survey (minimum-curvature stations, linear between stations). TWT: the well's own picks as a
    time-depth relation in TVDSS (linear between picks, field gradient beyond them); a well without TWT picks
    uses the field-wide TWT(TVDSS) line."""
    sm = sv.MD.to_numpy(float)
    x = _extrap_linear(md, sm, sv.EASTING.to_numpy(float), max_extrapolation_md)
    y = _extrap_linear(md, sm, sv.NORTHING.to_numpy(float), max_extrapolation_md)
    tvd = _extrap_linear(md, sm, sv.TVDSS.to_numpy(float), max_extrapolation_md)
    ext = (md < sm[0]) | (md > sm[-1])
    g = wp.dropna(subset=["TWT", "TVDSS"]).assign(Z=lambda d: -d.TVDSS).sort_values("Z")
    g = g[np.r_[True, np.diff(g.TWT.to_numpy(float)) > 0]] if len(g) else g  # monotonic time-depth pairs
    twt = np.full(md.shape, np.nan)
    if len(g) >= 1:
        tz, tt = g.Z.to_numpy(float), g.TWT.to_numpy(float)
        inside = (tvd >= tz[0]) & (tvd <= tz[-1])
        if tz.size >= 2:
            twt[inside] = np.interp(tvd[inside], tz, tt)
        else:
            inside[:] = False
        below, above = tvd > tz[-1], tvd < tz[0]
        twt[below] = tt[-1] + grad_ms_per_m * (tvd[below] - tz[-1])
        twt[above] = tt[0] + grad_ms_per_m * (tvd[above] - tz[0])
        ext |= ~inside & np.isfinite(tvd)
    else:
        twt = intercept_ms + grad_ms_per_m * tvd
        ext |= True
    return {"x": x, "y": y, "tvd": tvd, "twt": twt, "extrapolated": ext}


# ----------------------------------------------------------------------------- voxels
def _grid_index(pos, survey, ils, xls, t):
    il, xl = survey.xy_to_binid(pos["x"], pos["y"])
    i = np.rint((il - ils[0]) / (float(ils[1] - ils[0]) if ils.size > 1 else 1.0))
    j = np.rint((xl - xls[0]) / (float(xls[1] - xls[0]) if xls.size > 1 else 1.0))
    k = np.rint((pos["twt"] / 1000.0 - t[0]) / float(t[1] - t[0]))
    return il, xl, i, j, k


def positioning_check(cpi: dict, picks: pd.DataFrame, surveys: dict, survey, ils, xls, t, analysis_k,
                      max_extrapolation_md: float = 150.0) -> dict:
    """Per well: where the pick-interpolated positions of the CPI samples land relative to the survey-based
    positions (inline / crossline traces, time samples, metres), inside the analysis window."""
    picks = picks.copy()
    picks["KEY"] = picks["WELL"].map(well_key)
    grad = twt_depth_gradient(picks)
    b = twt_depth_intercept(picks, grad)
    k0, k1 = analysis_k
    out = {}
    for key in sorted(cpi):
        wp = picks[picks.KEY == key]
        if wp.empty or key not in surveys:
            continue
        md = cpi[key].index.to_numpy(float)
        a = position_along_well(wp, md, grad, max_extrapolation_md)
        s = position_from_survey(surveys[key], wp, md, grad, b, max_extrapolation_md)
        _, _, ia, ja, ka = _grid_index(a, survey, ils, xls, t)
        _, _, is_, js, ks = _grid_index(s, survey, ils, xls, t)
        ok = np.isfinite(ia + ja + ka + is_ + js + ks) & (ks >= k0) & (ks < k1)
        if ok.sum() < 5:
            continue
        dh = np.hypot(a["x"] - s["x"], a["y"] - s["y"])[ok]
        dz = (a["tvd"] - s["tvd"])[ok]
        dt_ms = (a["twt"] - s["twt"])[ok]
        di, dj, dk = np.abs(ia - is_)[ok], np.abs(ja - js)[ok], np.abs(ka - ks)[ok]
        same = float(np.mean((di == 0) & (dj == 0) & (dk == 0)))
        out[key] = {"n_samples": int(ok.sum()), "horizontal_m_median": float(np.median(dh)),
                    "horizontal_m_max": float(dh.max()), "tvd_m_median_abs": float(np.median(np.abs(dz))),
                    "twt_ms_median_abs": float(np.median(np.abs(dt_ms))), "twt_ms_max_abs": float(np.abs(dt_ms).max()),
                    "d_inline_max": int(di.max()), "d_crossline_max": int(dj.max()), "d_sample_max": int(dk.max()),
                    "same_voxel_frac": same,
                    "extrapolated_picks_frac": float(np.mean(a["extrapolated"][ok]))}
    return out


def well_voxels(cpi: dict, picks: pd.DataFrame, survey, ils, xls, t, analysis_k, cut: dict,
                max_extrapolation_md: float = 150.0, min_samples: int = 10, surveys: dict | None = None) -> dict:
    """Upscale CPI classes to seismic voxels along every well path inside the ROI.

    Returns a reference dict with per-voxel arrays (``voxels`` (n, 3) [i, j, k] ROI indices,
    ``label``, ``hc_frac``, ``n_samples``, ``md``, ``tvd``, ``well``) sorted by well and MD,
    and per-well summaries.
    """
    picks = picks.copy()
    picks["KEY"] = picks["WELL"].map(well_key)
    grad = twt_depth_gradient(picks)
    intercept = twt_depth_intercept(picks, grad)
    dil = float(ils[1] - ils[0]) if ils.size > 1 else 1.0
    dxl = float(xls[1] - xls[0]) if xls.size > 1 else 1.0
    dt = float(t[1] - t[0])
    k0, k1 = analysis_k
    shape = (ils.size, xls.size, t.size)
    rows, wells = [], []
    for key in sorted(cpi):
        wp = picks[picks.KEY == key]
        use_survey = surveys is not None and key in surveys
        if wp.empty and not use_survey:
            continue
        df = cpi[key]
        md = df.index.to_numpy(float)
        cls = classify_cpi(df, cut.get("vsh_cut", 0.5), cut.get("phi_cut", 0.08), cut.get("sw_cut", 0.6))
        pos = (position_from_survey(surveys[key], wp, md, grad, intercept, max_extrapolation_md) if use_survey
               else position_along_well(wp, md, grad, max_extrapolation_md))
        il, xl = survey.xy_to_binid(pos["x"], pos["y"])
        i = np.rint((il - ils[0]) / dil)
        j = np.rint((xl - xls[0]) / dxl)
        k = np.rint((pos["twt"] / 1000.0 - t[0]) / dt)
        ok = (cls >= 0) & np.isfinite(i) & np.isfinite(j) & np.isfinite(k)
        ok &= (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (k >= k0) & (k < k1)
        if ok.sum() < min_samples:
            continue
        lin = ((i[ok].astype(np.int64) * shape[1] + j[ok].astype(np.int64)) * shape[2] + k[ok].astype(np.int64))
        d = pd.DataFrame({"lin": lin, "cls": cls[ok], "md": md[ok], "tvd": pos["tvd"][ok],
                          "ext": pos["extrapolated"][ok]})
        n_by_cls = d.groupby(["lin", "cls"]).size().unstack(fill_value=0)
        for c in (0, 1, 2):
            if c not in n_by_cls:
                n_by_cls[c] = 0
        n_by_cls = n_by_cls[[0, 1, 2]]
        agg = d.groupby("lin").agg(md=("md", "mean"), tvd=("tvd", "mean"), ext=("ext", "mean"))
        agg["n"] = n_by_cls.sum(axis=1)
        agg["label"] = n_by_cls.to_numpy().argmax(axis=1)
        agg["hc_frac"] = n_by_cls[2] / agg["n"]
        agg = agg[agg.n >= min_samples].sort_values("md")
        if agg.empty:
            continue
        agg["well"] = len(wells)
        rows.append(agg.reset_index())
        wells.append({"name": key, "source": df.attrs.get("source", ""),
                      "positioning": "survey" if use_survey else "picks",
                      "md_range_cpi": [float(md.min()), float(md.max())],
                      "md_range_used": [float(agg.md.min()), float(agg.md.max())],
                      "n_voxels": int(len(agg)),
                      "n_by_class": {CLASS_NAMES[c]: int((agg.label == c).sum()) for c in (0, 1, 2)},
                      "extrapolated_voxel_frac": float((agg.ext > 0.5).mean()),
                      "il_range": [float(np.nanmin(il[ok])), float(np.nanmax(il[ok]))],
                      "xl_range": [float(np.nanmin(xl[ok])), float(np.nanmax(xl[ok]))],
                      "twt_range_ms": [float(np.nanmin(pos["twt"][ok])), float(np.nanmax(pos["twt"][ok]))]})
    if not rows:
        raise RuntimeError("no Volve well voxels inside the ROI")
    v = pd.concat(rows, ignore_index=True)
    # a voxel shared by two bores (side-tracks) is kept once: the bore with more log samples
    v = v.sort_values("n", ascending=False).drop_duplicates("lin").sort_values(["well", "md"])
    lin = v.lin.to_numpy(np.int64)
    ii, jj, kk = np.unravel_index(lin, shape)
    for w_i, w in enumerate(wells):  # per-well counts after de-duplication
        sel = v.well.to_numpy() == w_i
        w["n_voxels"] = int(sel.sum())
        w["n_by_class"] = {CLASS_NAMES[c]: int((v.label.to_numpy()[sel] == c).sum()) for c in (0, 1, 2)}
    return {"type": "well_logs", "voxels": np.column_stack([ii, jj, kk]).astype(np.int32),
            "lin": lin, "label": v.label.to_numpy(np.int8), "hc_frac": v.hc_frac.to_numpy(np.float32),
            "n_samples": v.n.to_numpy(np.int32), "md": v.md.to_numpy(np.float32),
            "tvd": v.tvd.to_numpy(np.float32), "well": v.well.to_numpy(np.int16),
            "wells": wells, "classes": CLASS_NAMES, "hc_class": 2, "twt_gradient_ms_per_m": grad,
            "trajectory": "surveys" if surveys is not None else "picks",
            "cutoffs": dict(cut), "shape": shape}


def reference_rows(ref: dict, idx: np.ndarray) -> np.ndarray:
    """Row indices into the ``well_logs`` reference arrays for voxel indices ``idx`` (n, 3)."""
    shape = ref["shape"]
    lin = (idx[:, 0].astype(np.int64) * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
    order = np.argsort(ref["lin"])
    pos = np.searchsorted(ref["lin"][order], lin)
    pos = np.clip(pos, 0, len(order) - 1)
    rows = order[pos]
    if not np.all(ref["lin"][rows] == lin):
        raise KeyError("voxel not in the well-log reference")
    return rows


def well_paths_xy(picks: pd.DataFrame, keys) -> dict:
    """{well_key: (x, y)} trajectories (pick positions sorted by MD) for map display."""
    picks = picks.copy()
    picks["KEY"] = picks["WELL"].map(well_key)
    out = {}
    for key in keys:
        g = picks[picks.KEY == key].dropna(subset=["EASTING", "NORTHING"]).sort_values("DEPTH")
        if len(g):
            out[key] = (g.EASTING.to_numpy(float), g.NORTHING.to_numpy(float))
    return out


# ----------------------------------------------------------------------------- horizons
def read_horizons_zip(zip_path: str, members: dict, survey, ils, xls) -> dict:
    """{name: (n_il, n_xl) TWT grid in seconds} from Petrel horizon exports in a zip archive."""
    grids = {}
    with zipfile.ZipFile(zip_path) as z:
        for name, member in members.items():
            a = read_petrel_horizon(z.read(member).decode("latin-1"))
            if a.size == 0:
                continue
            il, xl = survey.xy_to_binid(a[:, 2], a[:, 3])
            i = np.rint((il - ils[0]) / max(ils[1] - ils[0], 1)).astype(int)
            j = np.rint((xl - xls[0]) / max(xls[1] - xls[0], 1)).astype(int)
            ok = (i >= 0) & (i < ils.size) & (j >= 0) & (j < xls.size)
            g = np.full((ils.size, xls.size), np.nan, np.float32)
            g[i[ok], j[ok]] = a[ok, 4] / 1000.0
            grids[name] = g
    return grids


# ----------------------------------------------------------------------------- noise
def add_spectral_noise(amp: np.ndarray, snr_db: float, rng, k_range=None) -> np.ndarray:
    """Add random noise with the mean amplitude spectrum of the data, independent per trace.

    The noise RMS is set to RMS(signal) · 10^(−SNR/20), with RMS(signal) measured over the
    live traces inside ``k_range`` (analysis window).
    """
    out = amp.copy()
    live = np.isfinite(amp).all(axis=-1)
    a = np.where(np.isfinite(amp), amp, 0.0)
    flat = a.reshape(-1, a.shape[-1])
    lv = live.ravel()
    spec = np.sqrt(np.mean(np.abs(np.fft.rfft(flat[lv][:: max(1, lv.sum() // 20000)], axis=-1)) ** 2, axis=0))
    k0, k1 = k_range if k_range is not None else (0, a.shape[-1])
    sig_rms = float(np.sqrt(np.mean(flat[lv][:, k0:k1] ** 2)))
    noise_rms_target = sig_rms * 10 ** (-snr_db / 20.0)
    nt = a.shape[-1]
    flat_out = out.reshape(-1, nt)
    rows = np.nonzero(lv)[0]
    for s in range(0, rows.size, 50_000):
        r = rows[s:s + 50_000]
        w = np.fft.irfft(np.fft.rfft(rng.standard_normal((r.size, nt)), axis=-1) * spec, n=nt, axis=-1)
        flat_out[r] += w.astype(np.float32)
    # scale: measure realised noise RMS and rescale the added part
    added = flat_out[rows][:, k0:k1] - flat[rows][:, k0:k1]
    scale = noise_rms_target / max(float(np.sqrt(np.mean(added ** 2))), 1e-12)
    flat_out[rows] = flat[rows] + (flat_out[rows] - flat[rows]) * scale
    return out


def build_volve_reference(root: str, dcfg: dict, survey, ils, xls, t, analysis_k, logger=None) -> dict:
    wcfg = dcfg["wells"]
    cpi = read_cpi_zip(os.path.join(root, wcfg["cpi_zip"]), wcfg.get("cpi_pattern", r"OUTPUT_1\.LAS$|_CPI\.las$"),
                       wcfg.get("include"))
    picks_path = first_existing(root, wcfg["picks"])  # list of candidate locations allowed
    picks = read_volve_picks(picks_path)
    surveys = None
    if wcfg.get("trajectory", "picks") == "surveys":  # definitive directional surveys (Well_technical_data)
        surveys = read_volve_surveys(os.path.join(root, wcfg["surveys_zip"]))
    mx = float(wcfg.get("max_extrapolation_md", 150.0))
    ref = well_voxels(cpi, picks, survey, ils, xls, t, analysis_k, wcfg.get("cutoffs", {}), mx,
                      int(wcfg.get("min_samples", 10)), surveys=surveys)
    names = [w["name"] for w in ref["wells"]]
    ref["paths_xy"] = well_paths_xy(picks, names)
    if surveys is not None:
        ref["paths_xy"].update({k: (surveys[k].EASTING.to_numpy(float), surveys[k].NORTHING.to_numpy(float))
                                for k in names if k in surveys})
        ref["positioning_check"] = positioning_check(cpi, picks, surveys, survey, ils, xls, t, analysis_k, mx)
        ref["surveys_file"] = os.path.join(root, wcfg["surveys_zip"])
        ref["survey_sources"] = {k: surveys[k].attrs.get("source", "") for k in names if k in surveys}
    ref["cpi_wells_found"] = sorted(cpi)
    ref["picks_file"] = picks_path
    if logger is not None:
        n = np.bincount(ref["label"], minlength=3)
        logger.info(f"[volve] CPI wells in ROI: {len(ref['wells'])} of {len(cpi)}; voxels {len(ref['label'])} "
                    f"(non-res {n[0]}, water {n[1]}, HC {n[2]}); TWT gradient {ref['twt_gradient_ms_per_m']:.3f} ms/m; "
                    f"well positions from {ref['trajectory']}")
    return ref
