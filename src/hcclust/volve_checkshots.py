"""Independent check of the Volve time-depth conversion with checkshots / VSP (``Well logs/08.VSP_VELOCITY``).

The well-path reference converts every CPI sample to TWT with the well's own picks as a time-depth relation in
TVDSS (field-wide gradient beyond the picks; ``data.volve_real.position_from_survey``). Five Volve wellbores have
vertical time-depth pairs from a VSP; three of them (15/9-19 A, 15/9-19 BT2, 15/9-F-11 T2) are CPI wells of the
reference. This check

* compares, for each of these, the program TWT of every classified CPI sample in the analysis window with the
  checkshot TWT at the same TVDSS (median / max |difference|, share of samples that land in another 4 ms sample),
  separately inside the pick range and where the field gradient is used;
* compares the official picks with the checkshot of their own wellbore (reservoir window and overburden);
* checks that the checkshot depths fit the definitive survey of the wellbore they are assigned to;
* compares the checkshot interval gradient (2400-3400 m TVDSS) with the field gradient and reports the spread of
  TWT at 3000 m TVDSS between the checkshot wells (why one field-wide checkshot function would be less accurate
  than the per-well tie used by the program).

It does not change the reference. Outputs: ``metrics/volve_checkshots.csv`` (per checkshot wellbore) and
``metrics/volve_checkshots.json`` (summary). Path: ``volve_wells.checkshots_zip`` (default
``Well logs/08.VSP_VELOCITY.zip`` under the Volve root); skipped when the archive is absent.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .data.datasets import volve_root
from .data.volve_real import (classify_cpi, position_along_well, position_from_survey, read_cpi_zip,
                              twt_depth_gradient, twt_depth_intercept)
from .io.archive import first_existing
from .io.wells import read_volve_checkshots, read_volve_picks, read_volve_surveys, well_key
from .utils import atomic_write

GRADIENT_TVD = (2400.0, 3400.0)
LATERAL_TVD = 3000.0


def _gradient(z, t, rng=GRADIENT_TVD):
    m = (z >= rng[0]) & (z <= rng[1])
    return float(np.polyfit(z[m], t[m], 1)[0]) if m.sum() >= 5 else np.nan


def _stats(d, prefix):
    a = np.abs(d)
    if not len(d):
        return {f"{prefix}_n": 0}
    return {f"{prefix}_n": int(len(d)), f"{prefix}_median_ms": float(np.median(d)),
            f"{prefix}_median_abs_ms": float(np.median(a)), f"{prefix}_max_abs_ms": float(a.max())}


def checkshot_comparison(cpi, picks, surveys, checkshots, t, analysis_k, ref_wells=None, max_ext=150.0):
    """Per checkshot wellbore: program-vs-checkshot TWT along the CPI samples, picks-vs-checkshot, depth fit."""
    picks = picks.copy()
    picks["KEY"] = picks["WELL"].map(well_key)
    grad = twt_depth_gradient(picks)
    intercept = twt_depth_intercept(picks, grad)
    t0, dt = float(t[0]), float(t[1] - t[0])
    k0, k1 = analysis_k
    tw0, tw1 = 1000.0 * float(t[k0]), 1000.0 * float(t[k1 - 1])
    rows = []
    for key in sorted(checkshots):
        cs = checkshots[key]
        z, tt = cs.TVDSS.to_numpy(float), cs.TWT.to_numpy(float)
        r = {"well": key, "source": cs.attrs.get("source", ""), "kind": cs.attrs.get("kind", ""),
             "curve": cs.attrs.get("curve", ""), "n_levels": int(len(cs)),
             "n_levels_dropped": int(cs.attrs.get("n_dropped", 0)),
             "tvdss_min": float(z.min()), "tvdss_max": float(z.max()),
             "gradient_ms_per_m": _gradient(z, tt), "field_gradient_ms_per_m": grad,
             "twt_at_lateral_tvd_ms": float(np.interp(LATERAL_TVD, z, tt)) if z.min() <= LATERAL_TVD <= z.max()
             else np.nan,
             "cpi_well": key in cpi, "in_reference": bool(ref_wells is None or key in ref_wells)}
        r["md_datum"] = cs.attrs.get("md_datum", "RKB")
        if surveys is not None and key in surveys:  # do the checkshot depths fit this wellbore?
            sv = surveys[key]
            cmd = cs.MD.to_numpy(float)
            if r["md_datum"] == "MSL" and np.isfinite(sv.attrs.get("kb_msl_m", np.nan)):
                cmd = cmd + float(sv.attrs["kb_msl_m"])  # MD below MSL -> MD below the rotary kelly bushing
            ok = (cmd >= sv.MD.min()) & (cmd <= sv.MD.max())
            if ok.sum() >= 5:
                dz = cs.TVDSS.to_numpy(float)[ok] - np.interp(cmd[ok], sv.MD, sv.TVDSS)
                r.update({"tvd_vs_survey_median_m": float(np.median(dz)),
                          "tvd_vs_survey_max_abs_m": float(np.abs(dz).max())})
        wp = picks[picks.KEY == key].dropna(subset=["TWT", "TVDSS"])
        if len(wp):
            pz = -wp.TVDSS.to_numpy(float)
            inr = (pz >= z.min()) & (pz <= z.max())
            d = wp.TWT.to_numpy(float)[inr] - np.interp(pz[inr], z, tt)
            win = (wp.TWT.to_numpy(float)[inr] >= tw0) & (wp.TWT.to_numpy(float)[inr] <= tw1)
            r.update(_stats(d[win], "picks_window"))
            r.update(_stats(d[~win], "picks_overburden"))
        if key in cpi and len(cs):
            md = cpi[key].index.to_numpy(float)
            cls = classify_cpi(cpi[key])
            pos = (position_from_survey(surveys[key], wp, md, grad, intercept, max_ext)
                   if surveys is not None and key in surveys else position_along_well(wp, md, grad, max_ext))
            k = np.rint((pos["twt"] / 1000.0 - t0) / dt)
            ok = (cls >= 0) & np.isfinite(pos["twt"]) & np.isfinite(pos["tvd"]) & (k >= k0) & (k < k1)
            ok &= (pos["tvd"] >= z.min()) & (pos["tvd"] <= z.max())
            if ok.sum():
                tc = np.interp(pos["tvd"][ok], z, tt)
                d = pos["twt"][ok] - tc
                ext = pos["extrapolated"][ok]
                kc = np.rint((tc / 1000.0 - t0) / dt)
                r.update(_stats(d, "cpi"))
                r.update(_stats(d[~ext], "cpi_inside_picks"))
                r.update(_stats(d[ext], "cpi_extrapolated"))
                r.update({"cpi_p95_abs_ms": float(np.quantile(np.abs(d), 0.95)),
                          "cpi_frac_abs_ge_half_sample": float(np.mean(np.abs(d) >= dt * 500.0)),
                          "cpi_frac_abs_ge_one_sample": float(np.mean(np.abs(d) >= dt * 1000.0)),
                          "cpi_same_time_sample_frac": float(np.mean(kc == k[ok]))})
                others = []
                for o, co in checkshots.items():  # the same samples converted with another well's checkshot
                    if o == key or co.attrs.get("source") == cs.attrs.get("source"):
                        continue
                    zo, to = co.TVDSS.to_numpy(float), co.TWT.to_numpy(float)
                    io = (pos["tvd"][ok] >= zo.min()) & (pos["tvd"][ok] <= zo.max())
                    if io.sum():
                        others.append(float(np.median(np.abs(pos["twt"][ok][io] - np.interp(pos["tvd"][ok][io], zo, to)))))
                if others:
                    r.update({"other_checkshots_median_abs_ms": float(np.median(others)),
                              "other_checkshots_max_median_abs_ms": float(np.max(others))})
        rows.append(r)
    return pd.DataFrame(rows), grad


def run_volve_checkshots(pipe, ctx):
    vcfg = pipe.cfg.get("volve_wells", {})
    dcfg = pipe.cfg["datasets"]["volve"]
    vroot = volve_root(dcfg, pipe.cfg["project"]["data_root"])
    path = os.path.join(vroot, vcfg.get("checkshots_zip", "Well logs/08.VSP_VELOCITY.zip"))
    log = pipe.log
    if not os.path.isfile(path):
        log.info(f"[volve] checkshot check skipped: {path} not found")
        return None
    wcfg = dcfg["wells"]
    checkshots = read_volve_checkshots(path)
    cpi = read_cpi_zip(os.path.join(vroot, wcfg["cpi_zip"]), wcfg.get("cpi_pattern", r"OUTPUT_1\.LAS$|_CPI\.las$"),
                       wcfg.get("include"))
    picks = read_volve_picks(first_existing(vroot, wcfg["picks"]))
    surveys = (read_volve_surveys(os.path.join(vroot, wcfg["surveys_zip"]))
               if wcfg.get("trajectory", "picks") == "surveys" else None)
    ref = ctx.ds.reference or {}
    ref_wells = {w["name"] for w in ref.get("wells", [])} or None
    df, grad = checkshot_comparison(cpi, picks, surveys, checkshots, ctx.ds.t, ctx.ds.analysis_k, ref_wells,
                                    float(wcfg.get("max_extrapolation_md", 150.0)))
    with atomic_write(pipe.out / "metrics" / "volve_checkshots.csv", "w") as fh:
        df.to_csv(fh, index=False)
    own = df[df.cpi_well & df.in_reference & (df.get("cpi_n", pd.Series(0, index=df.index)).fillna(0) > 0)]
    uniq = df.sort_values("cpi_well", ascending=False, kind="stable").drop_duplicates("source")  # B&BT2 -> BT2
    lat = uniq.twt_at_lateral_tvd_ms.dropna()
    summary = {"file": os.path.relpath(path, pipe.cfg["project"]["data_root"]).replace("\\", "/"),
               "checkshot_wellbores": sorted(uniq.well), "cpi_wells_with_checkshot": sorted(own.well),
               "field_gradient_ms_per_m": grad,
               "checkshot_gradient_ms_per_m": {r.well: r.gradient_ms_per_m for r in uniq.itertuples()},
               "lateral_tvd_m": LATERAL_TVD, "twt_at_lateral_tvd_ms": {r.well: r.twt_at_lateral_tvd_ms
                                                                       for r in uniq.itertuples()
                                                                       if np.isfinite(r.twt_at_lateral_tvd_ms)},
               "twt_spread_at_lateral_tvd_ms": float(lat.max() - lat.min()) if len(lat) > 1 else None}
    if len(own):
        summary.update({"cpi_samples": int(own.cpi_n.sum()),
                        "cpi_median_abs_ms_max": float(own.cpi_median_abs_ms.max()),
                        "cpi_max_abs_ms": float(own.cpi_max_abs_ms.max()),
                        "cpi_same_time_sample_frac": float(np.average(own.cpi_same_time_sample_frac, weights=own.cpi_n)),
                        "cpi_frac_abs_ge_one_sample": float(np.average(own.cpi_frac_abs_ge_one_sample,
                                                                       weights=own.cpi_n))})
    with open(pipe.out / "metrics" / "volve_checkshots.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    if len(own):
        log.info(f"[volve] checkshot check ({len(own)} CPI wells with their own checkshot, {summary['cpi_samples']} "
                 f"samples): |program TWT - checkshot TWT| median <= {summary['cpi_median_abs_ms_max']:.2f} ms, max "
                 f"{summary['cpi_max_abs_ms']:.2f} ms, same time sample {summary['cpi_same_time_sample_frac']:.3f}; "
                 f"field gradient {grad:.4f} ms/m; TWT spread at {LATERAL_TVD:.0f} m TVDSS between checkshot wells "
                 f"{summary['twt_spread_at_lateral_tvd_ms'] or float('nan'):.1f} ms")
    return df
