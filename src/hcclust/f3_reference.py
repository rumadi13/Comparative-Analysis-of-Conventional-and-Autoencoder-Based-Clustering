"""F3 scoring variants: band restriction and completeness of the interpreted reference.

1. Voxel-level 3-D score. The map-level F1 only sees voxels inside the band of +-``half_window_s`` around the
   interpreted bright-spot time, so false positives above or below the band are not counted. Here every
   evaluation voxel of the 3-D ROI (a random sample of the whole ROI) is scored against the 3-D reference
   "inside the interpreted outline and within the band"; false positives anywhere in the ROI count.
2. Uninterpreted bright anomalies. High-amplitude traces outside the outline count as false positives although
   they may be gas that was not interpreted. The "zone" collects the traces outside the outline whose mean DHI
   score in the band is at least a quantile (``zone_quantiles``, first = primary) of the traces inside it (patches of at least
   ``min_zone_traces`` traces on the map grid). The map F1 is recomputed with the zone left unscored and with
   the zone counted as HC (upper scenario), and the share of each method's false-positive traces in the zone is
   reported.

Map-level conversion (as in the main comparison): a trace is flagged HC when at least ``min_voxels`` of its band
voxels belong to the HC-candidate cluster; flagged traces are compared with the outline on the decimated map grid.

Outputs: ``metrics/f3_reference.csv`` (method x seed), ``metrics/f3_reference_zone.json`` and
``metrics/f3_reference_maps.npz`` (maps for the figure).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import ndimage

from .evaluation.metrics import binary_metrics, hc_cluster_id, hc_presence_map
from .utils import atomic_write


def _band_reference(ctx, idx):
    ref = ctx.ds.reference
    hw = int(round(ref["half_window_s"] / ctx.ds.dt))
    kc = np.rint((ref["zref"] - ctx.ds.t[0]) / ctx.ds.dt).astype(int)
    inpoly = ref["mask2d"][idx[:, 0], idx[:, 1]]
    inband = np.abs(idx[:, 2] - kc[idx[:, 0], idx[:, 1]]) <= hw
    return inpoly, inband


def bright_zone(dhi_band, band_idx, mask2d, step, quantile=0.5, min_traces=25):
    """Traces outside the outline as bright as the typical trace inside it (connected patches)."""
    shape = mask2d.shape
    lin = band_idx[:, 0] * shape[1] + band_idx[:, 1]
    s = np.bincount(lin, weights=dhi_band, minlength=shape[0] * shape[1])
    c = np.bincount(lin, minlength=shape[0] * shape[1])
    bmap = np.full(shape[0] * shape[1], np.nan)
    bmap[c > 0] = s[c > 0] / c[c > 0]
    bmap = bmap.reshape(shape)
    seen = np.isfinite(bmap)
    inside = seen & mask2d
    thr = float(np.nanquantile(bmap[inside], quantile)) if inside.any() else np.inf
    cand = seen & ~mask2d & (np.nan_to_num(bmap, nan=-np.inf) >= thr)
    sub = cand[::step, ::step]
    lab, n = ndimage.label(sub, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())
    keep = np.zeros_like(sub)
    comps = []
    poly_sub = ndimage.binary_dilation(mask2d[::step, ::step], iterations=2)
    for c_ in range(1, n + 1):
        if sizes[c_] >= min_traces:
            m = lab == c_
            keep |= m
            ii, jj = np.nonzero(m)
            comps.append({"n_traces": int(m.sum()), "row_centroid": float(ii.mean() * step),
                          "col_centroid": float(jj.mean() * step), "touches_outline": bool((m & poly_sub).any())})
    zone = np.zeros_like(mask2d)
    zone[::step, ::step] = keep
    return zone, bmap, thr, comps


def run_f3_reference(pipe, datasets):
    fcfg = pipe.cfg.get("f3_reference", {})
    if not fcfg.get("enabled", True) or "f3" not in datasets:
        return None
    ctx = pipe.prepare("f3")
    ref = ctx.ds.reference or {}
    if ref.get("type") != "polygon_window":
        return None
    shape2d = ctx.ds.amp.shape[:2]
    E, B = ctx.sets["eval"], ctx.sets["band"]
    P_eval = ctx.fs.points(E)
    dhi_eval = pipe.dhi_score(ctx, P_eval)
    dhi_band = pipe.dhi_score(ctx, ctx.fs.points(B))
    inpoly, inband = _band_reference(ctx, E)
    true_vox = inpoly & inband
    step, mv = int(ref.get("map_step", 2)), int(ref.get("min_voxels", 2))
    qs = [float(q) for q in fcfg.get("zone_quantiles", [0.25, 0.1, 0.5])]   # first = primary
    mt = int(fcfg.get("min_zone_traces", 25))
    zones = {q: bright_zone(dhi_band, B, ref["mask2d"], step, q, mt) for q in qs}
    zone, bmap, thr, comps = zones[qs[0]]
    mask2d = ref["mask2d"]

    def score(pred_eval, pred_band):
        r = {}
        fp = pred_eval & ~true_vox
        r.update({f"vox_{a}": b for a, b in binary_metrics(pred_eval, true_vox).items()})
        r["vox_flagged_frac"] = float(pred_eval.mean())
        r["fp_outside_band_frac"] = float((fp & ~inband).sum() / max(fp.sum(), 1))
        pres, seen = hc_presence_map(B, pred_band, shape2d, mv)
        r["map_f1"] = binary_metrics(pres[seen], mask2d[seen])["f1"]
        s2 = seen & ~zone
        r["map_f1_zone_unknown"] = binary_metrics(pres[s2], mask2d[s2])["f1"]
        r["map_f1_zone_positive"] = binary_metrics(pres[seen], (mask2d | zone)[seen])["f1"]
        fpt = pres & ~mask2d & seen
        r["fp_in_zone_frac"] = float((fpt & zone).sum() / max(fpt.sum(), 1))
        for q in qs[1:]:  # other zone thresholds (sensitivity of the sensitivity analysis)
            zq = zones[q][0]
            sq = seen & ~zq
            r[f"map_f1_zone_unknown_q{int(round(100 * q))}"] = binary_metrics(pres[sq], mask2d[sq])["f1"]
            r[f"fp_in_zone_frac_q{int(round(100 * q))}"] = float((fpt & zq).sum() / max(fpt.sum(), 1))
        return r, pres

    rows, km_map = [], None
    for m in pipe.enabled_methods():
        for seed in pipe.seeds:
            p = pipe._pred_path("f3", m, seed)
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                le, lb, k = z["labels__eval"], z["labels__band"], int(z["k"])
            hc = hc_cluster_id(le, dhi_eval, k)
            r, pres = score(le == hc, lb == hc)
            rows.append({"dataset": "f3", "source": "main", "method": m, "seed": seed, **r})
            if m == fcfg.get("map_method", "kmeans") and seed == pipe.seeds[0]:
                km_map = pres
    bp = pipe.out / "metrics" / "dhi_baseline.csv"
    if bp.exists():  # threshold baselines (no clustering), same scoring
        bl = pd.read_csv(bp)
        bl = bl[(bl.dataset == "f3") & (bl.score == "dhi") & bl.rule.isin(fcfg.get("baseline_rules",
                                                                                   ["matched", "mean_plus_1sd"]))]
        for _, b in bl.iterrows():
            r, _ = score(dhi_eval > b.threshold, dhi_band > b.threshold)
            rows.append({"dataset": "f3", "source": "dhi_baseline", "method": f"dhi:{b.rule}", "seed": int(b.seed),
                         **r})
    df = pd.DataFrame(rows)
    with atomic_write(pipe.out / "metrics" / "f3_reference.csv", "w") as fh:
        df.to_csv(fh, index=False)
    ds = ctx.ds
    pr_r, pr_c = np.nonzero(mask2d)
    info = {"quantile": qs[0], "threshold_dhi": thr, "min_traces": mt, "map_step": step,
            "other_quantiles": {f"{q:g}": {"threshold_dhi": zones[q][2], "n_zone_traces": int(zones[q][0].sum()),
                                           "n_components": len(zones[q][3])} for q in qs[1:]},
            "n_zone_traces": int(zone.sum()), "n_ref_traces": int(mask2d[::step, ::step].sum()),
            "n_components": len(comps), "components": comps,
            "n_ref_voxels_eval": int(true_vox.sum()), "n_eval": int(len(E)),
            "outline_centroid": {"inline": float(np.interp(pr_r.mean(), np.arange(ds.ils.size), ds.ils)),
                                 "crossline": float(np.interp(pr_c.mean(), np.arange(ds.xls.size), ds.xls))}}
    for c in comps:
        c["inline"] = float(np.interp(c["row_centroid"], np.arange(ds.ils.size), ds.ils))
        c["crossline"] = float(np.interp(c["col_centroid"], np.arange(ds.xls.size), ds.xls))
    with open(pipe.out / "metrics" / "f3_reference_zone.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, default=float)
    with atomic_write(pipe.out / "metrics" / "f3_reference_maps.npz") as fh:
        np.savez_compressed(fh, dhi_map=bmap.astype(np.float32), zone=zone, mask2d=mask2d, ils=ds.ils, xls=ds.xls,
                            method_map=(km_map if km_map is not None else np.zeros_like(mask2d)), step=step)
    main = df[df.source == "main"].groupby("method")[["map_f1", "map_f1_zone_unknown", "vox_f1"]].mean()
    pipe.log.info(f"[f3] reference zone: {info['n_zone_traces']} traces in {len(comps)} patches "
                  f"(reference {info['n_ref_traces']}); 3-D reference voxels in the evaluation sample: "
                  f"{info['n_ref_voxels_eval']}/{len(E)}; " +
                  ", ".join(f"{m} map {r.map_f1:.3f}/zone-unscored {r.map_f1_zone_unknown:.3f}/voxel {r.vox_f1:.3f}"
                            for m, r in main.iterrows()))
    return df
