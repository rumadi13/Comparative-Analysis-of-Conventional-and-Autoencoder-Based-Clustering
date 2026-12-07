"""Auto-generated results report (output/REPORT.md) summarising data, results and provenance."""
from __future__ import annotations

import datetime as _dt
import glob
import os

import numpy as np
import pandas as pd

from ..config import portable_path
from ..models import METHOD_LABELS
from ..utils import load_json

_DSN = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}


DEGENERATE_FRAC = 0.95  # HC-candidate cluster covering >= 95 % of the voxels: the "detection" is degenerate


def degenerate_methods(metrics, key, thr: float = DEGENERATE_FRAC) -> list:
    """Methods whose HC-candidate cluster covers, on average, >= thr of the voxels on ``key`` (e.g. DBSCAN
    putting almost everything into one density-connected cluster): their reference scores equal the class
    prevalence (all-HC labelling), not detection."""
    if metrics.empty or "hc_volume_frac" not in metrics:
        return []
    d = metrics[metrics.dataset == key]
    s = d.groupby("method")["hc_volume_frac"].mean()
    return sorted(s[s >= thr].index)


def _best(metrics, key, col, higher=True):
    d = metrics[metrics.dataset == key]
    d = d[~d.method.isin(degenerate_methods(metrics, key))]  # degenerate partitions cannot be "best"
    if d.empty or col not in d or d[col].isna().all():
        return None
    g = d.groupby("method")[col].agg(["mean", "std"])
    if col == "stability_ari_mean" and "stability_ari_std" in d:  # s.d. over seed pairs, not rows
        g["std"] = d.groupby("method")["stability_ari_std"].mean()
    m = g["mean"].idxmax() if higher else g["mean"].idxmin()
    return m, g.loc[m, "mean"], g.loc[m, "std"]


def _family_median(metrics, key, col):
    d = metrics[metrics.dataset == key]
    if d.empty or col not in d:
        return {}
    per_method = d.groupby(["family", "method"])[col].mean().reset_index()
    return per_method.groupby("family")[col].median().to_dict()


def _checkshot_note(out) -> str:
    """One sentence on the checkshot / VSP check of the Volve time-depth conversion (Table 22), if it ran."""
    p = out / "metrics" / "volve_checkshots.json"
    try:
        s = load_json(p) if p.exists() else {}
        if not s.get("cpi_wells_with_checkshot"):
            return ""
        w = ", ".join(s["cpi_wells_with_checkshot"])
        dt = float(s.get("dt_ms", 4.0))
        n_shift = max(1, int(np.ceil(s["cpi_max_abs_ms"] / dt - 1e-9)))  # time shifts of Table 21: ±1 and ±2 samples
        within = (f"within the ±{n_shift}-sample time shifts of the mis-tie test (Table 21)" if n_shift <= 2 else
                  "larger than the ±2-sample time shifts of the mis-tie test (Table 21)")
        return (f" For the {len(s['cpi_wells_with_checkshot'])} CPI wells with their own checkshot/VSP ({w}) the "
                f"program TWT differs from the checkshot TWT by at most {s['cpi_max_abs_ms']:.1f} ms (median |Δ| ≤ "
                f"{s['cpi_median_abs_ms_max']:.1f} ms; {100 * s['cpi_frac_abs_ge_one_sample']:.0f} % of "
                f"{s['cpi_samples']} samples off by a full {dt:g} ms sample or more), i.e. {within}, "
                f"whereas the TWT at 3000 m TVDSS varies by {s['twt_spread_at_lateral_tvd_ms']:.0f} ms between the "
                "checkshot wells, so the per-well tie is more accurate than one field-wide checkshot function "
                "(Table 22).")
    except Exception:  # noqa: BLE001
        return ""


def _avo_note(out) -> str:
    """Sentence on the Volve AVO extension (Table 23), if it ran."""
    try:
        s = load_json(out / "metrics" / "avo_summary.json") if (out / "metrics" / "avo_summary.json").exists() else {}
        e = pd.read_csv(out / "metrics" / "avo_effects.csv") if (out / "metrics" / "avo_effects.csv").exists() \
            else pd.DataFrame()
        if not s or e.empty:
            return ""
        d = e[(e.comparison == "post_avo - post") & (e.metric == "oracle_f1")]
        w = e[(e.comparison == "angle_windows - post_windows") & (e.metric == "oracle_f1")]
        txt = (f" Adding four AVO attributes from the Volve near/mid/far stacks (two-term Shuey A, B, A·B, far–near "
               f"envelope) changes the oracle HC F1 by {d.mean_diff.min():+.3f} to {d.mean_diff.max():+.3f} over "
               f"{len(d)} algorithms" if len(d) else " An AVO extension was run")
        if len(w):
            txt += (f"; window autoencoders on the angle-stack waveforms differ from the post-stack windows by "
                    f"{w.mean_diff.min():+.3f} to {w.mean_diff.max():+.3f}")
        best = s.get("best") or {}
        txt += (f"; {s.get('n_above_baseline', 0)} of {s.get('n_cells', 0)} input × algorithm cells exceed the "
                f"all-HC baseline ({s.get('all_hc_baseline_f1', float('nan')):.3f}; best "
                f"{best.get('oracle_f1', float('nan')):.3f})")
        bp = out / "metrics" / "avo_bootstrap.csv"
        b = pd.read_csv(bp) if bp.exists() else pd.DataFrame()
        if not b.empty:
            b = b[b.method != "__baseline__"]
            sig = b[b.diff_ci_low > 0].sort_values("oracle_f1", ascending=False)
            lab = {"post": "post-stack", "post_avo": "post-stack + AVO", "avo": "AVO only",
                   "ae_post_avo": "AE on post-stack + AVO", "post_windows": "post-stack windows",
                   "angle_windows": "angle-stack windows"}
            if len(sig):
                txt += ("; with the wells resampled (block bootstrap as in Table 21) the interval of the difference to "
                        "the baseline excludes zero for " + ", ".join(
                            f"{lab.get(r.representation, r.representation)} {METHOD_LABELS.get(r.algorithm, r.algorithm)} "
                            f"({r.diff:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}])" for r in sig.itertuples())
                        + f" ({len(sig)} of {len(b)} cells, no correction for multiple comparisons)")
            else:
                txt += "; with the wells resampled (block bootstrap as in Table 21) no cell is clearly above the baseline"
        return txt + " (Table 23)."
    except Exception:  # noqa: BLE001
        return ""


def _volve_dhi_note(out) -> str:
    p = out / "metadata" / "dataset_volve.json"
    if not p.exists():
        return ""
    m = load_json(p)
    cam = m.get("class_attribute_means")
    if not cam:
        return ""
    parts = ", ".join(f"{k if k.startswith('HC') else k.lower()} {v['envelope']:.2f}" for k, v in cam.items())
    env = {k: v["envelope"] for k, v in cam.items()}
    hc = env.get("HC-bearing reservoir")
    others = [v for k, v in env.items() if k != "HC-bearing reservoir"]
    if hc is not None and others and hc < min(others):
        tail = "i.e. the HC-bearing (oil) sands are the dimmest class and do not form a bright spot."
    elif hc is not None and others and hc > max(others):
        tail = "i.e. the HC-bearing sands are the brightest class."
    else:
        tail = "i.e. the HC-bearing class is not separated by amplitude strength alone."
    where = "Volve synthetic data" if m.get("volve_mode") == "synthetic" else "Volve well-path voxels"
    return f" On the {where} the mean envelope per class is: {parts} (RMS-normalised units), {tail}"


def _volve_data_note(out, cfg) -> str:
    vcfg = cfg["datasets"]["volve"]
    if vcfg.get("mode", "segy") == "synthetic":
        return ("> **Volve (synthetic mode).** Volve enters the comparison as well-log-constrained synthetic seismic "
                "with petrophysical labels computed from the LAS logs (`datasets.volve.mode: synthetic`).")
    p = out / "metadata" / "dataset_volve.json"
    m = load_json(p) if p.exists() else {}
    stacks = ", ".join(s.split("_PSDM_")[1].split("_")[0].lower() for s in m.get("stacks", []) if "_PSDM_" in s)
    cnt = m.get("reference_class_counts", {})
    vroot = portable_path(m.get("data_root") or vcfg.get("root"), cfg)
    picks = portable_path(m.get("picks_file") or "", cfg)
    return ("> **Volve data.** Real 3D seismic from `" + vroot + "`: the ST0202 PZ PSDM angle stacks "
            f"({stacks or 'near, mid, far'}) in PP time are averaged into one full-stack-equivalent volume. "
            f"Reference labels are the operator's CPI petrophysics (PHIF, SW, VSH) of {len(m.get('wells', []))} wells, "
            "classified with cut-offs and upscaled to the "
            f"{m.get('n_reference_voxels', 0):,} seismic voxels along the well paths ("
            + ", ".join(f"{n} {k if k.startswith('HC') else k.lower()}" for k, n in cnt.items()) +
            "). Because the folder contains no deviation surveys, the wells are positioned with the official well "
            "picks (MD, TVDSS, TWT, Easting, Northing per formation top" + (f"; `{picks}`" if picks else "") +
            ") by interpolation in MD; at reservoir level the "
            "pick TWTs agree with the interpreted BCU and Hugin horizons to within about one sample (median offset "
            "below 4 ms at BCU and top Hugin).")


def _clusters_note(out, pipe, metrics, datasets) -> list:
    """Paragraph on the number of clusters (HDBSCAN, DBSCAN behaviour)."""
    L = []
    parts = []
    for key in datasets:
        nm = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}.get(key, key)
        bits = []
        nk = out / "metrics" / f"natural_k_{key}.json"
        if nk.exists():
            j = load_json(nk)
            hd = [v for k, v in j.items() if k.startswith("hdbscan_mcs") and isinstance(v, dict)]
            if hd:
                bits.append("HDBSCAN finds " + " / ".join(f"{h['n_clusters']} clusters ({h['noise_frac']:.0%} noise)"
                                                          for h in hd))
        if not metrics.empty and "largest_cluster_frac" in metrics:
            dd = metrics[(metrics.dataset == key) & (metrics.method == "dbscan")]
            if len(dd):
                bits.append(f"DBSCAN puts {dd['largest_cluster_frac'].mean():.0%} of the voxels in one cluster")
        if bits:
            parts.append(f"{nm}: " + "; ".join(bits))
    if parts:
        L += ["", f"- **Number of clusters.** All methods use k = {pipe.k}. Data-driven indications (Table10): "
              + ". ".join(parts) + ". The attribute space has weak natural cluster structure (one dominant density "
              "mode), so k is a modelling choice; its effect is shown by the k-sensitivity analysis (Fig07, Table9)."]
    return L


def _noise_note(out, pipe) -> list:
    p = out / "metrics" / "noise_sweep.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df["base"] = (df["base_dataset"].fillna(df["dataset"].str.split("_snr").str[0]) if "base_dataset" in df
                  else df["dataset"].str.split("_snr").str[0])
    L = []
    for base, col, lab in [("f3", "f1", "map F1"), ("volve", "ari", "ARI")]:
        d = df[df.base == base]
        if d.empty or col not in d:
            continue
        per = d.groupby(["family", "method", "snr_db"])[col].mean().reset_index()
        med = per.groupby(["family", "snr_db"])[col].median().unstack("snr_db")
        hi, lo = max(med.columns), min(med.columns)
        txt = ", ".join(f"{f} {med.loc[f, hi]:.3f} → {med.loc[f, lo]:.3f}" for f in med.index)
        L.append(f"- **Noise robustness ({ {'f3': 'F3', 'volve': 'Volve'}[base] }, {lab}, family medians "
                 f"{hi:g} dB → {lo:g} dB added noise):** {txt}.")
    return [""] + L if L else []


def _ablation_note(out) -> list:
    p = out / "metrics" / "ablation_long.csv"
    if not p.exists():
        return []
    from ..ablation import POOLED, REP_LABELS, ablation_summary, detection_label, min_wilcoxon_p
    from .tables import abl_cell_label
    df = pd.read_csv(p)
    S = ablation_summary(df, out)
    res = S["tests"]
    short = lambda k: REP_LABELS.get(k, k).split(" (")[0]  # noqa: E731
    def names(ks):
        ks = [short(k) for k in ks]
        return " and ".join([", ".join(ks[:-1]), ks[-1]]) if len(ks) > 1 else "".join(ks)

    def eff(r):
        f, a = r["representation"], r["algorithm"]
        best = min(f["avg_ranks"], key=f["avg_ranks"].get)
        return (f"representation effect χ² = {f['statistic']:.1f}, p = {f['p_value']:.2g} (best rank: {short(best)}); "
                f"algorithm effect χ² = {a['statistic']:.1f}, p = {a['p_value']:.2g}")

    def wil(r):
        return "; ".join(f"{short(k)} {v['median_diff']:+.3f} (higher in {v.get('wins', 0)}/{v['n']}, p = {v['p_value']:.2g})"
                         for k, v in r.get("latent_vs_attributes", {}).items())

    L = ["", "### Representation × algorithm ablation", ""]
    f3 = res.get(detection_label("f3"))
    if f3 and f3["representation"].get("avg_ranks"):
        L.append(f"- **F3 map F1:** {eff(f3)}. Latent − attributes, paired over seed × algorithm: {wil(f3)}.")
        bc = f3.get("best_cell") or {}
        if bc and bc["best"] != bc["best_main"]:
            L.append(f"  - Best cell {abl_cell_label(*bc['best'])} ({bc['best_mean']:.3f}) vs best main-comparison cell "
                     f"{abl_cell_label(*bc['best_main'])} ({bc['best_main_mean']:.3f}): Δ mean {bc['mean_diff']:+.3f}, "
                     f"higher in {bc['wins']}/{bc['n']} seeds (Wilcoxon p = {bc['p_value']:.2g}; with {bc['n']} seeds "
                     f"the smallest attainable p is {min_wilcoxon_p(bc['n']):.4g}).")
    vo = res.get(detection_label("volve"))
    if vo and vo["representation"].get("avg_ranks"):
        L.append(f"- **Volve oracle F1:** {eff(vo)}. Latent − attributes: {wil(vo)}.")
        if S.get("volve_n_above") is not None:
            L.append(f"  - Only {S['volve_n_above']} of {S['volve_n_cells']} cells exceed the all-HC prevalence baseline "
                     f"F1 = {S['volve_base']:.3f} (maximum {S['volve_max']:.3f}, {abl_cell_label(*S['volve_max_cell'])}); "
                     "the latent − attribute differences are differences between near-baseline partitions and do not "
                     "indicate detection.")
    for lab in (POOLED, "Silhouette (attribute space)", "Stability (ARI across seeds)"):
        r = res.get(lab)
        if r and r["representation"].get("avg_ranks"):
            L.append(f"- {lab}: {eff(r)}. Median difference latent − attributes: {wil(r)}.")
    # ------------------------------------------------------------ interpretation
    parts = []
    bc = S["f3_best"]
    if S["latent_best_f3"]:
        parts.append(f"the highest F3 map F1 comes from a learned representation clustered with another algorithm than "
                     f"in the main comparison ({abl_cell_label(*bc['best'])}, {bc['best_mean']:.3f}, above "
                     f"{abl_cell_label(*bc['best_main'])} in all {bc['n']} seeds), so the fixed pairings of the main "
                     "comparison understate what the learned representations can do; with "
                     f"{bc['n']} seeds this advantage cannot reach p < 0.05")
    elif bc:
        parts.append(f"no learned representation consistently beats the best main-comparison cell on F3 "
                     f"({abl_cell_label(*bc['best_main'])}, {bc['best_main_mean']:.3f})")
    if S["f3_better"]:
        parts.append(f"averaged over the algorithms, {names(S['f3_better'])} improve on the attributes on F3")
    else:
        parts.append("averaged over the algorithms, no learned representation is significantly better than the "
                     "attributes on F3" + (f" ({names(S['f3_worse'])} significantly worse)" if S["f3_worse"] else ""))
    if S["pooled_driven_by_volve"]:
        parts.append(f"the significant pooled latent − attribute differences ({names(S['pooled_driven_by_volve'])}) "
                     "come from Volve, where all cells are near the prevalence baseline")
    if S["less_stable"]:
        parts.append(f"{names(S['less_stable'])} are significantly less stable across seeds (median Δ ARI " +
                     ", ".join(f"{short(k)} {S['stability_diff'][k]:+.2f}" for k in S["less_stable"]) +
                     "), partly because every seed trains a different network")
    if S["f3_failing_algs"]:
        parts.append(f"{', '.join(METHOD_LABELS.get(a, a) for a in S['f3_failing_algs'])} fails in every "
                     "representation, so the algorithm matters as much as the representation")
    if parts:
        L += ["", "**Interpretation.**", ""] + [f"- {t[0].upper()}{t[1:]}." for t in parts]
    return L


def _convergence_note(out, pipe) -> list:
    """Training convergence, effect of converged training, latent-dimension sensitivity."""
    from ..latent import convergence_table
    L = []
    t = convergence_table(out)
    if not t.empty:
        L += ["", "### Training convergence of the autoencoders", ""]
        for m, d in t.groupby("method"):
            conv = int(d.stop_reason.isin(["early_stop", "converged"]).sum())
            ep = d.epochs_run
            txt = (f"- {METHOD_LABELS.get(m, m)}: converged before the cap in {conv}/{len(d)} runs; epochs run median "
                   f"{ep.median():.0f} (range {ep.min():.0f}–{ep.max():.0f})")
            if m == "dec" and "final_label_change" in d and d.final_label_change.notna().any():
                txt += f"; final label change median {100 * d.final_label_change.median():.2f}%"
            L.append(txt + ".")
    arch = out / pipe.cfg.get("convergence", {}).get("archive", "archive/ae60") / "metrics" / "metrics_long.csv"
    cur = out / "metrics" / "metrics_long.csv"
    if arch.exists() and cur.exists():
        a, c = pd.read_csv(arch), pd.read_csv(cur)
        parts = []
        for m in ("ae_kmeans", "cae_kmeans", "vae_gmm", "dec"):
            sa = a[(a.method == m) & (a.dataset == "f3")]["f1"]
            sc = c[(c.method == m) & (c.dataset == "f3")]["f1"]
            if sa.notna().any() and sc.notna().any():
                parts.append(f"{METHOD_LABELS.get(m, m)} {sa.mean():.3f} → {sc.mean():.3f}")
        if parts:
            L.append(f"- Effect on F3 map F1 (60-epoch models → converged models): {'; '.join(parts)}.")
    p = out / "metrics" / "latent_sensitivity.csv"
    if p.exists():
        df = pd.read_csv(p)
        if not df.empty and "f1" in df:
            L += ["", "### Latent-dimension sensitivity", ""]
            f3 = df[df.dataset == "f3"]
            for (m, a), g in f3.groupby(["method", "algorithm"]):
                mu = g.groupby("latent_dim")["f1"].mean()
                L.append(f"- {METHOD_LABELS.get(m, m).split('+')[0]} latent + {METHOD_LABELS.get(a, a)} (F3 map F1): " +
                         ", ".join(f"{int(k)}-D {v:.3f}" for k, v in mu.items()) + ".")
            if "stop_reason" in df:
                fits = df.drop_duplicates(["dataset", "method", "latent_dim", "seed"])
                cap = fits[fits.stop_reason == "max_epochs"]
                where = ", ".join(f"{_DSN.get(k, k)} {METHOD_LABELS.get(m, m).split('+')[0]} {int(z)}-D ×{len(g)}"
                                  for (k, m, z), g in cap.groupby(["dataset", "method", "latent_dim"]))
                L.append(f"- Trainings that reached the epoch cap before the early-stopping rule: {len(cap)} of "
                         f"{len(fits)}" + (f" ({where}); these cells are not fully converged (Table 13)." if len(cap)
                                           else "."))
    return L


def _baselines_cross_k_note(out, pipe, metrics) -> list:
    """Attribute autoencoder, DHI-threshold baseline and cross-k results."""
    L = []
    p = out / "metrics" / "attribute_ae.csv"
    if p.exists():
        from ..attribute_ae import REP_LABELS as AREP, attribute_ae_facts, compare_to_attributes
        df = pd.read_csv(p)
        f = attribute_ae_facts(df)
        if f.get("f3"):
            L += ["", "### Autoencoder on the attribute vector (same input as the conventional methods)", ""]
            for key, lab in (("f3", "F3 map F1"), ("volve", "Volve oracle F1")):
                if key not in f:
                    continue
                c = compare_to_attributes(df, key, f[key]["metric"])
                ae = c[c.representation == "ae_attr"]
                fk = f[key]
                L.append(f"- {lab}: best cell {AREP[fk['best'][0]]} ({fk['best'][1]}-D) × "
                         f"{METHOD_LABELS.get(fk['best'][2], fk['best'][2])} = {fk['best_mean']:.3f}; best raw-attribute "
                         f"cell {METHOD_LABELS.get(fk['attributes_best'][1], '')} = {fk['attributes_best_mean']:.3f}. "
                         f"AE-on-attributes cells with the 95 % interval of the paired difference above zero: "
                         f"{fk['ae_better']}/{fk['ae_cells']}, below zero: {fk['ae_worse']}/{fk['ae_cells']}.")
                for _, r in ae.sort_values(["algorithm", "latent_dim"]).iterrows():
                    L.append(f"  - AE {int(r.latent_dim)}-D × {METHOD_LABELS.get(r.algorithm, r.algorithm)}: "
                             f"{r['mean']:.3f} (Δ {r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], "
                             f"{r.wins}/{r.n} seeds higher)")
            rec = f.get("recon", {})
            if rec:
                parts = [f"{k.split('|')[1].replace('_attr', '').upper()} {k.split('|')[2]}-D {v:.3f}"
                         for k, v in rec.items() if k.startswith("f3|")]
                L.append(f"- F3 reconstruction MSE of the standardised attributes (evaluation voxels): {', '.join(parts)}.")
    p = out / "metrics" / "dhi_baseline.csv"
    if p.exists():
        from ..dhi_baseline import RULE_LABELS, SCORE_LABELS, dhi_facts
        df = pd.read_csv(p)
        f = dhi_facts(df, metrics)
        if f.get("f3"):
            L += ["", "### DHI-threshold baseline (no clustering)", ""]
            f3 = f["f3"]
            g = df[df.dataset == "f3"].groupby(["score", "rule"])["f1"].mean()
            for (sc, rule), v in g.items():
                if sc == "dhi":
                    L.append(f"- F3 map F1, threshold on the DHI score, {RULE_LABELS.get(rule, rule).lower()}: {v:.3f}.")
            bl = f3["best_label_free"]
            L.append(f"- Best label-free threshold: {SCORE_LABELS.get(bl[0], bl[0])}, {RULE_LABELS.get(bl[1], bl[1]).lower()} "
                     f"= {f3['best_label_free_value']:.3f}; best clustering method of the main comparison: "
                     f"{METHOD_LABELS.get(f3.get('best_method'), f3.get('best_method'))} = "
                     f"{f3.get('best_method_value', np.nan):.3f}.")
    p = out / "metrics" / "k_cross.csv"
    if p.exists():
        from ..k_cross import DETECT, cell_label, k_cross_facts
        df = pd.read_csv(p)
        kr = tuple(int(k) for k in pipe.cfg.get("k_cross", {}).get("summary_k", [4, 10]))
        f = k_cross_facts(df, kr, pipe.k)
        if any(k in f for k in DETECT):
            L += ["", f"### Results across k (k = {', '.join(str(k) for k in f['k_values'])}, all seeds)", ""]
            for key in ("f3", "volve"):
                if key not in f:
                    continue
                fk = f[key]
                lab = DETECT[key][1]
                top = sorted(fk["range_mean"].items(), key=lambda kv: -kv[1])[:5]
                L.append(f"- {lab}, mean over k = {kr[0]}–{kr[1]}: " +
                         ", ".join(f"{cell_label(c)} {v:.3f}" for c, v in top) +
                         f"; Kendall's W of the main-method ranking across k = {fk['kendall_w']:.2f}.")
                for name, r in fk["comparisons"].items():
                    if r:
                        L.append(f"  - {cell_label(r['a'])} − {cell_label(r['b'])}: {r['mean_diff']:+.3f} "
                                 f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], {r['wins']}/{r['n']} seeds, higher at "
                                 f"{r['k_above']}/{r['n_k']} k values (Wilcoxon p = {r['p_value']:.3g}).")
    return L


def volve_ablation_sentence(out) -> str:
    """Wording for the Volve ablation result against the prevalence baseline, with the seed spread."""
    p = out / "metrics" / "ablation_long.csv"
    meta = out / "metadata" / "dataset_volve.json"
    if not (p.exists() and meta.exists()):
        return ""
    df = pd.read_csv(p)
    d = df[df.dataset == "volve"].dropna(subset=["oracle_f1"]) if "oracle_f1" in df else pd.DataFrame()
    cnt = load_json(meta).get("reference_class_counts") or {}
    n = sum(cnt.values())
    if d.empty or not n:
        return ""
    prev = cnt.get("HC-bearing reservoir", 0) / n
    base = 2 * prev / (1 + prev)
    g = d.groupby(["representation", "algorithm"])["oracle_f1"]
    mu, sd = g.mean(), g.std()
    above = mu[mu > base]
    if above.empty:
        return (f"None of the {len(mu)} representation × algorithm combinations exceeds the all-HC prevalence baseline "
                f"(F1 = {base:.3f}); none separates the HC class.")
    best = above.idxmax()
    gap, s = float(above.max() - base), float(sd[best])
    return (f"Only {len(above)} of the {len(mu)} combinations exceed the all-HC prevalence baseline (F1 = {base:.3f}), "
            f"by at most {gap:.3f}, which is {'within' if gap <= s else 'larger than'} the seed-to-seed spread of that "
            f"cell (s.d. {s:.3f}); none separates the HC class.")


def _robustness_note(out, pipe) -> list:
    """Per-dataset statistics and effect sizes, F3 scoring variants, Volve well robustness."""
    L = []
    sp = out / "metrics" / "statistics_per_dataset.json"
    if sp.exists():
        st = load_json(sp)
        L += ["", "### Per-dataset statistics (primary) and effect sizes", ""]
        for key, r in st.get("tests", {}).items():
            L.append(f"- {r['label']}: Friedman χ² = {r['statistic']:.2f}, p = {r['p_value']:.3g} ({r['n_blocks']} seeds "
                     f"as blocks, {r['k']} methods), Kendall's W = {r['kendall_w']:.2f}, Nemenyi CD = {r['cd']:.2f}.")
        for e in st.get("effects", []):
            if e.get("kind") == "best of family (biased)":
                continue
            lab = lambda c: (c.split(":")[0].replace("family", "median") + " " + c.split(":")[1]  # noqa: E731
                             if ":" in c else METHOD_LABELS.get(c, c))
            L.append(f"  - {e['dataset']}: {lab(e['a'])} − {lab(e['b'])} = {e['mean_diff']:+.3f} "
                     f"[{e['ci_low']:+.3f}, {e['ci_high']:+.3f}], {e['wins']}/{e['n']} seeds, TOST p = "
                     f"{e['p_tost']:.3g} → {e['verdict']}.")
    s = volve_ablation_sentence(out)
    if s:
        L += ["", "### Volve ablation against the prevalence baseline (wording for the manuscript)", "", f"- {s}"]
    zp, fp = out / "metrics" / "f3_reference_zone.json", out / "metrics" / "f3_reference.csv"
    if zp.exists() and fp.exists():
        z, df = load_json(zp), pd.read_csv(fp)
        mu = df[df.source == "main"].groupby("method")[["map_f1", "map_f1_zone_unknown", "map_f1_zone_positive",
                                                        "vox_f1", "fp_in_zone_frac"]].mean()
        L += ["", "### F3 scoring variants", "",
              f"- Bright zone outside the interpreted outline: {z['n_zone_traces']} map traces in {z['n_components']} "
              f"patches (reference outline: {z['n_ref_traces']} traces); "
              f"{sum(c['n_traces'] for c in z['components'] if not c['touches_outline'])} traces in patches that do not "
              "touch the outline."]
        for m, r in mu.sort_values("map_f1", ascending=False).head(6).iterrows():
            L.append(f"  - {METHOD_LABELS.get(m, m)}: map F1 {r.map_f1:.3f}; bright zone unscored "
                     f"{r.map_f1_zone_unknown:.3f}; zone counted HC {r.map_f1_zone_positive:.3f}; voxel-level F1 "
                     f"{r.vox_f1:.3f}; {100 * r.fp_in_zone_frac:.0f}% of its false-positive traces in the zone.")
    bp = out / "metrics" / "volve_bootstrap.csv"
    if bp.exists():
        bs = pd.read_csv(bp)
        b = bs[bs.method == "__baseline__"]
        mm = bs[bs.method != "__baseline__"]
        if len(b) and len(mm):
            b = b.iloc[0]
            pos = mm[mm.diff_ci_low > 0]
            L += ["", "### Volve well robustness", "",
                  f"- All-HC baseline F1 {b.oracle_f1:.3f} (well bootstrap [{b.ci_low:.3f}, {b.ci_high:.3f}], "
                  f"{int(b.n_wells)} wells). Methods whose bootstrap interval of the difference to the baseline lies "
                  f"above zero: {', '.join(METHOD_LABELS.get(m, m) for m in pos.method) or 'none'}."]
            sh = out / "metrics" / "volve_wells.csv"
            if sh.exists():
                s_ = pd.read_csv(sh)
                g = s_[s_.shift_label != "0"].groupby(["method", "shift_label"])["oracle_f1"].mean()
                rng = g.groupby("method").agg(["min", "max"])
                top = mm.sort_values("oracle_f1", ascending=False).head(4)
                for _, r in top.iterrows():
                    if r.method in rng.index:
                        L.append(f"  - {METHOD_LABELS.get(r.method, r.method)}: oracle F1 {r.oracle_f1:.3f}; under "
                                 f"mis-tie shifts {rng.loc[r.method, 'min']:.3f}–{rng.loc[r.method, 'max']:.3f}; "
                                 f"Δ to baseline {r['diff']:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}].")
    return L


def make_report(pipe, datasets):
    out = pipe.out
    mp = out / "metrics" / "metrics_long.csv"
    metrics = pd.read_csv(mp) if mp.exists() else pd.DataFrame()
    meta = load_json(out / "metadata" / "run_metadata.json") if (out / "metadata" / "run_metadata.json").exists() else {}
    L = [f"# {pipe.cfg['project']['title']}", "",
         f"*Auto-generated results report — {_dt.datetime.now():%Y-%m-%d %H:%M}* · config hash "
         f"`{meta.get('config_hash', '?')}` · seeds {pipe.seeds} · k = {pipe.k}", ""]
    # ---------------------------------------------------------------- data
    L += ["## 1. Data", ""]
    for key in datasets:
        p = out / "metadata" / f"dataset_{key}.json"
        if not p.exists():
            continue
        m = load_json(p)
        if m["kind"] == "3d":
            L.append(f"- **{m['label']}** — {m.get('format', '')}; ROI inline {m['il_range'][0]}–{m['il_range'][1]}, "
                     f"crossline {m['xl_range'][0]}–{m['xl_range'][1]}, TWT {m['analysis_t_s'][0]:.2f}–"
                     f"{m['analysis_t_s'][1]:.2f} s, dt = {m['dt_ms']:.0f} ms; reference: {m['reference_type']}.")
        elif m.get("volve_mode") == "synthetic":
            L.append(f"- **{m['label']}** — mode `{m.get('volve_mode')}`: zero-offset synthetic seismic from "
                     f"{len(m['wells'])} wells ({', '.join(w['name'] for w in m['wells'])}); Ricker "
                     f"{m.get('wavelet_hz')} Hz, SNR {m.get('snr_db')} dB; pseudo-sonic R² = "
                     f"{m.get('pseudo_sonic', {}).get('r2', float('nan')):.2f} for wells without DT.")
    if "volve" in datasets:
        L += ["", _volve_data_note(out, pipe.cfg)]
    # ---------------------------------------------------------------- results
    L += ["", "## 2. Key results (mean ± s.d. over seeds)", ""]
    if not metrics.empty:
        def line(key, col, lab, higher=True):
            b = _best(metrics, key, col, higher)
            if b is None:
                return
            fm = _family_median(metrics, key, col)
            L.append(f"- **{ {'f3': 'F3', 'penobscot': 'Penobscot', 'volve': 'Volve'}.get(key, key) }** — best {lab}: **{METHOD_LABELS[b[0]]}** ({b[1]:.3f} ± {0 if np.isnan(b[2]) else b[2]:.3f}); "
                     f"family medians: conventional {fm.get('conventional', np.nan):.3f}, "
                     f"autoencoder {fm.get('autoencoder', np.nan):.3f}.")
        line("f3", "f1", "bright-spot map F1 (label-free DHI rule)")
        line("f3", "oracle_f1", "oracle F1 (best cluster)")
        line("volve", "ari", "ARI vs petrophysical classes")
        line("volve", "oracle_f1", "oracle HC F1")
        vm = out / "metadata" / "dataset_volve.json"
        cnt = load_json(vm).get("reference_class_counts") if vm.exists() else None
        if cnt and sum(cnt.values()):
            prev = cnt.get("HC-bearing reservoir", 0) / sum(cnt.values())
            L.append(f"  - Volve prevalence baseline: {prev:.0%} of the well-path voxels are HC-bearing, so labelling "
                     f"every voxel HC gives F1 = {2 * prev / (1 + prev):.3f}; oracle F1 values near this level do not "
                     "indicate class separation.")
        line("volve", "f1", "HC F1 (DHI rule)")
        line("penobscot", "well_contrast", "HC fraction contrast L-30 − B-41")
        for key in datasets:
            dg = degenerate_methods(metrics, key)
            if dg:
                nm = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}.get(key, key)
                L.append(f"  - {nm}: {', '.join(METHOD_LABELS.get(m, m) for m in dg)} excluded from 'best' — its HC-candidate "
                         f"cluster covers ≥ {DEGENERATE_FRAC:.0%} of the voxels (degenerate partition), so its reference "
                         "scores reflect the class prevalence rather than detection (e.g. HC F1 ≈ all-HC baseline).")
        for key in datasets:
            line(key, "silhouette", "silhouette (attribute space)")
            line(key, "stability_ari_mean", "stability (ARI across seeds)")
    L += _clusters_note(out, pipe, metrics, datasets)
    L += _noise_note(out, pipe)
    st = out / "tables" / "Table7a_statistical_tests.csv"
    if st.exists():
        L += ["", "### Statistical tests", "", pd.read_csv(st).to_markdown(index=False)]
    L += _ablation_note(out)
    L += _convergence_note(out, pipe)
    for fn in (lambda: _baselines_cross_k_note(out, pipe, metrics), lambda: _robustness_note(out, pipe)):
        try:
            L += fn()
        except Exception as e:  # optional results; never block the report
            pipe.log.warning(f"report: optional section skipped ({e})")
    # ---------------------------------------------------------------- tables & figures
    L += ["", "## 3. Tables", ""]
    for f in sorted(glob.glob(str(out / "tables" / "Table*.md"))):
        with open(f, encoding="utf-8") as fh:
            L += [fh.read(), ""]
    L += ["## 4. Figures", ""]
    cap = out / "figures" / "figure_captions.md"
    caps = {}
    if cap.exists():
        for line_ in open(cap, encoding="utf-8"):
            if line_.startswith("**"):
                name = line_.split("**")[1]
                caps[name] = line_.split("—", 1)[-1].strip()
    for f in sorted(glob.glob(str(out / "figures" / "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        L += [f"### {name}", "", f"![{name}](figures/{name}.png)", "", caps.get(name, ""), ""]
    # ---------------------------------------------------------------- provenance
    env = meta.get("environment", {})
    L += ["## 5. Reproducibility", "",
          "```bash", "pip install -r requirements.txt",
          f"python -m hcclust run --config {pipe.cfg['project'].get('config_path', 'configs/default.yaml')}", "```", "",
          "- Resolved configuration: `metadata/config_resolved.yaml`; run metadata: `metadata/run_metadata.json`.",
          "- Per-run predictions: `predictions/<dataset>/<method>/seed<k>.npz`; trained models: `models/`.",
          "- All metrics in long format: `metrics/metrics_long.csv` (one row per dataset × method × seed).",
          f"- Environment: Python {env.get('python')}, numpy {env.get('numpy')}, scikit-learn {env.get('sklearn')}, "
          f"PyTorch {env.get('torch')}, {env.get('platform')}.", "",
          "## 6. Limitations", "",
          "- References are partial: the F3 bright-spot outline is an interpretation, Penobscot has only two wells, "
          + ("and Volve labels come from petrophysical cut-offs (Archie with assumed Rw) applied to synthetic data."
             if pipe.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else
             "and the Volve labels are sparse (voxels along the well paths only); " +
             ("the wells are positioned with the definitive directional surveys (Well_technical_data) and converted "
              "to TWT with each well's picks as a time-depth relation, so the remaining uncertainty is the "
              "time-depth tie (checked by the mis-tie sensitivity, Table 21)." + _checkshot_note(out)
              if pipe.cfg["datasets"].get("volve", {}).get("wells", {}).get("trajectory", "picks") == "surveys" else
              "the wells are positioned by interpolating the official picks in MD (no deviation surveys) with TWT "
              "taken from the picks, so a mis-tie of one or two samples (4–8 ms) is possible.")),
          "- The HC-candidate rule (highest mean envelope + sweetness) encodes the bright-spot DHI; reservoirs without "
          "a bright-amplitude response are not expected to be found by it — the oracle F1 reports how separable the HC "
          "class is irrespective of the rule." + _volve_dhi_note(out),
          "- Attributes are trace-wise (no lateral coherence attributes); the main comparison uses post-stack inputs "
          "only." + _avo_note(out),
          "- k is fixed for all methods in the main comparison (every method at k = 3–10: Table17)." +
          (" DBSCAN has no k: its eps (and min_samples) is tuned so that at least k clusters exist and the k largest "
           "are kept, with noise points assigned to the nearest kept core point." if "dbscan" in pipe.enabled_methods()
           else ""),
          "- The ablation clusters the representations of the trained main-comparison models without retuning them "
          f"per algorithm; with {len(pipe.seeds)} seeds a paired test of a single cell has a smallest attainable "
          f"two-sided Wilcoxon p of {2.0 ** (1 - len(pipe.seeds)):.4g}, so per-cell advantages are reported as "
          "consistency across seeds."]
    if "penobscot" in pipe.cfg.get("reporting", {}).get("appendix_datasets", []):
        L.append("- Penobscot is reported in the appendix (tables TableA*, figures FigA*): the data release holds only an "
                 "AGC-processed 3-D stack (plus a steering cube and 2-D gathers), and two wells give a qualitative check "
                 "only; it does not separate the methods.")
    L.append("")
    with open(out / "REPORT.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    pipe.log.info(f"report written to {out / 'REPORT.md'}")
