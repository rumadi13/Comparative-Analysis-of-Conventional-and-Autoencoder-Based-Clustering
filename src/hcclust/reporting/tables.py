"""Publication tables: CSV (machine-readable), LaTeX (booktabs), Markdown and one XLSX workbook."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..attributes import ATTRIBUTE_INFO
from ..evaluation.stats import family_wilcoxon, friedman_nemenyi
from ..models import METHOD_LABELS
from ..utils import ensure_dir, load_json

_TEX_ESC = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "±": r"$\pm$", "≥": r"$\geq$",
            "−": "--", "χ²": r"$\chi^2$", "φ": r"$\phi$", "⊛": r"$\ast$", "√": r"$\sqrt{}$",
            "∫": r"$\int$", "‖": r"$\|$", "–": "--", "×": r"$\times$", "²": r"$^2$", "π": r"$\pi$",
            "θ": r"$\theta$", "Δ": r"$\Delta$", "→": r"$\rightarrow$", "·": r"$\cdot$", "°": r"$^\circ$",
            "⁵": r"$^5$", "α": r"$\alpha$", "≤": r"$\leq$", "≈": r"$\approx$"}


DS_NAME = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}


def _ds(key) -> str:
    return DS_NAME.get(key, str(key))


def _tex(s) -> str:
    s = str(s)
    for a, b in _TEX_ESC.items():
        s = s.replace(a, b)
    return s


def _ms(mean, std, d=3):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "–"
    if std is None or np.isnan(std):
        return f"{mean:.{d}f}"
    return f"{mean:.{d}f} ± {std:.{d}f}"


class TableWriter:
    def __init__(self, out_dir: Path):
        self.out = ensure_dir(out_dir)
        self.sheets: dict = {}
        self.index: list = []

    def write(self, name, display: pd.DataFrame, caption: str, raw: pd.DataFrame | None = None,
              bold: dict | None = None, notes: str = ""):
        """``display`` holds formatted strings; ``bold`` maps column -> bool mask of cells to embolden."""
        raw = display if raw is None else raw
        raw.to_csv(self.out / f"{name}.csv", index=False)
        self.sheets[name[:31]] = raw
        # markdown
        md = display.copy()
        if bold:
            for c, mask in bold.items():
                md.loc[mask, c] = "**" + md.loc[mask, c].astype(str) + "**"
        with open(self.out / f"{name}.md", "w", encoding="utf-8") as fh:
            fh.write(f"**{name}.** {caption}\n\n")
            fh.write(md.to_markdown(index=False))
            if notes:
                fh.write(f"\n\n*{notes}*\n")
        # latex
        cols = list(display.columns)
        align = "l" * min(2, len(cols)) + "c" * max(0, len(cols) - 2)
        lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{_tex(caption)}}}",
                 rf"\label{{tab:{name}}}", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
                 " & ".join(rf"\textbf{{{_tex(c)}}}" for c in cols) + r" \\", r"\midrule"]
        prev_group = None
        for i, row in display.reset_index(drop=True).iterrows():
            g = row.iloc[0]
            if prev_group is not None and g != prev_group and cols[0] in ("Dataset", "Family"):
                lines.append(r"\midrule")
            prev_group = g
            cells = []
            for c in cols:
                v = _tex(row[c])
                if bold and c in bold and bool(np.asarray(bold[c])[i]):
                    v = rf"\textbf{{{v}}}"
                cells.append(v)
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        if notes:
            lines.append(rf"\par\smallskip\footnotesize{{{_tex(notes)}}}")
        lines.append(r"\end{table}")
        with open(self.out / f"{name}.tex", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        self.index.append((name, caption))

    def finalize(self):
        """Write the workbook and the index. Returns the tables on disk that this run could not rebuild (inputs
        missing, e.g. trained models that are not distributed); their files are kept."""
        written = {n for n, _ in self.index}
        kept = sorted({f.stem for f in self.out.glob("Table*.csv")} - written)
        try:
            with pd.ExcelWriter(self.out / "all_tables.xlsx") as xw:
                for sh, df in self.sheets.items():
                    df.to_excel(xw, sheet_name=sh, index=False)
        except Exception:  # pragma: no cover
            pass
        with open(self.out / "table_index.md", "w", encoding="utf-8") as fh:
            fh.write("# Tables\n\n")
            for n, c in self.index:
                fh.write(f"- **{n}** — {c} (`{n}.csv`, `{n}.tex`, `{n}.md`)\n")
        return kept


def _agg(df, by, cols):
    g = df.groupby(by)[cols]
    return g.mean(numeric_only=True), g.std(numeric_only=True)


def _best_mask(values: pd.Series, how="max", group: pd.Series | None = None):
    v = pd.to_numeric(values, errors="coerce")
    if group is None:
        group = pd.Series(0, index=v.index)
    out = pd.Series(False, index=v.index)
    for _, idx in v.groupby(group).groups.items():
        sub = v.loc[idx]
        if sub.notna().any():
            best = sub.max() if how == "max" else sub.min()
            out.loc[idx] = np.isclose(sub, best, equal_nan=False)
    return out.to_numpy()


def _appendix(pipe) -> set:
    """Datasets reported in the appendix (reporting.appendix_datasets): their own tables are named TableA*."""
    return set(pipe.cfg.get("reporting", {}).get("appendix_datasets", []))


def ranked_methods(pipe, methods) -> list:
    """Methods that enter rankings and statistical tests (evaluation.ranking_exclude are left out)."""
    excl = set(pipe.cfg.get("evaluation", {}).get("ranking_exclude", []))
    return [m for m in methods if m not in excl]


def _ordered_methods(pipe):
    ms = pipe.enabled_methods()
    fam = lambda m: pipe.cfg["methods"][m].get("family", "conventional")  # noqa: E731
    return [m for m in ms if fam(m) == "conventional"] + [m for m in ms if fam(m) != "conventional"]


# ----------------------------------------------------------------------------- tables
def table_datasets(tw, pipe, datasets):
    rows = []
    for key in datasets:
        p = pipe.out / "metadata" / f"dataset_{key}.json"
        if not p.exists():
            continue
        m = load_json(p)
        dcfg = pipe.cfg["datasets"][key]
        if m["kind"] == "3d":
            ni = m["il_range"][1] - m["il_range"][0] + 1
            nx = m["xl_range"][1] - m["xl_range"][0] + 1
            rt = m["reference_type"]
            if rt == "polygon_window":
                ref = f"Interpreted bright-spot outline ({m.get('reference_area_traces', '–')} traces)"
            elif rt == "wells":
                ref = "Wells: " + ", ".join(
                    f"{w['name']} ({'shows' if w['expected'] in ('hc', 'hc_shows') else w['expected']})"
                    for w in m.get("wells", []))
            elif rt == "well_logs":
                ref = (f"CPI petrophysical classes on {m.get('n_reference_voxels', 0):,} voxels along "
                       f"{len(m.get('wells', []))} well paths (" +
                       ", ".join(f"{n:,} {_lc(k.split(' ')[0])}"
                                 for k, n in m.get("reference_class_counts", {}).items()) + ")")
            else:
                ref = "–"
            rows.append({"Dataset": m["label"], "Data": m.get("format", ""),
                         "ROI inline": f"{m['il_range'][0]}–{m['il_range'][1]}",
                         "ROI crossline": f"{m['xl_range'][0]}–{m['xl_range'][1]}",
                         "TWT window (s)": f"{m['analysis_t_s'][0]:.2f}–{m['analysis_t_s'][1]:.2f}",
                         "dt (ms)": f"{m['dt_ms']:.0f}",
                         "Bin (m)": f"{round(m['bin_size_m'][0], 1):g} × {round(m['bin_size_m'][1], 1):g}",
                         "Traces": f"{ni * nx:,}", "Train / eval voxels": f"{m['set_sizes']['train']:,} / {m['set_sizes']['eval']:,}",
                         "Reference": ref})
        else:
            s = dcfg["synthetic"]
            ps = m.get("pseudo_sonic", {})
            rows.append({"Dataset": m["label"],
                         "Data": f"{len(m['wells'])} wells (LAS) → 1-D synthetic, Ricker {s['wavelet']['f_peak']:.0f} Hz",
                         "ROI inline": f"{s['n_realizations']} noise realizations/well",
                         "ROI crossline": "–",
                         "TWT window (s)": f"{min(w['twt_range'][0] for w in m['wells']):.2f}–{max(w['twt_range'][1] for w in m['wells']):.2f}",
                         "dt (ms)": f"{m['dt_ms']:.0f}", "Bin (m)": "–",
                         "Traces": f"{m['shape'][0]}",
                         "Train / eval voxels": f"{m['set_sizes']['train']:,} / {m['set_sizes']['eval']:,}",
                         "Reference": f"Petrophysical classes (Archie Sw); pseudo-sonic R² = {ps.get('r2', np.nan):.2f}"})
    if rows:
        tw.write("Table1_datasets", pd.DataFrame(rows), "Datasets, regions of interest and reference information.",
                 notes="F3: CC BY-SA 3.0 (dGB Earth Sciences); Penobscot: Nova Scotia Department of Energy / "
                       "dGB (CC BY-SA 3.0); Volve: Equinor Open Data Licence.")


def table_attributes(tw, pipe):
    acfg = pipe.cfg["attributes"]
    ch = pipe.cfg["features"]["window"]["channels"]
    rows = [{"Attribute": ATTRIBUTE_INFO[a][0], "Definition": ATTRIBUTE_INFO[a][1],
             "Hydrocarbon relevance": ATTRIBUTE_INFO[a][2], "Reference": ATTRIBUTE_INFO[a][3],
             "Log-transformed": "yes" if a in acfg.get("log_transform", []) else "no",
             "Window channel": "yes" if a in ch else "no"} for a in acfg["list"]]
    tw.write("Table2_attributes", pd.DataFrame(rows), "Seismic attributes used as clustering features.")


def _hp_string(p: dict):
    skip = {"family", "input", "enabled", "val_frac", "weight_decay", "patience"}
    return ", ".join(f"{k}={v}" for k, v in p.items() if k not in skip)


KNN_EXTENDED = {"agglomerative", "dbscan"}  # fitted on a subsample, extended to all voxels by a k-NN vote


def table_methods(tw, pipe, metrics):
    rows = []
    n_attr = len(pipe.cfg["attributes"]["list"])
    for m in _ordered_methods(pipe):
        p = pipe.cfg["methods"][m]
        npar = metrics[metrics.method == m]["n_params"].median() if not metrics.empty else np.nan
        learned, stored = (f"{npar:,.0f}" if np.isfinite(npar) else "–"), "–"
        if m in KNN_EXTENDED and np.isfinite(npar):  # n_params counts the stored subsample, not learned weights
            learned = "– (partition of the subsample)"
            stored = f"{npar / n_attr:,.0f} × {n_attr} = {npar:,.0f}"
        rows.append({"Family": "Conventional" if p.get("family") == "conventional" else "Autoencoder",
                     "Method": METHOD_LABELS[m], "Input": "attribute vector" if p.get("input") == "point" else "waveform window",
                     "Hyper-parameters": _hp_string(p), "Learned parameters (median)": learned,
                     "Stored samples (k-NN extension)": stored})
    knn = [METHOD_LABELS[m] for m in _ordered_methods(pipe) if m in KNN_EXTENDED]
    knn_txt = " and ".join([", ".join(knn[:-1]), knn[-1]]) if len(knn) > 1 else "".join(knn)
    plural = len(knn) > 1
    tw.write("Table3_methods", pd.DataFrame(rows),
             f"Clustering methods and hyper-parameters (k = {pipe.k} for all methods; seeds = {pipe.seeds}).",
             notes="Learned parameters: weights, centroids, covariances or prototypes of the fitted model. " +
                   (f"{knn_txt} {'cluster' if plural else 'clusters'} a subsample and "
                    f"{'label' if plural else 'labels'} the other voxels by a k-NN vote over it; the stored "
                    "subsample (voxels × attributes) is listed separately because it is data kept for prediction, "
                    "not learned parameters. " if knn else "") +
                   "IDEC = DEC clustering loss plus reconstruction loss (Guo et al., 2017); its convolutional form "
                   "is the DCEC used for seismic facies by Duan et al. (2019).")


def table_internal(tw, pipe, metrics, datasets):
    cols = [("silhouette", "Silhouette (attr.)", "max"), ("own_silhouette", "Silhouette (own)", "max"),
            ("calinski_harabasz", "Calinski–Harabasz", "max"), ("davies_bouldin", "Davies–Bouldin", "min"),
            ("size_entropy", "Size entropy", "max")]
    rows, raw = [], []
    for key in datasets:
        d = metrics[metrics.dataset == key]
        if d.empty:
            continue
        mu, sd = _agg(d, "method", [c for c, _, _ in cols])
        for m in _ordered_methods(pipe):
            if m not in mu.index:
                continue
            r = {"Dataset": _ds(key), "Method": METHOD_LABELS[m]}
            rr = dict(r)
            for c, lab, _ in cols:
                r[lab] = _ms(mu.loc[m, c], sd.loc[m, c], 1 if c == "calinski_harabasz" else 3)
                rr[f"{c}_mean"], rr[f"{c}_std"] = mu.loc[m, c], sd.loc[m, c]
            rows.append(r)
            raw.append(rr)
    if not rows:
        return
    disp, rawdf = pd.DataFrame(rows), pd.DataFrame(raw)
    bold = {lab: _best_mask(rawdf[f"{c}_mean"], how, rawdf["Dataset"]) for c, lab, how in cols}
    tw.write("Table4_internal_validity", disp, "Internal cluster validity (mean ± s.d. over seeds). "
             "'attr.' = common standardized attribute space; 'own' = each method's clustered representation.",
             raw=rawdf, bold=bold, notes="Best value per dataset in bold.")


def _ref_table(tw, pipe, metrics, key, cols, name, caption, notes=""):
    d = metrics[metrics.dataset == key]
    if d.empty:
        return
    from .report import DEGENERATE_FRAC, degenerate_methods
    dg = degenerate_methods(metrics, key)
    if dg:
        notes = (notes + " " if notes else "") + (
            f"{', '.join(METHOD_LABELS.get(m, m) for m in dg)}: degenerate partition (HC-candidate cluster ≥ "
            f"{DEGENERATE_FRAC:.0%} of the voxels); its scores reflect class prevalence, not detection, and it is "
            "not marked as best.")
    cols = [c for c in cols if c[0] in d]
    mu, sd = _agg(d, "method", [c for c, _, _ in cols])
    rows, raw = [], []
    for m in _ordered_methods(pipe):
        if m not in mu.index:
            continue
        r = {"Family": "Conventional" if pipe.cfg["methods"][m]["family"] == "conventional" else "Autoencoder",
             "Method": METHOD_LABELS[m]}
        rr = dict(r)
        for c, lab, _ in cols:
            r[lab] = _ms(mu.loc[m, c], sd.loc[m, c])
            rr[f"{c}_mean"], rr[f"{c}_std"] = mu.loc[m, c], sd.loc[m, c]
        rows.append(r)
        raw.append(rr)
    disp, rawdf = pd.DataFrame(rows), pd.DataFrame(raw)
    ok = ~rawdf["Method"].isin([METHOD_LABELS.get(m, m) for m in dg])
    bold = {lab: _best_mask(rawdf[f"{c}_mean"].where(ok), how) for c, lab, how in cols if how}
    tw.write(name, disp, caption, raw=rawdf, bold=bold, notes=notes)


def _lc(s: str) -> str:
    """Lower-case a class name except the 'HC' acronym."""
    return s if s.startswith("HC") else s[:1].lower() + s[1:]


def _volve_synthetic(pipe):
    return pipe.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic"


def _volve_ref_caption(pipe):
    if _volve_synthetic(pipe):
        return ("Volve synthetic: agreement with petrophysical classes and HC-bearing reservoir labels on held-out "
                "noise realizations (mean ± s.d. over seeds).",
                "Classes: non-reservoir, water-bearing reservoir, HC-bearing reservoir (Archie Sw < cut-off).")
    p = pipe.out / "metadata" / "dataset_volve.json"
    m = load_json(p) if p.exists() else {}
    cut = m.get("cpi_cutoffs") or pipe.cfg["datasets"]["volve"]["wells"].get("cutoffs", {})
    cnt = m.get("reference_class_counts", {})
    return (f"Volve 3D: agreement with the CPI petrophysical classes of {m.get('n_reference_voxels', 0):,} voxels "
            f"along {len(m.get('wells', []))} well paths (mean ± s.d. over seeds).",
            "Classes from the operator's CPI: non-reservoir if VSH > {vsh} or PHIF < {phi}; otherwise HC-bearing if "
            "SW < {sw}, else water-bearing ({counts}). Oracle HC F1 = best single cluster or pair chosen with the "
            "labels (upper bound, not label-free). Prevalence baseline (every voxel labelled HC): F1 = {base:.3f}.".format(
                vsh=cut.get("vsh_cut"), phi=cut.get("phi_cut"), sw=cut.get("sw_cut"),
                counts=", ".join(f"{_lc(k)}: {n}" for k, n in cnt.items()),
                base=_f1_baseline(cnt)))


def _f1_baseline(cnt: dict) -> float:
    n = sum(cnt.values())
    prev = cnt.get("HC-bearing reservoir", 0) / n if n else np.nan
    return 2 * prev / (1 + prev) if n else np.nan


def table_reference(tw, pipe, metrics, datasets):
    if "f3" in datasets:
        _ref_table(tw, pipe, metrics, "f3",
                   [("precision", "Precision", "max"), ("recall", "Recall", "max"), ("f1", "F1", "max"),
                    ("iou", "IoU", "max"), ("mcc", "MCC", "max"), ("oracle_f1", "Oracle F1", "max"),
                    ("hc_volume_frac", "HC volume frac.", None)],
                   "Table5a_F3_bright_spot", "F3: map-level detection of the interpreted shallow-gas bright spot "
                   "by the HC-candidate cluster (mean ± s.d. over seeds).",
                   notes="Oracle F1 = best single cluster chosen with the reference (upper bound, not label-free).")
    if "volve" in datasets:
        _ref_table(tw, pipe, metrics, "volve",
                   [("ari", "ARI", "max"), ("nmi", "NMI", "max"), ("v_measure", "V-measure", "max"),
                    ("f1", "HC F1 (DHI rule)", "max"), ("mcc", "MCC", "max"), ("oracle_f1", "Oracle HC F1", "max")],
                   "Table5b_Volve_petrophysical", *_volve_ref_caption(pipe))
    if "penobscot" in datasets:
        wells = [c for c in metrics.columns if c.startswith("hc_frac_")]
        _ref_table(tw, pipe, metrics, "penobscot",
                   [(c, f"HC frac. {c.replace('hc_frac_', '')}", None) for c in wells] +
                   [("well_contrast", "Contrast (shows − dry)", "max"), ("hc_volume_frac", "HC volume frac.", None)],
                   "TableA1_Penobscot_wells" if "penobscot" in _appendix(pipe) else "Table5c_Penobscot_wells",
                   "Penobscot: fraction of HC-candidate voxels in a 3 × 3-trace column "
                   "at L-30 (oil and gas shows) and B-41 (dry hole) over the analysis window.",
                   notes="Weak, qualitative validation: two wells only.")


def table_stability_runtime(tw, pipe, metrics, datasets):
    rows, raw = [], []
    for key in datasets:
        d = metrics[metrics.dataset == key]
        if d.empty:
            continue
        mu, sd = _agg(d, "method", ["stability_ari_mean", "fit_time_s", "predict_time_per_1e5_s"])
        st = d.groupby("method")["stability_ari_std"].mean()
        for m in _ordered_methods(pipe):
            if m not in mu.index:
                continue
            rows.append({"Dataset": _ds(key), "Method": METHOD_LABELS[m],
                         "Stability ARI": _ms(mu.loc[m, "stability_ari_mean"], st.loc[m]),
                         "Fit time (s)": _ms(mu.loc[m, "fit_time_s"], sd.loc[m, "fit_time_s"], 1),
                         "Predict (s / 10⁵ voxels)": _ms(mu.loc[m, "predict_time_per_1e5_s"],
                                                         sd.loc[m, "predict_time_per_1e5_s"], 2)})
            raw.append({"Dataset": _ds(key), "Method": METHOD_LABELS[m], "stability_ari": mu.loc[m, "stability_ari_mean"],
                        "stability_ari_std": st.loc[m], "fit_time_s": mu.loc[m, "fit_time_s"],
                        "predict_time_per_1e5_s": mu.loc[m, "predict_time_per_1e5_s"]})
    if rows:
        rawdf = pd.DataFrame(raw)
        tw.write("Table6_stability_runtime", pd.DataFrame(rows),
                 "Run-to-run stability (pairwise ARI between seeds on identical evaluation voxels) and CPU run time.",
                 raw=rawdf, bold={"Stability ARI": _best_mask(rawdf.stability_ari, "max", rawdf.Dataset)})


def table_statistics(tw, pipe, metrics, datasets):
    metrics = metrics[metrics.method.isin(ranked_methods(pipe, list(metrics.method.unique())))]
    tests = [("silhouette", metrics, "Silhouette (attribute space)")]
    det = []
    if "f3" in datasets and "f1" in metrics:
        det.append(metrics[metrics.dataset == "f3"].assign(score=lambda x: x["f1"]))
    if "volve" in datasets and "oracle_f1" in metrics:
        det.append(metrics[metrics.dataset == "volve"].assign(score=lambda x: x["oracle_f1"]))
    if det:
        tests.append(("score", pd.concat(det), "HC detection (F3 F1, Volve oracle F1)"))
    if "own_silhouette" in metrics:
        tests.append(("own_silhouette", metrics, "Silhouette (own representation)"))
    rows, summ = [], []
    for col, d, lab in tests:
        d = d.dropna(subset=[col])
        res = friedman_nemenyi(d, ["dataset", "seed"], "method", col, True)
        for m, r in sorted(res["avg_ranks"].items(), key=lambda kv: kv[1]):
            rows.append({"Test": lab, "Method": METHOD_LABELS[m], "Average rank": f"{r:.2f}"})
        fam = family_wilcoxon(d, ["dataset", "seed"], "family", col)
        summ.append({"Test": lab, "Blocks (dataset × seed)": res["n_blocks"], "Methods": res["k"],
                     "Friedman χ²": f"{res['statistic']:.2f}", "p-value": f"{res['p_value']:.3g}",
                     "Nemenyi CD (α=0.05)": f"{res['cd']:.2f}",
                     "Best-AE vs best-conventional (Wilcoxon p)": f"{fam.get('p_value', np.nan):.3g}",
                     "Median difference (AE − conv.)": f"{fam.get('median_diff', np.nan):.3f}"})
    excl = [METHOD_LABELS.get(m, m) for m in pipe.cfg.get("evaluation", {}).get("ranking_exclude", [])]
    if summ:
        tw.write("Table7a_statistical_tests", pd.DataFrame(summ),
                 "Pooled tests over datasets (supplementary): Friedman test with Nemenyi post-hoc, and paired "
                 "Wilcoxon test of best autoencoder vs best conventional method per block.",
                 notes="Blocks are dataset × seed; seeds of one survey are repeated runs, not independent surveys, and "
                       "the detection test pools two different metrics, so these p-values overstate the evidence. "
                       "The per-dataset analysis (Table 18) and the effect sizes (Table 19) are the primary results."
                       + (f" Left out of the rankings: {', '.join(excl)} (degenerate partitions)." if excl else ""))
        tw.write("Table7b_average_ranks", pd.DataFrame(rows), "Average Friedman ranks (1 = best).")


def noise_base(df: pd.DataFrame) -> pd.Series:
    """Base dataset of each noise-sweep row ('f3_snr10' -> 'f3')."""
    if "base_dataset" in df:
        return df["base_dataset"].fillna(df["dataset"].str.split("_snr").str[0])
    return df["dataset"].str.split("_snr").str[0]


NOISE_TABLES = [("f3", "f1", "map F1 of the label-free DHI rule against the interpreted bright spot"),
                ("f3", "oracle_f1", "oracle map F1 (best cluster)"),
                ("volve", "ari", "ARI against the CPI well-path classes"),
                ("volve", "oracle_f1", "oracle HC F1 against the CPI well-path labels")]


def table_noise(tw, pipe):
    p = pipe.out / "metrics" / "noise_sweep.csv"
    if not p.exists():
        return
    df_all = pd.read_csv(p)
    df_all["base"] = noise_base(df_all)
    letters = iter("abcdefgh")
    for base, col, lab in NOISE_TABLES:
        df = df_all[df_all.base == base]
        if df.empty or col not in df or df[col].isna().all():
            continue
        piv = df.groupby(["method", "snr_db"])[col].mean().unstack("snr_db")
        piv = piv[sorted(piv.columns, reverse=True)]
        disp = pd.DataFrame({"Method": [METHOD_LABELS[m] for m in piv.index]})
        raw = disp.copy()
        bold = {}
        for s in piv.columns:
            disp[f"{s:g} dB"] = [f"{v:.3f}" for v in piv[s]]
            raw[f"{s:g} dB"] = piv[s].to_numpy()
            bold[f"{s:g} dB"] = _best_mask(piv[s].reset_index(drop=True), "max")
        order = [METHOD_LABELS[m] for m in _ordered_methods(pipe)]
        idx = [disp.index[disp.Method == o][0] for o in order if o in set(disp.Method)]
        disp, raw = disp.loc[idx].reset_index(drop=True), raw.loc[idx].reset_index(drop=True)
        bold = {c: np.asarray(v)[idx] for c, v in bold.items()}
        if base == "volve" and _volve_synthetic(pipe):
            what = f"Volve synthetic: {lab} versus signal-to-noise ratio"
        else:
            what = f"{_ds(base)}: {lab} versus the SNR of added spectrally shaped random noise"
        tw.write(f"Table8{next(letters)}_noise_{_ds(base)}_{col}", disp,
                 what + " (mean over seeds; columns ordered from least to most noise).", raw=raw, bold=bold)


def table_k(tw, pipe, datasets):
    files = sorted(glob.glob(str(pipe.out / "metrics" / "k_analysis" / "*.csv")))
    if not files:
        return
    df = pd.concat([pd.read_csv(f) for f in files])
    for key, col, lab in [("f3", "f1", "F1"), ("volve", "oracle_f1", "oracle HC F1"),
                          ("penobscot", "silhouette", "silhouette")]:
        d = df[df.dataset == key]
        if d.empty or col not in d:
            continue
        piv = d.pivot_table(index="method", columns="k", values=col)
        disp = pd.DataFrame({"Method": [METHOD_LABELS[m] for m in piv.index]})
        for k in piv.columns:
            disp[f"k={k}"] = [f"{v:.3f}" for v in piv[k]]
        disp["Best k"] = [str(piv.columns[np.nanargmax(r)]) for r in piv.to_numpy()]
        name = f"TableA2_k_sensitivity_{key}" if key in _appendix(pipe) else f"Table9_k_sensitivity_{key}"
        tw.write(name, disp, f"{_ds(key)}: {lab} as a function of k (seed 0).")


def table_natural_k(tw, pipe, datasets):
    """Data-driven hints on the number of clusters versus the k used for the comparison."""
    files = sorted(glob.glob(str(pipe.out / "metrics" / "k_analysis" / "*.csv")))
    kdf = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame()
    mp = pipe.out / "metrics" / "metrics_long.csv"
    met = pd.read_csv(mp) if mp.exists() else pd.DataFrame()
    det_col = {"f3": ("f1", "map F1"), "volve": ("ari", "ARI"), "penobscot": (None, "")}
    rows = []
    for key in datasets:
        r = {"Dataset": _ds(key), "k used": pipe.k}
        d = kdf[kdf.dataset == key] if not kdf.empty else kdf
        if not d.empty:
            def best_k(col, how):
                g = d.dropna(subset=[col]).groupby("method")
                ks = [(gg.loc[gg[col].idxmax() if how == "max" else gg[col].idxmin(), "k"]) for _, gg in g]
                return f"{np.median(ks):g} ({min(ks)}–{max(ks)})" if ks else "–"
            r["Silhouette-optimal k"] = best_k("silhouette", "max")
            r["Davies–Bouldin-optimal k"] = best_k("davies_bouldin", "min")
            col, lab = det_col.get(key, (None, ""))
            r["Detection-optimal k"] = f"{best_k(col, 'max')} [{lab}]" if col and col in d else "–"
        nk = pipe.out / "metrics" / f"natural_k_{key}.json"
        if nk.exists():
            j = load_json(nk)
            for kk, v in j.items():
                if kk.startswith("hdbscan_mcs") and isinstance(v, dict):
                    r[f"HDBSCAN (min cluster {v['min_cluster_size']})"] = (
                        f"{v['n_clusters']} clusters, {v['noise_frac']:.0%} noise")
        dd = met[(met.dataset == key) & (met.method == "dbscan")] if not met.empty else met
        if not dd.empty and "largest_cluster_frac" in dd:
            r["DBSCAN at k used: largest cluster"] = f"{dd['largest_cluster_frac'].mean():.0%}"
        rows.append(r)
    if rows:
        tw.write("Table10_number_of_clusters", pd.DataFrame(rows).fillna("–"),
                 "Data-driven indications of the number of clusters compared with the k used for all methods.",
                 notes="Optimal k from the k-sensitivity analysis (seed 0): median (range) over methods. "
                       "HDBSCAN on 15 000 training voxels in the attribute space." +
                       (" DBSCAN largest cluster = share of evaluation voxels in its largest cluster at the k used."
                        if any("DBSCAN at k used: largest cluster" in r for r in rows) else ""))


# ----------------------------------------------------------------------------- ablation
ABL_ALGS = ["kmeans", "gmm", "fcm", "agglomerative", "som", "dbscan"]  # columns shown when present
ABL_SPECS = [("f3", "f1", "F3 map F1 (label-free DHI rule)", "F3_f1"),
             ("volve", "oracle_f1", "Volve oracle HC F1", "Volve_oracle_f1"),
             (None, "stability_ari_mean", "stability (ARI across seeds), mean over datasets", "stability"),
             (None, "silhouette", "silhouette in the common attribute space, mean over datasets", "silhouette")]


def ablation_matrix(df, key, col):
    """(mean, sd) DataFrames indexed by representation x algorithm."""
    from ..ablation import REP_LABELS
    d = df if key is None else df[df.dataset == key]
    if d.empty or col not in d or d[col].isna().all():
        return None, None
    if key is None:  # average the per-dataset means over datasets
        per = d.groupby(["dataset", "representation", "algorithm"])[col].mean().reset_index()
        g = per.groupby(["representation", "algorithm"])[col]
    else:
        g = d.groupby(["representation", "algorithm"])[col]
    mu, sd = g.mean().unstack("algorithm"), g.std().unstack("algorithm")
    reps = [r for r in REP_LABELS if r in mu.index]
    algs = [a for a in ABL_ALGS if a in mu.columns]
    return mu.loc[reps, algs], sd.loc[reps, algs]


def table_ablation(tw, pipe):
    p = pipe.out / "metrics" / "ablation_long.csv"
    if not p.exists():
        return
    from ..ablation import REP_LABELS, ablation_tests, existing_method, volve_baseline
    df = pd.read_csv(p)
    letters = iter("abcdefg")
    base = None if _volve_synthetic(pipe) else volve_baseline(pipe.out)
    for key, col, lab, short in ABL_SPECS:
        mu, sd = ablation_matrix(df, key, col)
        if mu is None:
            continue
        extra = ""
        if key == "volve" and col == "oracle_f1" and base is not None:
            n_above = int((mu.to_numpy() > base).sum())
            extra = (f" Prevalence baseline (every voxel labelled HC): F1 = {base:.3f}; {n_above} of {mu.size} cells "
                     f"exceed it (maximum {np.nanmax(mu.to_numpy()):.3f}), so differences between cells are differences "
                     "between near-baseline partitions, not detection.")
        disp = pd.DataFrame({"Representation": [REP_LABELS[r] for r in mu.index]})
        bold, raw = {}, []
        best = np.nanmax(mu.to_numpy())
        for a in mu.columns:
            cl = METHOD_LABELS.get(a, a)
            disp[cl] = [_ms(mu.loc[r, a], sd.loc[r, a]) + ("*" if existing_method(r, a) else "") for r in mu.index]
            bold[cl] = np.isclose(mu[a].to_numpy(), best)
            raw += [{"representation": r, "algorithm": a, "mean": mu.loc[r, a], "std": sd.loc[r, a],
                     "main_method": existing_method(r, a) or ""} for r in mu.index]
        tw.write(f"Table11{next(letters)}_ablation_{short}", disp,
                 f"Representation × clustering-algorithm ablation: {lab} (mean ± s.d.; "
                 + ("over seeds" if key else "s.d. over datasets") + ").",
                 raw=pd.DataFrame(raw), bold=bold,
                 notes="Cells marked * are identical to a method of the main comparison. Latent representations are those of the "
                       "trained PCA+K-Means, AE+K-Means, CAE+K-Means and VAE+GMM models of the same seed (no "
                       "retraining); only the clustering step changes. Best cell in bold." + extra)
    res = ablation_tests(df)
    rows = []
    for test, r in res.items():
        for factor in ("representation", "algorithm"):
            f = r[factor]
            if not f.get("avg_ranks"):
                continue
            names = REP_LABELS if factor == "representation" else METHOD_LABELS
            order = sorted(f["avg_ranks"].items(), key=lambda kv: kv[1])
            rows.append({"Test": test, "Factor": factor.capitalize(), "Blocks": f["n_blocks"], "Levels": f["k"],
                         "Friedman χ²": f"{f['statistic']:.2f}", "p-value": f"{f['p_value']:.3g}",
                         "Nemenyi CD": f"{f['cd']:.2f}",
                         "Average ranks (1 = best)": "; ".join(f"{names.get(m, m)} {v:.2f}" for m, v in order)})
        wil = r.get("latent_vs_attributes", {})
        if wil:
            rows.append({"Test": test, "Factor": "Latent − attributes (Wilcoxon)", "Blocks": max(v["n"] for v in wil.values()),
                         "Levels": len(wil) + 1, "Friedman χ²": "–", "p-value": "–", "Nemenyi CD": "–",
                         "Average ranks (1 = best)": "; ".join(
                             f"{REP_LABELS.get(k, k)}: Δ median {v['median_diff']:+.3f} (higher in "
                             f"{v.get('wins', 0)}/{v['n']}), p = {v['p_value']:.3g}" for k, v in wil.items())})
        bc = r.get("best_cell")
        if bc and bc["best"] != bc["best_main"]:
            rows.append({"Test": test, "Factor": "Best cell − best main-comparison cell (Wilcoxon over seeds)",
                         "Blocks": bc["n"], "Levels": 2, "Friedman χ²": "–", "p-value": f"{bc['p_value']:.3g}",
                         "Nemenyi CD": "–",
                         "Average ranks (1 = best)": f"{abl_cell_label(*bc['best'])} {bc['best_mean']:.3f} vs "
                                                     f"{abl_cell_label(*bc['best_main'])} {bc['best_main_mean']:.3f}: "
                                                     f"Δ mean {bc['mean_diff']:+.3f}, higher in {bc['wins']}/{bc['n']} seeds"})
    if rows:
        tw.write(f"Table11{next(letters)}_ablation_tests", pd.DataFrame(rows),
                 "Ablation statistics per detection dataset and pooled: Friedman tests of the representation effect "
                 "(blocks = dataset × seed × algorithm) and of the algorithm effect (blocks = dataset × seed × "
                 "representation), paired Wilcoxon tests of each learned representation against the attribute vector, "
                 "and the best cell against the best main-comparison cell.",
                 notes="Stability has one value per dataset and cell, so its blocks omit the seed. With 5 seeds the "
                       "smallest attainable two-sided Wilcoxon p-value is 0.0625. The pooled detection test mixes F3 "
                       "and Volve; read it together with the per-dataset rows.")


def abl_cell_label(rep, alg) -> str:
    from ..ablation import REP_LABELS
    return f"{REP_LABELS.get(rep, rep).split(' (')[0]} × {METHOD_LABELS.get(alg, alg)}"


# ----------------------------------------------------------------------------- convergence & latent size
AE_METHODS = ["ae_kmeans", "cae_kmeans", "vae_gmm", "dec"]
DSN_EN = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}


def _med_range(s) -> str:
    s = pd.Series(s).dropna()
    if s.empty:
        return "–"
    return f"{s.median():.0f} ({s.min():.0f}–{s.max():.0f})"


def table_convergence(tw, pipe):
    from ..latent import convergence_table
    t = convergence_table(pipe.out)
    if t.empty:
        return
    rows = []
    for key in [k for k in DSN_EN if k in set(t.dataset)]:
        for m in [m for m in AE_METHODS if m in set(t.method)]:
            d = t[(t.dataset == key) & (t.method == m)]
            if d.empty:
                continue
            conv = int((d.stop_reason.isin(["early_stop", "converged"])).sum())
            rows.append({"Dataset": DSN_EN[key], "Method": METHOD_LABELS.get(m, m), "Models": len(d),
                         "Epochs run, median (range)": _med_range(d.epochs_run),
                         "Best epoch, median (range)": _med_range(d.get("best_epoch", pd.Series(dtype=float))),
                         "Epoch cap": f"{d.max_epochs.max():.0f}" if d.max_epochs.notna().any() else "–",
                         "Converged before cap": f"{conv}/{len(d)}",
                         "Final label change (DEC)": (f"{100 * d.final_label_change.median():.2f}%"
                                                      if "final_label_change" in d and d.final_label_change.notna().any()
                                                      else "–")})
    mc = pipe.cfg["methods"]
    tw.write("Table12_training_convergence", pd.DataFrame(rows),
             "Training convergence of the autoencoder methods (main comparison, all seeds).",
             notes=f"AE/CAE/VAE stop when the validation loss improves by less than "
                   f"{100 * float(mc['ae_kmeans'].get('min_rel_delta', 0)):.1f}% (relative) for "
                   f"{mc['ae_kmeans'].get('patience')} epochs (cap {mc['ae_kmeans'].get('epochs')} epochs); the weights "
                   f"of the best validation epoch are restored. IDEC (DEC clustering loss plus reconstruction loss, refining the CAE) stops when fewer "
                   f"than {100 * float(mc['dec'].get('tol', 1e-3)):.1f}% of the labels change between epochs (cap "
                   f"{mc['dec'].get('max_epochs_dec')} epochs).")


def table_latent(tw, pipe):
    p = pipe.out / "metrics" / "latent_sensitivity.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    rows = []
    for m in [m for m in ("ae_kmeans", "cae_kmeans", "vae_gmm") if m in set(df.method)]:
        for a in sorted(df[df.method == m].algorithm.unique(), key=lambda x: x == "agglomerative"):
            for dim in sorted(df.latent_dim.unique()):
                d = df[(df.method == m) & (df.algorithm == a) & (df.latent_dim == dim)]
                if d.empty:
                    continue
                r = {"Method": METHOD_LABELS.get(m, m).split("+")[0], "Clustering": METHOD_LABELS.get(a, a),
                     "Latent dim": int(dim)}
                for key, col, lab in (("f3", "f1", "F3 map F1"), ("volve", "oracle_f1", "Volve oracle F1"),
                                      ("penobscot", "well_contrast", "Penobscot contrast")):
                    x = d[d.dataset == key][col] if col in d else pd.Series(dtype=float)
                    r[lab] = _ms(x.mean(), x.std()) if x.notna().any() else "–"
                st = d.groupby("dataset")["stability_ari_mean"].first() if "stability_ari_mean" in d else pd.Series()
                r["Stability (ARI)"] = f"{st.mean():.2f}" if len(st) else "–"
                fits = d.drop_duplicates(["dataset", "seed"])
                r["Epochs (median)"] = f"{fits.epochs_run.median():.0f}" if d.epochs_run.notna().any() else "–"
                if "stop_reason" in fits:
                    r["Stopped at cap"] = f"{int((fits.stop_reason == 'max_epochs').sum())}/{len(fits)}"
                rows.append(r)
    base = int(pipe.cfg["methods"]["ae_kmeans"].get("latent_dim", 8))
    main_cap = int(pipe.cfg["methods"]["ae_kmeans"].get("epochs", 300))
    lat_cap = int(pipe.cfg.get("latent_sensitivity", {}).get("max_epochs", 0) or 0)
    fits = df.drop_duplicates(["dataset", "method", "latent_dim", "seed"])
    capped = fits[fits.get("stop_reason", pd.Series(index=fits.index, dtype=str)) == "max_epochs"]
    cap_txt = ""
    if lat_cap > main_cap:
        cap_txt += (f" Epoch cap {main_cap} for the main models and {lat_cap} for the other latent sizes; training "
                    "has no learning-rate schedule, so the higher cap leaves runs that stopped earlier unchanged.")
    if len(capped):
        where = ", ".join(f"{_ds(k)} {METHOD_LABELS.get(m, m).split('+')[0]} {int(z)}-D: {len(g)}"
                          for (k, m, z), g in capped.groupby(["dataset", "method", "latent_dim"]))
        caps = sorted({int(c) for c in capped.get("max_epochs", pd.Series(dtype=float)).dropna()})
        cap_s = "/".join(map(str, caps)) if caps else str(main_cap)
        cap_txt += (f" {len(capped)} of {len(fits)} trainings reached the {cap_s}-epoch cap before the stopping "
                    f"rule fired ({where}); their validation loss was still falling, so these cells are not fully "
                    "converged.")
    elif len(fits) and "stop_reason" in fits:
        cap_txt += f" All {len(fits)} trainings ended by the early-stopping rule."
    tw.write("Table13_latent_sensitivity", pd.DataFrame(rows),
             "Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; training until the "
             "early-stopping rule or the epoch cap).",
             notes=f"Latent dimension {base} = the models of the main comparison. Clustering: the method's own head "
                   "(K-Means for AE/CAE, GMM for VAE) and Ward-HC on the same latent code. Stability = ARI across "
                   "seeds, mean over datasets. Stopped at cap = trainings (datasets × seeds) that ended at the "
                   f"epoch cap instead of the early-stopping rule (Table 12).{cap_txt}")


def _wellpath_reference(path) -> tuple:
    """(well-path voxel count, reference signature) of a stored Volve prediction; (-1, "") if unreadable."""
    try:
        with np.load(path, allow_pickle=False) as z:
            n = int(z["labels__wellpath"].shape[0]) if "labels__wellpath" in z.files else -1
            sig = str(z["wellpath_reference"]) if "wellpath_reference" in z.files else ""
        return n, sig
    except (OSError, KeyError, ValueError):
        return -1, ""


def _volve_same_reference(pipe, arch_root: Path, a: pd.DataFrame):
    """Volve columns of Table 14 when the 60-epoch archive was scored against an earlier well reference.

    The 60-epoch Volve models are not archived, so they cannot be rescored against the current well reference.
    A Table 14 frozen by a reference switch (``archive/volve_<trajectory>/tables_before_survey``) compares both
    model versions against the earlier reference; it is used when its 60-epoch side matches the archive.
    Returns (frozen table or None, archived voxel count, current voxel count, source folder name)."""
    seed = pipe.seeds[0] if pipe.seeds else 0
    a_ref = _wellpath_reference(arch_root / "predictions" / "volve" / "ae_kmeans" / f"seed{seed}.npz")
    c_ref = _wellpath_reference(pipe._pred_path("volve", "ae_kmeans", seed))
    if a_ref[0] < 0 or c_ref[0] < 0 or a_ref == c_ref:
        return None, a_ref[0], c_ref[0], ""
    for f in sorted(pipe.out.glob("archive/volve_*/tables_before_survey/Table14_convergence_effect.csv")):
        t = pd.read_csv(f)
        if not {"Method", "Volve oracle F1"} <= set(t.columns):
            continue
        ok = True
        for _, r in t.iterrows():
            m = next((k for k, v in METHOD_LABELS.items() if v == r["Method"]), None)
            sa = a[(a.method == m) & (a.dataset == "volve")]["oracle_f1"]
            if m is None or sa.empty or str(r["Volve oracle F1"]).split(" → ")[0] != f"{sa.mean():.3f}":
                ok = False
                break
        if ok:
            return t, a_ref[0], c_ref[0], f.parent.parent.name
    return pd.DataFrame(), a_ref[0], c_ref[0], ""


def table_convergence_effect(tw, pipe):
    arch_root = pipe.out / pipe.cfg.get("convergence", {}).get("archive", "archive/ae60")
    arch = arch_root / "metrics" / "metrics_long.csv"
    cur = pipe.out / "metrics" / "metrics_long.csv"
    if not (arch.exists() and cur.exists()):
        return
    a, c = pd.read_csv(arch), pd.read_csv(cur)
    frozen, n_arch, n_cur, src = _volve_same_reference(pipe, arch_root, a)
    rows = []
    specs = [("f3", "f1", "F3 map F1"), ("f3", "oracle_f1", "F3 oracle F1"), ("volve", "oracle_f1", "Volve oracle F1"),
             ("volve", "ari", "Volve ARI"), (None, "stability_ari_mean", "Stability (ARI)"),
             ("f3", "fit_time_s", "F3 fit time (s)")]
    vol_lab = {"Volve oracle F1": "Volve oracle F1", "Volve ARI": "Volve ARI"}
    note = ""
    if frozen is not None:
        specs = [s for s in specs if s[0] != "volve"]
        if not frozen.empty:
            traj = src.replace("volve_", "")
            vol_lab = {k: f"{k} (earlier well ref.)" for k in vol_lab}
            note = (f" Volve: the 60-epoch models were scored against an earlier well reference ({traj}-based well "
                    f"trajectories, {n_arch} voxels) and were not archived, so they cannot be rescored against the "
                    f"current reference ({n_cur} voxels); the Volve columns compare both model versions against that "
                    f"earlier reference (archived as {src}/tables_before_survey). Current-reference values: Table 5b "
                    "and Table 21.")
        else:
            note = (f" Volve is left out: the 60-epoch models were scored against an earlier well reference ({n_arch} "
                    f"voxels, current {n_cur}) and cannot be rescored.")
    for m in [m for m in AE_METHODS if m in set(c.method)]:
        r = {"Method": METHOD_LABELS.get(m, m)}
        for key, col, lab in specs:
            if col not in a or col not in c:
                continue
            sa = a[(a.method == m) & ((a.dataset == key) if key else a.dataset.isin(DSN_EN))][col]
            sc = c[(c.method == m) & ((c.dataset == key) if key else c.dataset.isin(DSN_EN))][col]
            if col == "stability_ari_mean":
                sa = a[a.method == m].groupby("dataset")[col].first()
                sc = c[c.method == m].groupby("dataset")[col].first()
            fmt = (lambda v: f"{v:.0f}") if col == "fit_time_s" else (lambda v: f"{v:.3f}")
            r[lab] = (f"{fmt(sa.mean())} → {fmt(sc.mean())}" if sa.notna().any() and sc.notna().any() else "–")
        if frozen is not None and not frozen.empty:
            fr = frozen[frozen.Method == r["Method"]]
            for k, lab in vol_lab.items():
                r[lab] = str(fr[k].iloc[0]) if len(fr) and k in fr else "–"
        rows.append(r)
    df = pd.DataFrame(rows)
    order = [c_ for c_ in ["Method", "F3 map F1", "F3 oracle F1", *vol_lab.values(), "Stability (ARI)",
                           "F3 fit time (s)"] if c_ in df]
    tw.write("Table14_convergence_effect", df[order],
             "Effect of training the autoencoders to convergence: mean over seeds with the previous 60-epoch models "
             "→ with the converged models (same voxels, seeds, k and evaluation).",
             notes="Previous results are kept in the archive folder named in the configuration "
                   f"(convergence.archive).{note}")


# ----------------------------------------------------------------------------- attribute autoencoder, DHI baseline, cross-k
def _diff_ci(r) -> str:
    if r is None or not np.isfinite(r.get("mean_diff", np.nan)):
        return "–"
    ci = (f" [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" if np.isfinite(r.get("ci_low", np.nan)) else "")
    return f"{r['mean_diff']:+.3f}{ci}, {r['wins']}/{r['n']}"


def table_attribute_ae(tw, pipe):
    p = pipe.out / "metrics" / "attribute_ae.csv"
    if not p.exists():
        return
    from ..attribute_ae import REP_LABELS as AREP, compare_to_attributes
    df = pd.read_csv(p)
    if df.empty:
        return
    ab_p = pipe.out / "metrics" / "ablation_long.csv"
    ab = pd.read_csv(ab_p) if ab_p.exists() else pd.DataFrame()
    specs = [(k, c, lab) for k, c, lab in (("f3", "f1", "F3 map F1"), ("volve", "oracle_f1", "Volve oracle F1"))
             if k in set(df.dataset) and c in df]
    cmp = {k: compare_to_attributes(df, k, c) for k, c, _ in specs}
    dims = sorted(int(d) for d in df[df.representation != "attributes"].latent_dim.unique())
    n_attr = int(df[df.representation == "attributes"].latent_dim.max()) if (df.representation == "attributes").any() \
        else 11
    algs = [a for a in ("kmeans", "gmm", "agglomerative", "fcm", "som") if a in set(df.algorithm)]
    rows = []
    for alg in algs:
        reps = [("attributes", n_attr)] + [(r, d) for r in ("pca_attr", "ae_attr") for d in dims]
        for rep, dim in reps:
            d = df[(df.representation == rep) & (df.latent_dim == dim) & (df.algorithm == alg)]
            if d.empty:
                continue
            r = {"Clustering": METHOD_LABELS.get(alg, alg), "Representation": f"{AREP[rep]} ({dim}-D)"}
            for key, col, lab in specs:
                x = d[d.dataset == key][col]
                r[lab] = _ms(x.mean(), x.std()) if x.notna().any() else "–"
                c = cmp[key]
                cc = c[(c.representation == rep) & (c.latent_dim == dim) & (c.algorithm == alg)] if len(c) else c
                r[f"Δ {lab.split()[0]} vs attributes"] = "–" if rep == "attributes" or cc.empty else \
                    _diff_ci(cc.iloc[0].to_dict())
            rm = d.drop_duplicates(["dataset", "seed"])["recon_mse_eval"] if "recon_mse_eval" in d else pd.Series()
            r["Recon. MSE"] = f"{rm.mean():.3f}" if rep != "attributes" and rm.notna().any() else "–"
            rows.append(r)
        if not ab.empty:  # the window autoencoder of the main comparison (ablation cell), for reference
            r = {"Clustering": METHOD_LABELS.get(alg, alg), "Representation": "AE on waveform windows (8-D)"}
            for key, col, lab in specs:
                x = ab[(ab.dataset == key) & (ab.representation == "ae") & (ab.algorithm == alg)][col] \
                    if col in ab else pd.Series(dtype=float)
                r[lab] = _ms(x.mean(), x.std()) if x.notna().any() else "–"
                r[f"Δ {lab.split()[0]} vs attributes"] = "–"
            r["Recon. MSE"] = "–"
            rows.append(r)
    acfg = pipe.cfg.get("attribute_ae", {})
    tw.write("Table15_attribute_autoencoder", pd.DataFrame(rows),
             "Autoencoder on the 11-D attribute vector (same input as the conventional methods): clustering the raw "
             "attributes, their PCA scores and the attribute-AE latent code with the same algorithms (mean ± s.d. "
             "over seeds).",
             notes=f"Attribute AE: fully connected {n_attr}-{'-'.join(str(h) for h in acfg.get('hidden', [64, 32]))}-"
                   f"d, trained to convergence with the criterion of the window autoencoders. Δ = mean paired "
                   f"difference to the raw attributes with the same algorithm [95 % t interval over seeds], wins / "
                   f"seeds. Recon. MSE = reconstruction error of the standardised attributes on the evaluation "
                   f"voxels. The last row of each block is the waveform-window AE of the main comparison.")


def table_dhi_baseline(tw, pipe):
    p = pipe.out / "metrics" / "dhi_baseline.csv"
    if not p.exists():
        return
    from ..dhi_baseline import RULE_LABELS, SCORE_LABELS
    df = pd.read_csv(p)
    if df.empty:
        return
    mp = pipe.out / "metrics" / "metrics_long.csv"
    met = pd.read_csv(mp) if mp.exists() else pd.DataFrame()
    rows = []
    cols = [("f3", "hc_volume_frac", "F3 flagged (%)"), ("f3", "f1", "F3 map F1"), ("f3", "precision", "F3 precision"),
            ("f3", "recall", "F3 recall"), ("volve", "f1", "Volve F1"), ("penobscot", "well_contrast",
                                                                       "Penobscot contrast")]
    rules = [r for r in RULE_LABELS if r in set(df.rule)]
    for sc in [s for s in SCORE_LABELS if s in set(df.score)]:
        for rule in rules:
            d = df[(df.score == sc) & (df.rule == rule)]
            if d.empty:
                continue
            r = {"Score": SCORE_LABELS[sc], "Rule": RULE_LABELS[rule]}
            for key, col, lab in cols:
                x = d[d.dataset == key][col] if col in d else pd.Series(dtype=float)
                if not x.notna().any():
                    r[lab] = "–"
                elif col == "hc_volume_frac":
                    r[lab] = f"{100 * x.mean():.1f}"
                else:
                    r[lab] = f"{x.mean():.3f}"
            rows.append(r)
    if not met.empty:  # clustering references (k = main k, mean over seeds)
        matched = pipe.cfg.get("dhi_baseline", {}).get("matched_method", "kmeans")
        f3 = met[met.dataset == "f3"].groupby("method")["f1"].mean() if "f1" in met else pd.Series(dtype=float)
        refs = [matched] + ([f3.idxmax()] if len(f3) and f3.idxmax() != matched else [])
        for m in refs:
            r = {"Score": "Clustering (main comparison)", "Rule": f"{METHOD_LABELS.get(m, m)}, HC cluster"}
            for key, col, lab in cols:
                x = met[(met.dataset == key) & (met.method == m)][col] if col in met else pd.Series(dtype=float)
                r[lab] = ("–" if not x.notna().any() else f"{100 * x.mean():.1f}" if col == "hc_volume_frac"
                          else f"{x.mean():.3f}")
            rows.append(r)
    tw.write("Table16_dhi_threshold_baseline", pd.DataFrame(rows),
             "Baseline without clustering: voxels flagged HC by thresholding the DHI score (or envelope / sweetness "
             "alone), scored like the HC-candidate clusters.",
             notes=f"Thresholds are set on the training voxels. Top 1/k: k = {pipe.k}. Same volume: the threshold "
                   "flags the same fraction of voxels as the HC cluster of "
                   f"{METHOD_LABELS.get(pipe.cfg.get('dhi_baseline', {}).get('matched_method', 'kmeans'))} "
                   "(per seed, mean shown). Best threshold: maximum over a quantile sweep, uses the reference labels "
                   "(upper bound). Volve F1 = rule-based F1 on the well-path voxels.")


def table_k_cross(tw, pipe):
    p = pipe.out / "metrics" / "k_cross.csv"
    if not p.exists():
        return
    from ..k_cross import DETECT, concordance, paired, summary
    df = pd.read_csv(p)
    if df.empty:
        return
    kc = pipe.cfg.get("k_cross", {})
    kr = tuple(int(k) for k in kc.get("summary_k", [4, 10]))
    rows, notes = [], []
    for key in [k for k in ("f3", "volve") if k in set(df.dataset)]:
        col, lab = DETECT[key]
        s = summary(df, key, col, kr, pipe.k)
        if s.empty:
            continue
        for cell, r in s.iterrows():
            rows.append({"Dataset": _ds(key), "Method / cell": r.label + (" (ablation)" if r.source == "ablation"
                                                                         else ""),
                         f"k = {pipe.k}": _ms(r.at_base_mean, r.at_base_std),
                         f"Mean k = {kr[0]}–{kr[1]}": _ms(r.range_mean, r.range_std),
                         "Min–max over k": f"{r.range_min:.3f}–{r.range_max:.3f}",
                         "Best k": f"{int(r.best_k)}" if np.isfinite(r.best_k) else "–",
                         "Mean rank": f"{r.mean_rank:.1f}"})
        w = concordance(df, key, col, kr)
        pr = paired(df, key, col, "ae__agglomerative", "kmeans", kr)
        txt = f"{_ds(key)} ({lab}): Kendall's W of the main-method ranking across k = {w:.2f}"
        if pr:
            txt += (f"; AE × Ward-HC − K-Means, mean over k = {kr[0]}–{kr[1]}: {pr['mean_diff']:+.3f} "
                    f"[{pr['ci_low']:+.3f}, {pr['ci_high']:+.3f}], {pr['wins']}/{pr['n']} seeds, higher at "
                    f"{pr['k_above']}/{pr['n_k']} k values")
        notes.append(txt)
    if not rows:
        return
    tw.write("Table17_cross_k", pd.DataFrame(rows),
             f"Results across the number of clusters: every method and selected ablation cells re-clustered at k = "
             f"{', '.join(str(k) for k in sorted(df.k.unique()))} for all seeds (trained representations reused).",
             notes=f"Mean k = {kr[0]}–{kr[1]}: each seed's score averaged over the k range, then mean ± s.d. over "
                   f"seeds. Min–max and best k refer to the seed-mean curve within the range; mean rank = rank among "
                   f"all rows of the dataset, averaged over the range. IDEC is not re-clustered (its refinement "
                   f"depends on k). " + ". ".join(notes) + ".")


# ----------------------------------------------------------------------------- statistics per dataset
def _comp_label(c: str) -> str:
    if c.startswith("family:") or c.startswith("best:"):
        kind, fam = c.split(":")
        return f"{'Median' if kind == 'family' else 'Best'} {'autoencoder' if fam == 'autoencoder' else 'conventional'}"
    return METHOD_LABELS.get(c, c)


def statistics_per_dataset(pipe, metrics):
    """(per-dataset Friedman results, effect-size table) under the configured settings; also saved as JSON."""
    from ..evaluation.effects import effect_sizes, per_dataset_tests
    scfg = pipe.cfg.get("statistics", {})
    excl = list(pipe.cfg.get("evaluation", {}).get("ranking_exclude", []))
    fams = {m: pipe.cfg["methods"][m].get("family", "conventional") for m in pipe.cfg["methods"]}
    tests = per_dataset_tests(metrics, excl)
    eff = effect_sizes(metrics, scfg.get("pairs", []), fams, float(scfg.get("equivalence_margin", 0.05)),
                       float(scfg.get("confidence", 0.95)), excl)
    with open(pipe.out / "metrics" / "statistics_per_dataset.json", "w", encoding="utf-8") as fh:
        json.dump({"tests": tests, "effects": eff.to_dict(orient="records"),
                   "ranking_exclude": excl, "settings": scfg}, fh, indent=2, default=float)
    return tests, eff


def table_statistics_per_dataset(tw, pipe, metrics):
    if metrics.empty:
        return
    tests, eff = statistics_per_dataset(pipe, metrics)
    app = _appendix(pipe)
    rows = []
    for key, r in tests.items():
        top = list(r["avg_ranks"].items())[:3]
        rows.append({"Dataset": _ds(key) + (" (appendix)" if key in app else ""), "Metric": r["label"],
                     "Blocks (seeds)": r["n_blocks"], "Methods": r["k"], "Friedman χ²": f"{r['statistic']:.2f}",
                     "p-value": f"{r['p_value']:.3g}", "Kendall's W": f"{r['kendall_w']:.2f}",
                     "Nemenyi CD": f"{r['cd']:.2f}",
                     "Best average ranks": "; ".join(f"{METHOD_LABELS.get(m, m)} {v:.1f}" for m, v in top)})
    excl = [METHOD_LABELS.get(m, m) for m in pipe.cfg.get("evaluation", {}).get("ranking_exclude", [])]
    if rows:
        tw.write("Table18_per_dataset_tests", pd.DataFrame(rows),
                 "Primary analysis per dataset: Friedman test of the detection score over the methods, with the seeds "
                 "as blocks.",
                 notes="Seeds of one survey are repeated runs, so the tests describe run-to-run variation on that "
                       "survey, not generalisation to other surveys. Kendall's W = χ² / (n (k − 1)) is the effect size "
                       "of the Friedman test." + (f" Left out: {', '.join(excl)} (degenerate partitions)." if excl
                                                  else ""))
    if eff.empty:
        return
    margin = float(pipe.cfg.get("statistics", {}).get("equivalence_margin", 0.05))
    conf = float(pipe.cfg.get("statistics", {}).get("confidence", 0.95))
    rows = []
    for _, r in eff.iterrows():
        rows.append({"Dataset": _ds(r.dataset) + (" (appendix)" if r.dataset in app else ""),
                     "Comparison (A vs B)": f"{_comp_label(r.a)} vs {_comp_label(r.b)}",
                     "A": f"{r.mean_a:.3f}", "B": f"{r.mean_b:.3f}",
                     f"Δ = A − B [{conf:.0%} CI]": (f"{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
                                                   if np.isfinite(r.ci_low) else f"{r.mean_diff:+.3f}"),
                     "Wins": f"{r.wins}/{r.n}", "Wilcoxon p": f"{r.p_wilcoxon:.3g}" if np.isfinite(r.p_wilcoxon)
                     else "–", f"TOST p (±{margin:g})": f"{r.p_tost:.3g}" if np.isfinite(r.p_tost) else "–",
                     "Verdict": r.verdict})
    n = int(eff.n.max()) if len(eff) else 0
    tw.write("Table19_effect_sizes", pd.DataFrame(rows),
             "Effect sizes of matched-pair comparisons per dataset (paired over seeds).",
             notes=f"Δ with a t interval over the seeds. Wilcoxon: exact two-sided test; with {n} seeds its smallest "
                   f"attainable p is {2.0 ** (1 - n):.4g}. TOST: two one-sided t tests against ±{margin:g}; "
                   "'equivalent' only when both reject (p < 0.05), 'inconclusive' when the difference is neither "
                   "significant nor shown to be within the margin. The 'best of family' row (best conventional vs best "
                   "autoencoder method) is biased towards the family with more, and more variable, methods.")


# ----------------------------------------------------------------------------- F3 scoring, Volve wells
def table_f3_reference(tw, pipe):
    p = pipe.out / "metrics" / "f3_reference.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    zp = pipe.out / "metrics" / "f3_reference_zone.json"
    zone = load_json(zp) if zp.exists() else {}
    cols = [("map_f1", "Map F1 (standard)"), ("map_f1_zone_unknown", "Map F1, zone unscored"),
            ("map_f1_zone_positive", "Map F1, zone = HC"), ("fp_in_zone_frac", "FP traces in zone (%)"),
            ("vox_f1", "Voxel F1 (3-D ROI)"), ("vox_precision", "Voxel precision"),
            ("fp_outside_band_frac", "FP voxels outside band (%)")]
    rows = []
    order = [m for m in _ordered_methods(pipe) if m in set(df.method)] + \
        [m for m in df.method.unique() if m not in pipe.cfg["methods"]]
    for m in order:
        d = df[df.method == m]
        r = {"Method": METHOD_LABELS.get(m, m.replace("dhi:", "DHI threshold, ").replace("_", " "))}
        for c, lab in cols:
            x = d[c] if c in d else pd.Series(dtype=float)
            r[lab] = ("–" if not x.notna().any() else f"{100 * x.mean():.1f}" if c.endswith("frac")
                      else _ms(x.mean(), x.std() if len(x) > 1 else np.nan))
        rows.append(r)
    zt = (f" Zone = traces outside the interpreted outline whose mean DHI score in the reference band is at least "
          f"the {100 * zone.get('quantile', 0.5):.0f}th percentile of the traces inside it "
          f"({zone.get('n_zone_traces', '?')} traces in {zone.get('n_components', '?')} patches of at least "
          f"{zone.get('min_traces', '?')} traces, versus {zone.get('n_ref_traces', '?')} reference traces)."
          if zone else "")
    tw.write("Table20_f3_scoring_variants", pd.DataFrame(rows),
             "F3: sensitivity of the score to the reference and to the ±band restriction (mean ± s.d. over seeds).",
             notes="Map F1 is computed inside the band around the interpreted bright-spot time. 'Zone unscored': "
                   "bright, uninterpreted anomalies outside the outline are left out of the scoring; 'zone = HC': they "
                   "count as reference HC (upper scenario). Voxel F1: every evaluation voxel of the 3-D ROI is scored "
                   "(reference = inside the outline and within the band), so false positives outside the band "
                   "count." + zt)


def table_volve_wells(tw, pipe):
    p = pipe.out / "metrics" / "volve_bootstrap.csv"
    q = pipe.out / "metrics" / "volve_wells.csv"
    if not p.exists():
        return
    bs = pd.read_csv(p)
    sh = pd.read_csv(q) if q.exists() else pd.DataFrame()
    if bs.empty:
        return
    rows = []
    base = bs[bs.method == "__baseline__"]
    order = [m for m in _ordered_methods(pipe) if m in set(bs.method)]
    for m in order:
        r = bs[bs.method == m].iloc[0]
        d = sh[(sh.method == m) & (sh.shift_label != "0")] if not sh.empty else pd.DataFrame()
        rng = (d.groupby("shift_label")["oracle_f1"].mean() if not d.empty else pd.Series(dtype=float))
        rows.append({"Method": METHOD_LABELS.get(m, m), "Oracle F1": f"{r.oracle_f1:.3f}",
                     "Mis-tie shifts (min–max)": f"{rng.min():.3f}–{rng.max():.3f}" if len(rng) else "–",
                     "Well bootstrap 95 % CI": f"[{r.ci_low:.3f}, {r.ci_high:.3f}]",
                     "Δ vs all-HC baseline [95 % CI]": f"{r['diff']:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}]",
                     "P(Δ > 0)": f"{r.p_above:.2f}",
                     "Leave-one-well-out": f"{r.lowo_min:.3f}–{r.lowo_max:.3f}"})
    if len(base):
        b = base.iloc[0]
        rows.append({"Method": "All-HC baseline", "Oracle F1": f"{b.oracle_f1:.3f}",
                     "Mis-tie shifts (min–max)": "–", "Well bootstrap 95 % CI": f"[{b.ci_low:.3f}, {b.ci_high:.3f}]",
                     "Δ vs all-HC baseline [95 % CI]": "–", "P(Δ > 0)": "–",
                     "Leave-one-well-out": f"{b.lowo_min:.3f}–{b.lowo_max:.3f}"})
    shifts = sorted(sh.shift_label.unique()) if not sh.empty else []
    tw.write("Table21_volve_well_robustness", pd.DataFrame(rows),
             "Volve: robustness of the oracle HC F1 to well-position errors and to the dependence between voxels of "
             "the same well (mean over seeds).",
             notes=f"Mis-tie: the well-path voxels are shifted ({', '.join(s for s in shifts if s != '0')}; t = "
                   "samples of 4 ms, il/xl = traces) and re-labelled by each method; the CPI class stays with the "
                   "original voxel. Well bootstrap: wells resampled with replacement (block bootstrap), oracle chosen "
                   "within each replicate. Leave-one-well-out: range over the wells left out.")


def table_volve_checkshots(tw, pipe):
    p = pipe.out / "metrics" / "volve_checkshots.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    df = df[~(df.duplicated("source", keep=False) & ~df.cpi_well.astype(bool))]  # 15_9-19 B&BT2 -> BT2 only
    df = df.sort_values(["cpi_well", "well"], ascending=[False, True])

    def f(r, c, fmt="{:.1f}"):
        v = r.get(c, np.nan)
        return fmt.format(v) if pd.notna(v) else "–"

    rows = []
    for _, r in df.iterrows():
        cpi = bool(r.get("cpi_well", False)) and pd.notna(r.get("cpi_n", np.nan))
        rows.append({"Wellbore": r.well + ("" if cpi else " (no CPI)"),
                     "Time-depth data": ("checkshot, " + str(r.curve).replace("TZV_TIME_CHECKSHOT_", "").replace(
                         "TZV_TIME_CHECKSHOT.ASC", "single").lower()) if r.kind == "checkshot" else "VSP listing",
                     "Levels": f"{int(r.n_levels)}",
                     "TVD vs survey, median / max (m)": (f"{f(r, 'tvd_vs_survey_median_m')} / "
                                                         f"{f(r, 'tvd_vs_survey_max_abs_m')}"
                                                         if pd.notna(r.get("tvd_vs_survey_median_m")) else "–"),
                     "Picks in window: n, |Δ| median / max (ms)": (
                         f"{int(r.picks_window_n)}, {f(r, 'picks_window_median_abs_ms')} / "
                         f"{f(r, 'picks_window_max_abs_ms')}" if pd.notna(r.get("picks_window_n")) and
                         r.get("picks_window_n", 0) > 0 else "–"),
                     "CPI samples": f"{int(r.cpi_n)}" if cpi else "–",
                     "|ΔTWT| median / max (ms)": (f"{f(r, 'cpi_median_abs_ms')} / {f(r, 'cpi_max_abs_ms')}"
                                                  if cpi else "–"),
                     "Same 4 ms sample": f(r, "cpi_same_time_sample_frac", "{:.2f}") if cpi else "–",
                     "Other wells' checkshots |Δ| (ms)": (f(r, "other_checkshots_median_abs_ms") if cpi else "–"),
                     "dTWT/dz (ms/m)": f(r, "gradient_ms_per_m", "{:.3f}")})
    grad = float(df.field_gradient_ms_per_m.iloc[0])
    lat = df.drop_duplicates("source").twt_at_lateral_tvd_ms.dropna()
    tw.write("Table22_volve_checkshots", pd.DataFrame(rows),
             "Volve: independent check of the time-depth conversion of the well-path reference with checkshot and "
             "VSP time-depth pairs (08.VSP_VELOCITY).",
             notes=f"ΔTWT = program TWT (well picks as time-depth relation in TVDSS, field gradient {grad:.3f} ms/m "
                   "beyond them) minus checkshot TWT at the same TVDSS, for the classified CPI samples in the analysis "
                   "window. 'Same 4 ms sample': share of samples that a checkshot-based conversion would put in the "
                   "same time sample. 'Other wells' checkshots': median |ΔTWT| if the checkshot of another wellbore "
                   "were used instead (lateral velocity variation). Picks in window: official picks inside the "
                   "analysis window vs the checkshot of their own wellbore. dTWT/dz: checkshot gradient 2400–3400 m "
                   "TVDSS" + (f"; TWT at 3000 m TVDSS differs by {lat.max() - lat.min():.0f} ms between the checkshot "
                              "wells" if len(lat) > 1 else "") + ". 15/9-F-15 A lists MD below MSL (converted with "
                   "its KB for the survey comparison). The 15_9-19 B&BT2 VSP is assigned to 15/9-19 BT2 (depths fit "
                   "its survey).")


def table_avo(tw, pipe):
    p = pipe.out / "metrics" / "avo.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty or "oracle_f1" not in df:
        return
    from ..avo import AVO_NAMES, REP_LABELS as AVO_LABELS
    ep = pipe.out / "metrics" / "avo_effects.csv"
    eff = pd.read_csv(ep) if ep.exists() else pd.DataFrame()
    sp = pipe.out / "metrics" / "avo_summary.json"
    summ = json.load(open(sp, encoding="utf-8")) if sp.exists() else {}
    bp = pipe.out / "metrics" / "avo_bootstrap.csv"
    boot = pd.read_csv(bp) if bp.exists() else pd.DataFrame()
    ref_of = {"post_avo": "post", "avo": "post", "ae_post_avo": "post", "angle_windows": "post_windows"}
    rows = []
    for rep in [r for r in ("post", "post_avo", "avo", "ae_post_avo", "post_windows", "angle_windows")
                if r in set(df.representation)]:
        for alg in [a for a in _ordered_methods(pipe) if a in set(df[df.representation == rep].algorithm)]:
            d = df[(df.representation == rep) & (df.algorithm == alg)]
            r = {"Input": AVO_LABELS.get(rep, rep), "Algorithm": METHOD_LABELS.get(alg, alg), "n": len(d),
                 "Oracle F1": f"{d.oracle_f1.mean():.3f} ± {d.oracle_f1.std():.3f}" if len(d) > 1
                 else f"{d.oracle_f1.mean():.3f}",
                 "Rule F1": f"{d.f1.mean():.3f}" if "f1" in d else "–",
                 "ARI (3 classes)": f"{d.ari.mean():.3f}" if "ari" in d else "–"}
            e = eff[(eff.comparison == f"{rep} - {ref_of.get(rep, '')}") & (eff.algorithm == alg)
                    & (eff.metric == "oracle_f1")] if not eff.empty else pd.DataFrame()
            if len(e):
                e = e.iloc[0]
                r["Δ oracle F1 vs reference input [95 % CI]"] = (f"{e.mean_diff:+.3f} [{e.ci_low:+.3f}, "
                                                                f"{e.ci_high:+.3f}]")
                r["Verdict"] = e.verdict
            else:
                r["Δ oracle F1 vs reference input [95 % CI]"] = "(reference)" if rep in ("post", "post_windows") else "–"
                r["Verdict"] = ""
            if not boot.empty:
                b = boot[(boot.representation == rep) & (boot.algorithm == alg)]
                r["Δ vs all-HC, well bootstrap [95 % CI]"] = (
                    f"{b.iloc[0]['diff']:+.3f} [{b.iloc[0].diff_ci_low:+.3f}, {b.iloc[0].diff_ci_high:+.3f}]"
                    if len(b) else "–")
                r["P(Δ > 0)"] = f"{b.iloc[0].p_above:.2f}" if len(b) else "–"
            rows.append(r)
    base = summ.get("all_hc_baseline_f1")
    rng = summ.get("avo", {}).get("angle_ranges_deg", {})
    tw.write("Table23_avo_input", pd.DataFrame(rows),
             "Volve: clustering with angle (AVO) information from the near / mid / far PSDM stacks compared with the "
             "post-stack input of the main comparison (same voxels, methods and seeds).",
             notes="AVO attributes: two-term Shuey fit R(θ) = A + B sin²θ over the three stacks (" +
                   ", ".join(f"{k} {v[0]:g}–{v[1]:g}°" for k, v in rng.items()) +
                   "; stacks normalised with the common RMS), intercept A, gradient B, A·B and envelope(far) − "
                   "envelope(near). Reference input for Δ: post-stack attributes (point inputs) or the post-stack "
                   "windows of the main comparison (window autoencoders); paired over seeds, t interval; verdict with "
                   f"the equivalence margin ±{pipe.cfg.get('statistics', {}).get('equivalence_margin', 0.05)}. "
                   "The seed interval ignores that the voxels of one well are dependent (deterministic algorithms give "
                   "near-zero widths); the well-bootstrap columns resample the wells as in Table 21 (same replicates)."
                   + (f" All-HC prevalence baseline {base:.3f}." if base is not None else ""))
    op = pipe.out / "metrics" / "avo_attribute_oracle.csv"
    if op.exists():
        o = pd.read_csv(op)
        names = {"avo_intercept": "AVO intercept A", "avo_gradient": "AVO gradient B", "avo_product": "A·B",
                 "far_near_env": "Envelope far − near"}
        tw.write("Table23b_avo_attribute_threshold", pd.DataFrame([{
            "Attribute": names.get(r.attribute, r.attribute), "Best threshold rule": f"{r.sign} {r.threshold:.3g}",
            "Flagged voxels": f"{100 * r.flagged_frac:.0f} %", "F1": f"{r.f1:.3f}",
            "Δ vs all-HC baseline": f"{r.f1 - r.baseline_f1:+.3f}"} for r in o.itertuples()]),
            "Volve: HC F1 of single-attribute thresholds on the well-path voxels (threshold chosen on the labels, an "
            "upper bound like the oracle F1).",
            notes=f"Thresholds: quantiles 1–99 % of the attribute on the well path, both signs. AVO attributes: "
                  f"{', '.join(names.get(n, n) for n in AVO_NAMES)}; DHI score: the post-stack rule of the main "
                  "comparison (mean of standardised envelope and sweetness).")


def make_all_tables(pipe, datasets):
    tw = TableWriter(pipe.out / "tables")
    mp = pipe.out / "metrics" / "metrics_long.csv"
    metrics = pd.read_csv(mp) if mp.exists() else pd.DataFrame()
    metrics = metrics[metrics.dataset.isin(datasets)] if not metrics.empty else metrics
    table_datasets(tw, pipe, datasets)
    table_attributes(tw, pipe)
    if not metrics.empty:
        table_methods(tw, pipe, metrics)
        table_internal(tw, pipe, metrics, datasets)
        table_reference(tw, pipe, metrics, datasets)
        table_stability_runtime(tw, pipe, metrics, datasets)
        table_statistics(tw, pipe, metrics, datasets)
    table_noise(tw, pipe)
    table_k(tw, pipe, datasets)
    table_natural_k(tw, pipe, datasets)
    table_ablation(tw, pipe)
    table_convergence(tw, pipe)
    table_latent(tw, pipe)
    table_convergence_effect(tw, pipe)
    for fn in (table_attribute_ae, table_dhi_baseline, table_k_cross,  # optional analyses
               lambda t, p: table_statistics_per_dataset(t, p, metrics),
               table_f3_reference, table_volve_wells, table_volve_checkshots, table_avo):
        try:
            fn(tw, pipe)
        except Exception:  # keep the other tables
            import traceback
            pipe.log.error(f"table {fn.__name__} failed:\n{traceback.format_exc()}")
    kept = tw.finalize()
    pipe.log.info(f"{len(tw.index)} tables written to {tw.out}")
    if kept:
        pipe.log.warning(f"not rebuilt (inputs missing), earlier files kept: {', '.join(kept)}")
    return tw.index
