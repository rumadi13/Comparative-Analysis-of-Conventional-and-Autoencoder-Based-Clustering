"""All publication figures. Each ``fig_*`` returns (name, caption) or None.

Figures are written to ``<output>/figures`` as PNG (600 dpi) and PDF (vector, embedded
TrueType fonts); captions are collected in ``figure_captions.md``.
"""
from __future__ import annotations

import glob
import json
import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from ..attributes import ATTRIBUTE_INFO
from ..models import METHOD_LABELS
from ..utils import ensure_dir
from .style import (AXIS, BLUE, CLASS_COLORS, COL2, FAMILY_COLORS, FAMILY_LABELS, GRID, HC_COLOR,
                    INK, INK2, MUTED, NEUTRAL, apply_style, cluster_cmap, cluster_colors,
                    div_cmap, panel_label, save_figure, seismic_cmap, seq_cmap)

LETTERS = "abcdefghijklmnopqrstuvwxyz"
HALO = {"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8}  # labels legible over lines


def _short(ds):
    """Dataset name without the region, e.g. 'F3' from 'F3 (Dutch North Sea)'."""
    return ds.label.split(" (")[0]


def _row_major(handles, ncol):
    """Order handles so that a legend with ncol columns reads row by row (matplotlib fills columns)."""
    nrow = int(np.ceil(len(handles) / ncol))
    grid = [handles[r * ncol:(r + 1) * ncol] for r in range(nrow)]
    return [grid[r][c] for c in range(ncol) for r in range(nrow) if c < len(grid[r])]


def _lg(handles, ncol, **kw):
    """One legend specification for _legends_below."""
    return {"handles": handles, "ncol": ncol, **kw}


def _legends_below(fig, specs, gap_in=0.10, between_in=0.03):
    """Stack figure legends centred under the lowest axes element (tick labels, x labels), top to bottom.
    specs: list of dicts with handles, ncol and further fig.legend keywords. Call after the layout is set."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    H = fig.bbox.height
    axs = [ax for ax in fig.axes if ax.get_visible() and ax.axison] or [ax for ax in fig.axes if ax.get_visible()]
    y = min(ax.get_tightbbox(rend).y0 for ax in axs) / H
    y -= gap_in * fig.dpi / H
    out = []
    for spec in specs:
        spec = dict(spec)
        handles, ncol = spec.pop("handles"), spec.pop("ncol")
        lg = fig.legend(handles=_row_major(handles, ncol), ncol=ncol, loc="upper center",
                        bbox_to_anchor=(0.5, y), **spec)
        fig.canvas.draw()
        y = lg.get_window_extent(rend).y0 / H - between_in * fig.dpi / H
        out.append(lg)
    return out


def _family_rule_handles():
    return [Line2D([], [], color=FAMILY_COLORS[f], lw=2.5, label=f"{FAMILY_LABELS[f]} (panel top rule)")
            for f in FAMILY_COLORS]


def _interior_ticks(ax, nbins=5, margin=0.04):
    """x ticks without labels at the very edge of the axis (they collide with the neighbouring panel)."""
    lo, hi = ax.get_xlim()
    t = MaxNLocator(nbins, steps=[1, 2, 5, 10]).tick_values(lo, hi)
    span = hi - lo
    ax.set_xticks([v for v in t if lo + margin * span <= v <= hi - margin * span])


def _score_tag(ax, text):
    """Score label inside a panel (upper right), legible over any colour."""
    ax.text(0.97, 0.95, text, transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85}, zorder=10)


_DSN = {"f3": "F3", "penobscot": "Penobscot", "volve": "Volve"}


# =============================================================================== helpers
class FigCtx:
    def __init__(self, pipe, datasets):
        self.pipe = pipe
        self.cfg = pipe.cfg
        self.out = ensure_dir(pipe.out / "figures")
        self.formats = tuple(self.cfg["figures"].get("formats", ["png", "pdf"]))
        self.dpi = int(self.cfg["figures"].get("dpi", 600))
        self.datasets = datasets
        self.ctx = {}
        self.methods = self._ordered_methods()
        self.seed0 = pipe.seeds[0]
        mp = pipe.out / "metrics" / "metrics_long.csv"
        self.metrics = pd.read_csv(mp) if mp.exists() else pd.DataFrame()
        self._pred = {}
        self._rank = {}

    def _ordered_methods(self):
        ms = self.pipe.enabled_methods()
        fam = lambda m: self.cfg["methods"][m].get("family", "conventional")  # noqa: E731
        return [m for m in ms if fam(m) == "conventional"] + [m for m in ms if fam(m) != "conventional"]

    def family(self, m):
        return self.cfg["methods"][m].get("family", "conventional")

    def get(self, key):
        if key not in self.ctx:
            self.ctx[key] = self.pipe.prepare(key)
        return self.ctx[key]

    def pred(self, tag, m, seed=None):
        seed = self.seed0 if seed is None else seed
        k = (tag, m, seed)
        if k not in self._pred:
            p = self.pipe._pred_path(tag, m, seed)
            if not p.exists():
                self._pred[k] = None
            else:
                z = np.load(p, allow_pickle=False)
                d = {f[len("labels__"):]: z[f] for f in z.files if f.startswith("labels__")}
                self._pred[k] = {"labels": d, "z_eval": z["z_eval"], "k": int(z["k"]),
                                 "history": json.loads(str(z["history"]))}
        return self._pred[k]

    def rank_map(self, key, m, seed=None):
        """old label -> rank by ascending mean DHI score on the eval set (HC = k-1)."""
        seed = self.seed0 if seed is None else seed
        kk = (key, m, seed)
        if kk not in self._rank:
            ctx = self.get(key)
            pr = self.pred(key, m, seed)
            P = ctx.fs.points(ctx.sets["eval"])
            dhi = self.pipe.dhi_score(ctx, P)
            lab = pr["labels"]["eval"]
            k = pr["k"]
            means = np.array([dhi[lab == c].mean() if np.any(lab == c) else -np.inf for c in range(k)])
            order = np.argsort(means)
            mp = np.empty(k, int)
            mp[order] = np.arange(k)
            self._rank[kk] = mp
        return self._rank[kk]

    def save(self, fig, name):
        save_figure(fig, self.out, name, self.formats, self.dpi)


def _family_spine(ax, color):
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(color)
    ax.spines["top"].set_linewidth(2.0)


def _section(ctx, idx, values, along="inline"):
    ds = ctx.ds
    k0, k1 = ds.analysis_k
    if along == "inline":
        img = np.full((ds.xls.size, k1 - k0), np.nan)
        img[idx[:, 1], idx[:, 2] - k0] = values
        x = ds.xls
    else:
        img = np.full((ds.ils.size, k1 - k0), np.nan)
        img[idx[:, 0], idx[:, 2] - k0] = values
        x = ds.ils
    ext = [x[0] - 0.5, x[-1] + 0.5, ds.t[k1 - 1] * 1000 + ds.dt * 500, ds.t[k0] * 1000 - ds.dt * 500]
    return img.T, ext


def _map(ctx, idx, values):
    ds = ctx.ds
    img = np.full((ds.ils.size, ds.xls.size), np.nan)
    img[idx[:, 0], idx[:, 1]] = values
    ext = [ds.xls[0] - 0.5, ds.xls[-1] + 0.5, ds.ils[0] - 0.5, ds.ils[-1] + 0.5]
    return img, ext


def _set_name(ctx, prefix):
    for s in ctx.sets:
        if s.startswith(prefix):
            return s
    return None


def _clip(a, q=99.0):
    v = np.nanpercentile(np.abs(a), q)
    return v if v > 0 else 1.0


def volve_f1_baseline(out):
    """F1 of labelling every Volve reference voxel HC (prevalence baseline for HC F1 / oracle F1)."""
    p = out / "metadata" / "dataset_volve.json"
    if not p.exists():
        return None
    cnt = json.load(open(p, encoding="utf-8")).get("reference_class_counts")
    if not cnt or sum(cnt.values()) == 0:
        return None
    prev = cnt.get("HC-bearing reservoir", 0) / sum(cnt.values())
    return 2 * prev / (1 + prev)


def _metric_mean(fc, key, m, col):
    df = fc.metrics
    if df.empty or col not in df:
        return np.nan
    s = df[(df.dataset == key) & (df.method == m)][col]
    return float(s.mean()) if len(s) else np.nan


# =============================================================================== Fig 1
def _workflow_experiments(cfg) -> list:
    """Columns (title, lines) of the lower band of the workflow figure, from the enabled experiments."""
    def on(name):
        return name in cfg and cfg[name].get("enabled", True)

    na = len(cfg["attributes"]["list"])
    cols = []
    if on("dhi_baseline"):
        cols.append(("No clustering (RQ1)", ["threshold on the DHI score,", "envelope or sweetness",
                                             f"{len(cfg['dhi_baseline']['rules'])} label-free rules"]))
    rep = []
    if on("attribute_ae"):
        rep.append(f"same input: AE or PCA of {na} attributes")
    if on("latent_sensitivity"):
        rep.append("latent size " + ", ".join(str(d) for d in cfg["latent_sensitivity"]["dims"]))
    if on("ablation"):
        rep.append("representation × algorithm")
    if rep:
        cols.append(("Representation (RQ3)", rep))
    if on("avo") and cfg["datasets"].get("volve", {}).get("mode", "segy") == "segy":
        cols.append(("AVO input, Volve (RQ4)", ["near/mid/far → 4 AVO attributes",
                                                f"alone or with the {na} attributes (+ AE)", "angle-stack windows → AE, CAE"]))
    rob = []
    ks = [k for name in ("k_analysis", "k_cross") if on(name) for k in cfg[name]["k_values"]]
    if ks:
        rob.append(f"k = {min(ks)}–{max(ks)}")
    if on("noise_sweep"):
        snr = cfg["noise_sweep"]["snr_db"]
        rob.append(f"added noise, SNR {max(snr)} → {min(snr)} dB")
    refs = [s for name, s in (("f3_reference", "F3 scoring"), ("volve_wells", "Volve mis-tie")) if on(name)]
    if refs:
        rob.append(", ".join(refs))
    if rob:
        cols.append(("Robustness (RQ4)", rob))
    return cols


def fig_workflow(fc):
    """Workflow diagram. Main comparison on a regular grid: four full-height columns (data, pre-processing, HC
    rule, evaluation) and two split columns (inputs; method families) joined by right-angled connectors.
    Band below it: the enabled controls and further experiments, one column per research question."""
    cfg = fc.cfg
    extra = _workflow_experiments(cfg)
    BAND = 16.0 if extra else 0.0          # height of the lower band, including the gap above it
    W = COL2 - 0.08                        # minus the saving pad: the PNG/PDF is exactly one column wide
    YM = 39.3 + BAND                       # isotropic drawing units: 1 unit = W/100 inch
    H = YM * W / 100
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, YM)
    ax.axis("off")
    PAD, LH, TITLE_H, RULE_H, HGAP = 0.4, 1.95, 3.0, 1.3, 0.45
    placed = []                            # (text, box x0, box x1) for the fit check

    def box(x, y, w, h, title, items, family=None):
        """Box with the title at the top (same offset in every box) and the content below it.
        items: str = body line, ("h", str) = sub-heading, "--" = dashed divider.
        Returns the y of the centre of every item."""
        ec = FAMILY_COLORS[family] if family else AXIS
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={PAD},rounding_size=1.0",
                                    fc=to_rgba(ec, 0.07) if family else "white", ec=ec,
                                    lw=1.2 if family else 0.8))
        hts = [RULE_H if it == "--" else LH + (HGAP if isinstance(it, tuple) and i else 0)
               for i, it in enumerate(items)]
        need = TITLE_H + sum(hts)
        if need > h - 2.0:
            fc.pipe.log.warning(f"Fig01: content of '{title}' ({need:.1f}) taller than its box ({h:.1f})")
        cur = y + h - 1.1
        placed.append((ax.text(x + w / 2, cur, title, ha="center", va="top", fontsize=7,
                               fontweight="bold", color=INK), x, x + w))
        cur -= TITLE_H
        ys = []
        for it, hh in zip(items, hts):
            if it == "--":
                yc = cur - hh / 2
                ax.plot([x + 1.2, x + w - 1.2], [yc, yc], lw=0.6, color=ec, ls=(0, (2.5, 1.5)))
            else:
                yc = cur - hh + LH / 2
                head = isinstance(it, tuple)
                t = ax.text(x + w / 2, yc, it[1] if head else it, ha="center", va="center",
                            fontsize=5.8 if head else 6.0, fontweight="bold" if head else "normal",
                            color=INK2)
                placed.append((t, x, x + w))
            ys.append(yc)
            cur -= hh
        return ys

    def route(x0, y0, x1, y1):
        """One unbroken connector from a box edge to the next box: horizontal, or right-angled through
        the middle of the gap (corners mitred), drawn as a single path that ends in the arrowhead."""
        xb = (x0 + x1) / 2
        pts = [(x0, y0), (x1, y1)] if abs(y0 - y1) < 1e-6 else [(x0, y0), (xb, y0), (xb, y1), (x1, y1)]
        ax.add_patch(FancyArrowPatch(path=MplPath(pts), arrowstyle="-|>", mutation_scale=6, lw=0.8,
                                     color=MUTED, joinstyle="miter", capstyle="butt"))

    def fan_out(x0, y0, x1, targets):      # one source -> several targets (shared trunk)
        for yt in targets:
            route(x0, y0, x1, yt)

    def fan_in(x0, sources, x1, yt):       # several sources -> one target (shared trunk)
        for ys_ in sources:
            route(x0, ys_, x1, yt)

    # ---------------------------------------------------------------- grid
    G = 3.6                                                        # gap between columns
    widths = {"data": 13.0, "pre": 12.6, "inp": 12.6, "met": 16.4, "hc": 12.0, "ev": 14.2}
    X, x = {}, 0.6
    for key, w in widths.items():
        X[key] = (x, w)
        x += w + G
    Y0, Y1 = 1.0 + BAND, YM - 1.0
    FH = Y1 - Y0
    SPLIT = 3.8                                                    # gap between the two halves
    HH = (FH - SPLIT) / 2
    YU, YL = Y0 + HH + SPLIT, Y0                                   # bottoms of the upper / lower halves
    ymid = (Y0 + Y1) / 2

    def left(key):                         # arrow tip just outside the left border
        return X[key][0] - PAD - 0.1

    def right(key):                        # connector starts on the right border
        return X[key][0] + X[key][1] + PAD

    # ---------------------------------------------------------------- content (from the configuration)
    na = len(cfg["attributes"]["list"])
    wcfg = cfg["features"]["window"]
    nw = 2 * round(wcfg["half_window_s"] / 0.004) + 1
    ch_label = {"amplitude": "amplitude", "envelope": "envelope", "inst_freq": "inst. frequency"}
    channels = [ch_label.get(c, c.replace("_", " ")) for c in wcfg["channels"]]
    k = int(cfg["project"]["n_clusters"])
    dhi = ", ".join(cfg["evaluation"]["hc_rule"]["attributes"])
    ntr, nev = cfg["features"]["n_train"], cfg["features"]["n_eval"]
    appendix = set(cfg.get("reporting", {}).get("appendix_datasets", []))
    vd = cfg["datasets"].get("volve", {})
    volve = (["LAS + picks →", "synthetic seismic", "+ petrophysical labels"]
             if vd.get("mode", "segy") == "synthetic" else
             ["SEG-Y 3D, mean of", "near/mid/far stacks", "+ CPI well labels"])
    pen = ["CBVS 3D"] + (["(supplementary)"] if "penobscot" in appendix else [])
    point_conv = [METHOD_LABELS[m] for m in fc.methods
                  if fc.family(m) == "conventional" and cfg["methods"][m].get("input") == "point"]
    win_conv = [METHOD_LABELS[m] for m in fc.methods
                if fc.family(m) == "conventional" and cfg["methods"][m].get("input") != "point"]
    aes = [METHOD_LABELS[m] for m in fc.methods if fc.family(m) != "conventional"]
    rows3 = [" · ".join(point_conv[i:i + 3]) for i in range(0, len(point_conv), 3)]

    # ---------------------------------------------------------------- boxes
    data = [("h", "F3"), "post-stack SEG-Y 3D", ("h", "Volve"), *volve]
    if "penobscot" in fc.datasets:
        data += [("h", "Penobscot"), *pen]
    box(X["data"][0], Y0, X["data"][1], FH, "Data", data)
    box(X["pre"][0], Y0, X["pre"][1], FH, "Pre-processing",
        ["ROI + padding", "dead-trace masking", "RMS normalisation", f"{na} trace attributes",
         "fixed voxel sampling", f"({ntr // 1000}k train, {nev // 1000}k eval)"])
    conv_items = [("h", "point input"), *rows3]
    if win_conv:
        conv_items += ["--", ("h", "window input"), " · ".join(win_conv)]
    yc = box(X["met"][0], YU, X["met"][1], HH, "Conventional", conv_items, family="conventional")
    y_pt = float(np.mean(yc[:1 + len(rows3)]))                     # centre of the point-input part
    y_wc = yc[-1] if win_conv else None                            # PCA+K-Means line
    box(X["met"][0], YL, X["met"][1], HH, "Autoencoder-based", [("h", "window input"), *aes],
        family="autoencoder")
    y_ae = YL + HH / 2
    box(X["inp"][0], YU, X["inp"][1], HH, "Point input", [f"{na} attributes", "per voxel", "(z-scored)"])
    box(X["inp"][0], YL, X["inp"][1], HH, "Window input",
        [f"{len(channels)} ch × {nw} samples", f"(±{wcfg['half_window_s'] * 1000:.0f} ms, z-scored)", *channels])
    ax.text(X["met"][0] + X["met"][1] / 2, YL + HH + SPLIT / 2,    # k belongs to the clustering step
            f"k = {k}" + (" (DBSCAN: target)" if "dbscan" in fc.methods else ""), ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=INK2)
    box(X["hc"][0], Y0, X["hc"][1], FH, "HC identification",
        [("h", "DHI score"), "mean of z-scored", dhi,
         ("h", "HC candidate"), "cluster with the", "highest mean DHI"])
    ev = [("h", "References (RQ1, RQ3)"), "F3: bright-spot map", "Volve: CPI well labels", "(well bootstrap)"]
    if "penobscot" in fc.datasets:
        ev.append("Penobscot: L-30 vs B-41")
    ev += [("h", "Label-free (RQ2)"), "Sil · CH · DB", "stability over seeds", "wall-clock time",
           ("h", "Statistics"), "per-dataset Friedman", "effect sizes · TOST"]
    box(X["ev"][0], Y0, X["ev"][1], FH, "Evaluation", ev)

    # ---------------------------------------------------------------- connectors
    route(right("data"), ymid, left("pre"), ymid)
    fan_out(right("pre"), ymid, left("inp"), [y_pt, y_ae])
    route(right("inp"), y_pt, left("met"), y_pt)
    fan_out(right("inp"), y_ae, left("met"), [y_ae] + ([y_wc] if y_wc is not None else []))
    fan_in(right("met"), [YU + HH / 2, y_ae], left("hc"), ymid)
    route(right("hc"), ymid, left("ev"), ymid)

    # ---------------------------------------------------------------- controls and further experiments
    if extra:
        bx, bw, bh = X["data"][0], X["ev"][0] + X["ev"][1] - X["data"][0], BAND - 3.8
        ax.add_patch(FancyBboxPatch((bx, 1.0), bw, bh, boxstyle=f"round,pad={PAD},rounding_size=1.0",
                                    fc="white", ec=AXIS, lw=0.8))
        ax.text(bx + bw / 2, 1.0 + bh - 0.9, "Controls and further experiments (same voxels and references)",
                ha="center", va="top", fontsize=7, fontweight="bold", color=INK)
        cw = bw / len(extra)
        for i, (title, lines) in enumerate(extra):
            x0, ytop = bx + i * cw, 1.0 + bh - 3.9
            if i:
                ax.plot([x0, x0], [1.4, ytop + 0.6], lw=0.6, color=AXIS)
            for j, s in enumerate([title, *lines]):
                placed.append((ax.text(x0 + cw / 2, ytop - (j + 0.5) * LH + (0.3 if j == 0 else 0), s, ha="center",
                                       va="center", fontsize=6.0 if j else 5.8,
                                       fontweight="normal" if j else "bold", color=INK2), x0 + PAD, x0 + cw - PAD))
        for key, down in (("pre", True), ("ev", False)):           # inputs go down, results go up to the evaluation
            xc, top, bot = X[key][0] + X[key][1] / 2, Y0 - PAD, 1.0 + bh + PAD
            ends = [(xc, top), (xc, bot + 0.1)] if down else [(xc, bot), (xc, top - 0.1)]
            ax.add_patch(FancyArrowPatch(path=MplPath(ends), arrowstyle="-|>", mutation_scale=6, lw=0.8,
                                         color=MUTED, capstyle="butt"))

    # ---------------------------------------------------------------- fit check (text inside its box)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t, x0, x1 in placed:
        bb = t.get_window_extent(rend).transformed(inv)
        if bb.x0 < x0 - PAD + 0.25 or bb.x1 > x1 + PAD - 0.25:
            fc.pipe.log.warning(f"Fig01: '{t.get_text()}' wider than its box")
    fc.save(fig, "Fig01_workflow")
    return "Fig01_workflow", ("Workflow of the comparative study. Top: main comparison. All methods share the "
                              "voxels, the number of clusters k (a target for DBSCAN) and the label-free "
                              "hydrocarbon (HC) rule; point inputs feed the attribute-based conventional methods "
                              "and window inputs feed PCA+K-Means and the autoencoder family. Bottom: controls "
                              "and further experiments, by research question (RQ).")


# =============================================================================== Fig 2
def _od_well_xy(path):
    txt = open(path, encoding="latin-1").read().split("!")
    for line in txt[-1].strip().splitlines():
        p = line.split()
        if len(p) >= 2:
            try:
                return float(p[0]), float(p[1])
            except ValueError:
                continue
    return None


def fig_study_areas(fc):
    keys = [k for k in fc.datasets]
    fig, axes = plt.subplots(1, len(keys), figsize=(COL2, 2.6))
    axes = np.atleast_1d(axes)
    root = fc.cfg["project"]["data_root"]
    for n, (ax, key) in enumerate(zip(axes, keys)):
        ctx = fc.get(key)
        ds = ctx.ds
        if ds.kind == "3d":
            sv = ds.survey
            i0, i1 = sv.inl_range[:2]
            c0, c1 = sv.crl_range[:2]
            corners = np.array([(i0, c0), (i0, c1), (i1, c1), (i1, c0), (i0, c0)], float)
            x, y = sv.binid_to_xy(corners[:, 0], corners[:, 1])
            ax.plot(x / 1e3, y / 1e3, color=MUTED, lw=0.8)
            ax.fill(x / 1e3, y / 1e3, color=NEUTRAL, lw=0, zorder=0)
            r = np.array([(ds.ils[0], ds.xls[0]), (ds.ils[0], ds.xls[-1]), (ds.ils[-1], ds.xls[-1]),
                          (ds.ils[-1], ds.xls[0]), (ds.ils[0], ds.xls[0])], float)
            rx, ry = sv.binid_to_xy(r[:, 0], r[:, 1])
            ax.plot(rx / 1e3, ry / 1e3, color=BLUE[600], lw=1.2, label="Analysis ROI")
            ref = ds.reference or {}
            if ref.get("type") == "polygon_window":
                px, py = sv.binid_to_xy(ref["polygon_ilxl"][:, 0], ref["polygon_ilxl"][:, 1])
                ax.add_patch(MplPolygon(np.column_stack([px, py]) / 1e3, closed=True, fc=HC_COLOR,
                                        ec=INK, lw=0.6, alpha=0.85, label="Bright-spot outline", zorder=2))
                from ..io.archive import resolve_glob
                wdir = os.path.dirname(fc.cfg["datasets"][key]["survey"]).replace("\\", "/")
                for wp in resolve_glob(root, f"{wdir}/WellInfo/*.well", fc.cfg["project"]["cache_dir"]):
                    xy = _od_well_xy(wp)
                    if xy:
                        ax.plot(xy[0] / 1e3, xy[1] / 1e3, "o", ms=3.5, mfc="white", mec=INK, mew=0.8)
                        ax.annotate(os.path.splitext(os.path.basename(wp))[0], (xy[0] / 1e3, xy[1] / 1e3),
                                    xytext=(4, -2), textcoords="offset points", fontsize=5.8, color=INK2,
                                    va="top", bbox=HALO, zorder=5)
            if ref.get("type") == "wells":
                for w in ref["wells"]:
                    wx, wy = sv.binid_to_xy(w["il"], w["xl"])
                    filled = w["expected"] in ("hc", "hc_shows")
                    ax.plot(wx / 1e3, wy / 1e3, "o", ms=4, mfc=HC_COLOR if filled else "white", mec=INK, mew=0.8)
                    ax.annotate(f"{w['name']} ({'shows' if filled else 'dry'})", (wx / 1e3, wy / 1e3),
                                xytext=(0, -6), textcoords="offset points", fontsize=5.8, color=INK2,
                                ha="center", va="top", bbox=HALO, zorder=5)
            if ref.get("type") == "well_logs":
                _volve_well_paths(ax, ds, rx, ry)
            ax.set_aspect("equal", adjustable="datalim")  # equal-sized panels; the limits absorb the slack
            ax.set_xlabel("Easting (km)")
            if n == 0:
                ax.set_ylabel("Northing (km)")
            ax.set_title(ds.label, fontsize=7)                # CRS in the caption: one title line per panel
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        else:
            from ..io.wells import read_volve_picks
            picks = read_volve_picks(os.path.join(root, fc.cfg["datasets"][key]["picks"]))
            names = [w["name"] for w in ds.meta["wells"]]
            ends = {}
            for wk, g in picks.groupby("WELL_KEY"):
                g = g.dropna(subset=["EASTING", "NORTHING"]).sort_values("DEPTH")
                if g.empty:
                    continue
                on = wk in names
                ax.plot(g.EASTING / 1e3, g.NORTHING / 1e3, color=INK if on else AXIS, lw=0.9 if on else 0.5,
                        zorder=3 if on else 1)
                ax.plot(g.EASTING.iloc[-1] / 1e3, g.NORTHING.iloc[-1] / 1e3, "o", ms=3.5 if on else 1.8,
                        mfc=HC_COLOR if on else AXIS, mec=INK if on else AXIS, mew=0.6, zorder=4 if on else 1)
                if on:
                    ends[wk] = (g.EASTING.iloc[-1] / 1e3, g.NORTHING.iloc[-1] / 1e3)
            if ends:
                xy = np.array(list(ends.values()))
                cx, cy = xy[:, 0].mean(), xy[:, 1].mean()
                ax.set_xlim(cx - 3.2, cx + 3.2)
                ax.set_ylim(cy - 2.6, cy + 2.6)
                xt = cx + 1.6
                for n_, (wk, (ex, ey)) in enumerate(sorted(ends.items(), key=lambda kv: -kv[1][1])):
                    yt = cy + 2.0 - 0.75 * n_
                    ax.annotate(wk.replace("15/9-", ""), (ex, ey), xytext=(xt, yt), textcoords="data",
                                fontsize=5.8, color=INK2, va="center",
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=2))
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("Easting (km)")
            ax.set_title(ds.label, fontsize=7)
        ax.grid(True)
        ax.tick_params(labelsize=6)
        panel_label(ax, f"({LETTERS[n]})")
    h = [Line2D([], [], color=BLUE[600], lw=1.2, label="Analysis ROI"),
         Patch(fc=HC_COLOR, ec=INK, lw=0.6, label="Interpreted bright spot (F3)"),
         Line2D([], [], marker="o", ls="", mfc=HC_COLOR, mec=INK, label="Well with HC (shows / logs)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Other / dry well")]
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fc.save(fig, "Fig02_study_areas")
    volve_txt = ("Volve well trajectories from the official picks (wells with logs used for the synthetic data "
                 "highlighted)." if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else
                 "Volve well paths (from the definitive directional surveys) of the wells with CPI petrophysics "
                 "used as reference; filled end markers = wells with HC-bearing voxels.")
    crs = {}
    for key in keys:
        sv_ = getattr(fc.get(key).ds, "survey", None)
        crs.setdefault(getattr(sv_, "crs", "") or "", []).append(_short(fc.get(key).ds))
    crs_txt = "; ".join(f"{' and '.join(v)} in {k}" if k else f"{' and '.join(v)} in the projected grid of the "
                        "survey file" for k, v in crs.items())
    return "Fig02_study_areas", ("Study areas. Survey outlines (grey), analysis regions of interest (blue), "
                                 "interpreted F3 shallow-gas bright-spot outline (orange), Penobscot wells "
                                 "L-30 (oil and gas shows) and B-41 (dry), and " + volve_txt +
                                 f" Coordinates in km: {crs_txt}.")


def _volve_well_paths(ax, ds, rx, ry):
    """Volve CPI wells: path inside the ROI from the labelled voxels, names in a side column."""
    ref = ds.reference
    sv = ds.survey
    il = ds.ils[ref["voxels"][:, 0]]
    xl = ds.xls[ref["voxels"][:, 1]]
    vx, vy = sv.binid_to_xy(il, xl)
    ends = {}
    for wi, w in enumerate(ref["wells"]):
        m = ref["well"] == wi
        if not m.any():
            continue
        px, py = ref.get("paths_xy", {}).get(w["name"], (None, None))
        if px is not None:  # full trajectory (thin) + labelled part (thick)
            ax.plot(px / 1e3, py / 1e3, color=MUTED, lw=0.4, zorder=2)
        ax.plot(vx[m] / 1e3, vy[m] / 1e3, color=INK, lw=0.9, zorder=3)
        has_hc = bool(np.any(ref["label"][m] == ref.get("hc_class", 2)))
        ax.plot(vx[m][-1] / 1e3, vy[m][-1] / 1e3, "o", ms=2.8, mfc=HC_COLOR if has_hc else "white",
                mec=INK, mew=0.6, zorder=4)
        ends[w["name"]] = (vx[m][-1] / 1e3, vy[m][-1] / 1e3)
    if not ends:
        return
    # two label columns (left / right of the ROI), each ordered by northing -> few crossing leaders
    x0, x1 = rx.min() / 1e3, rx.max() / 1e3
    y0, y1 = ry.min() / 1e3, ry.max() / 1e3
    xmid = np.median([e[0] for e in ends.values()])
    for side, xt, ha in (("left", x0 - 0.3, "right"), ("right", x1 + 0.3, "left")):
        names = [k for k in ends if (ends[k][0] < xmid) == (side == "left")]
        names.sort(key=lambda k: -ends[k][1])
        if not names:
            continue
        cy = np.mean([ends[k][1] for k in names])
        span = min(y1 - y0, 0.42 * (len(names) - 1))
        ys = np.linspace(cy + span / 2, cy - span / 2, len(names)) if len(names) > 1 else [cy]
        for nm, yt in zip(names, ys):
            ex, ey = ends[nm]
            ax.annotate(nm.replace("15/9-", ""), (ex, ey), xytext=(xt, yt), textcoords="data", fontsize=5.2,
                        color=INK2, va="center", ha=ha,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=1.5))


# =============================================================================== Fig 3
def fig_sections(fc):
    keys = list(fc.datasets)
    fig, axes = plt.subplots(1, len(keys), figsize=(COL2, 2.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1.3 if fc.get(k).ds.kind == "3d" else 1 for k in keys]})
    axes = np.atleast_1d(axes)
    class_legend = None
    images = []                                            # one common amplitude scale -> one colorbar
    for n, (ax, key) in enumerate(zip(axes, keys)):
        ctx = fc.get(key)
        ds = ctx.ds
        a = ctx.attrs["amplitude"]
        if ds.kind == "3d":
            sname = _set_name(ctx, "inline_")
            idx = ctx.sets[sname]
            img, ext = _section(ctx, idx, a[idx[:, 0], idx[:, 1], idx[:, 2]])
            v = _clip(img)
            im = ax.imshow(img, cmap=seismic_cmap(), vmin=-v, vmax=v, extent=ext, aspect="auto")
            images.append((im, v))
            il = int(sname.split("_")[1])
            i = int(np.argmin(np.abs(ds.ils - il)))
            for hn, g in ds.horizons.items():
                hz = g[i] * 1000
                inside = (hz > ext[3]) & (hz < ext[2])
                if not inside.any():
                    continue
                ax.plot(ds.xls, np.where(inside, hz, np.nan), lw=0.7, color=INK2)
                j = int(np.nonzero(inside)[0][0])
                ax.text(ds.xls[j] + 3, hz[j] - 4, hn, fontsize=5.5, color=INK2, bbox=HALO)
            ax.set_ylim(ext[2], ext[3])
            ref = ds.reference or {}
            if ref.get("type") == "polygon_window":
                m = ref["mask2d"][i]
                zr = np.where(m, ref["zref"][i] * 1000, np.nan)
                hw = ref["half_window_s"] * 1000
                ax.plot(ds.xls, zr - hw, color=INK, lw=0.9)
                ax.plot(ds.xls, zr + hw, color=INK, lw=0.9)
                if m.any():                                  # label right of the band, clear of the data lines
                    jx = np.nonzero(m)[0]
                    ax.annotate("reference band", (ds.xls[jx[-1]], np.nanmean(zr[jx[-6:]])),
                                xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                                fontsize=5.5, color=INK, bbox=HALO,
                                arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5, "shrinkA": 0, "shrinkB": 0})
            if ref.get("type") == "wells":
                for w in ref["wells"]:
                    if abs(w["il"] - il) < 3 and ds.xls[0] <= w["xl"] <= ds.xls[-1]:
                        ax.axvline(w["xl"], color=INK, lw=0.9)
                        ax.text(w["xl"] + 3, ext[3] + 15, w["name"], fontsize=5.8, va="top", bbox=HALO)
            if ref.get("type") == "well_logs":
                _well_class_overlay(ax, fc, key, ds, i)
                class_legend = ds.meta["class_names"]
            ax.set_xlabel("Crossline")
            ax.set_ylabel("TWT (ms)")
            ax.set_title(f"{_short(ds)} · inline {il}")       # region names are in Fig. 2
        else:
            sets = ctx.sets["panel"]
            tw = ds.meta["trace_well"]
            wells = ds.meta["wells"]
            for wi, w in enumerate(wells):
                rows = sets[tw[sets[:, 0]] == wi]
                if len(rows) == 0:
                    continue
                tr = rows[0, 0]
                ks = np.sort(rows[:, 2])
                s = a[tr, 0, ks]
                t = ds.t[ks] * 1000
                sc = 0.45 / _clip(a[tr, 0, ks], 99)
                ax.plot(wi + s * sc, t, color=INK, lw=0.5)
                ax.fill_betweenx(t, wi, wi + np.clip(s * sc, 0, None), color=INK2, lw=0)
                cls = ds.labels[tr, 0, ks]
                for c, col in CLASS_COLORS.items():
                    mm = cls == c
                    ax.scatter(np.full(mm.sum(), wi - 0.42), t[mm], s=2.5, marker="s", c=col, lw=0)
            ax.set_xticks(range(len(wells)))
            ax.set_xticklabels([w["name"].replace("15/9-", "") for w in wells], rotation=45, fontsize=6)
            ax.invert_yaxis()
            ax.set_ylabel("TWT (ms)")
            ax.set_title(f"{ds.label}: synthetic traces ({ds.meta.get('snr_db')} dB)")
            class_legend = ds.meta["class_names"]
        panel_label(ax, f"({LETTERS[n]})")
    if images:                                             # same RMS-normalised data: one scale for all panels
        vc = max(v for _, v in images)
        for im_, _ in images:
            im_.set_clim(-vc, vc)
        cb = fig.colorbar(images[0][0], ax=list(axes), fraction=0.025, pad=0.01, aspect=30)
        cb.set_label("Amplitude (RMS units)", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
    if class_legend:
        h = [Patch(fc=CLASS_COLORS[c], ec=INK, lw=0.4, label=nm) for c, nm in class_legend.items()]
        fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=5.8,
                   title="Volve petrophysical class (squares in c)", title_fontsize=6)
    fc.save(fig, "Fig03_seismic_data")
    if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic":
        vtxt = ("(c) Volve well-log-constrained synthetic traces with petrophysical classes "
                "(strip at the left of each trace).")
    else:
        rad = fc.cfg["datasets"].get("volve", {}).get("display", {}).get("well_section_radius", 5)
        vtxt = ("(c) Volve inline (mean of the near, mid and far PSDM angle stacks) with the BCU and the top/base "
                f"Hugin horizons; squares = CPI petrophysical class of the well-path voxels within ±{rad} inlines.")
    return "Fig03_seismic_data", ("Input seismic. (a) F3 inline through the shallow-gas bright spot with "
                                  "interpreted horizons and the reference band (±half-window around the "
                                  "interpreted bright-spot time); (b) Penobscot inline through well L-30; " + vtxt)


def _well_class_overlay(ax, fc, key, ds, i, classes=True):
    """Volve well-path voxels within ±radius inlines of ROI inline index ``i`` on a section."""
    ref = ds.reference
    rad = int(fc.cfg["datasets"][key].get("display", {}).get("well_section_radius", 5))
    v = ref["voxels"]
    m = np.abs(v[:, 0] - i) <= rad
    if not m.any():
        return
    if not classes:
        ax.scatter(ds.xls[v[m, 1]], ds.t[v[m, 2]] * 1000, s=1.2, c=INK, lw=0, zorder=4)
        return
    for c in sorted(CLASS_COLORS):
        mm = m & (ref["label"] == c)
        ax.scatter(ds.xls[v[mm, 1]], ds.t[v[mm, 2]] * 1000, s=4.0, marker="s", c=CLASS_COLORS[c],
                   edgecolors=INK, linewidths=0.3, zorder=4 + c)


# =============================================================================== Fig 4
def fig_attributes(fc, key="f3"):
    if key not in fc.datasets:
        return None
    ctx = fc.get(key)
    sname = _set_name(ctx, "inline_")
    idx = ctx.sets[sname]
    show = [n for n in ["amplitude", "envelope", "inst_freq", "sweetness", "spec_ratio", "rel_ai"]
            if n in ctx.attrs]
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.6), sharex=True, sharey=True)
    for n, (ax, name) in enumerate(zip(axes.ravel(), show)):
        v = ctx.attrs[name][idx[:, 0], idx[:, 1], idx[:, 2]]
        img, ext = _section(ctx, idx, v)
        signed = name in ("amplitude", "rel_ai", "spec_ratio", "cos_phase")
        if signed:
            c = _clip(img)
            im = ax.imshow(img, cmap=seismic_cmap() if name == "amplitude" else div_cmap(),
                           vmin=-c, vmax=c, extent=ext, aspect="auto")
        else:
            lo, hi = np.nanpercentile(img, [1, 99])
            im = ax.imshow(img, cmap=seq_cmap(), vmin=lo, vmax=hi, extent=ext, aspect="auto")
        ax.set_title(ATTRIBUTE_INFO[name][0])
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.ax.tick_params(labelsize=5.5)
        if name == "inst_freq":
            cb.set_label("Hz", fontsize=6)
        ref = ctx.ds.reference or {}
        if ref.get("type") == "polygon_window":
            i = int(np.argmin(np.abs(ctx.ds.ils - int(sname.split('_')[1]))))
            zr = np.where(ref["mask2d"][i], ref["zref"][i] * 1000, np.nan)
            ax.plot(ctx.ds.xls, zr - ref["half_window_s"] * 1000, color=INK, lw=0.6)
            ax.plot(ctx.ds.xls, zr + ref["half_window_s"] * 1000, color=INK, lw=0.6)
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes[-1]:
        ax.set_xlabel("Crossline")
    for ax in axes[:, 0]:
        ax.set_ylabel("TWT (ms)")
    fig.tight_layout()
    fc.save(fig, "Fig04_attributes_f3")
    return "Fig04_attributes_f3", (f"Selected seismic attributes on F3 {sname.replace('_', ' ')}; black lines bound "
                                   "the bright-spot reference band. Signed attributes use a diverging scale "
                                   "with a neutral midpoint, magnitudes a single-hue sequential scale.")


def fig_attr_corr(fc):
    keys = list(fc.datasets)
    fig, axes = plt.subplots(1, len(keys), figsize=(COL2, 2.75))
    axes = np.atleast_1d(axes)
    im = None
    for n, (ax, key) in enumerate(zip(axes, keys)):
        ctx = fc.get(key)
        P = ctx.fs.raw_points(ctx.sets["eval"])
        C = np.corrcoef(P.T)
        im = ax.imshow(C, cmap=div_cmap(), vmin=-1, vmax=1)
        names = [ATTRIBUTE_INFO[a][0].replace("Instantaneous", "Inst.").replace("Spectral magnitude", "Spec.")
                 .replace("Relative acoustic impedance", "Rel. AI").replace("Cosine of instantaneous phase", "cos φ")
                 .replace("Low/high spectral ratio", "Spec. ratio") for a in ctx.fs.point_names]
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=5.3)
        ax.set_yticklabels(names if n == 0 else [], fontsize=5.3)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                if i != j and abs(C[i, j]) >= 0.8:
                    ax.text(j, i, f"{C[i, j]:.1f}", ha="center", va="center", fontsize=4.2,
                            color="white" if abs(C[i, j]) > 0.9 else INK)
        ax.set_title(ctx.ds.label, fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        panel_label(ax, f"({LETTERS[n]})")
    cax = axes[-1].inset_axes([1.05, 0.0, 0.045, 1.0])  # exactly as tall as the matrices
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Pearson r", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    fc.save(fig, "Fig05_attribute_correlation")
    return "Fig05_attribute_correlation", ("Pearson correlation between the (log-transformed) attributes on the "
                                           "evaluation voxels; only |r| ≥ 0.8 is annotated. Strong redundancy among "
                                           "amplitude-magnitude attributes motivates learned low-dimensional representations.")


# =============================================================================== Fig 6
def fig_training(fc):
    keys = list(fc.datasets)
    ae_methods = [m for m in fc.methods if fc.family(m) == "autoencoder"]
    fig, axes = plt.subplots(len(keys), len(ae_methods), figsize=(COL2, 1.45 * len(keys) + 0.4), squeeze=False)
    for r, key in enumerate(keys):
        for c, m in enumerate(ae_methods):
            ax = axes[r, c]
            pr = fc.pred(key, m)
            if pr is None:
                ax.axis("off")
                continue
            h = pr["history"]
            if m == "dec":
                d = h.get("dec", {})
                kl = d.get("kl", [])
                ax.plot(np.arange(1, len(kl) + 1), kl, color=INK, lw=1.2)
                ax.set_ylabel("KL(P‖Q)")
            else:
                tr, va = h.get("train_loss", []), h.get("val_loss", [])
                e = np.arange(1, len(tr) + 1)
                ax.plot(e, tr, color=MUTED, lw=1.2)
                ax.plot(e, va, color=FAMILY_COLORS["autoencoder"], lw=1.4)
                if c == 0:
                    ax.set_ylabel("Loss")
            ax.grid(True, axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_title(f"{METHOD_LABELS[m]} · {_short(fc.get(key).ds)}", fontsize=6.5)
            if r == len(keys) - 1:
                ax.set_xlabel("Epoch")
            panel_label(ax, f"({LETTERS[r * len(ae_methods) + c]})")
    fig.tight_layout()
    _legends_below(fig, [_lg(handles=[Line2D([], [], color=MUTED, lw=1.2, label="training loss"),
                                       Line2D([], [], color=FAMILY_COLORS["autoencoder"], lw=1.4,
                                              label="validation loss"),
                                       Line2D([], [], color=INK, lw=1.2, label="IDEC refinement: KL(P‖Q)")],
                              ncol=3)])
    fc.save(fig, "Fig06_training_curves")
    return "Fig06_training_curves", ("Autoencoder training (seed 0): reconstruction loss on training and held-out "
                                     "validation windows (early stopping on validation), and KL divergence during "
                                     "IDEC refinement.")


# =============================================================================== Fig 7
def fig_k_analysis(fc):
    files = sorted(glob.glob(str(fc.pipe.out / "metrics" / "k_analysis" / "*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files])
    df = df[df.dataset.isin(fc.datasets)]
    keys = [k for k in fc.datasets if k in set(df.dataset)]
    rows = [("silhouette", "Silhouette (attribute space)", True), ("davies_bouldin", "Davies–Bouldin index", False)]
    det = {"f3": ("f1", "F1 vs bright-spot map"), "volve": ("oracle_f1", "Oracle F1 vs HC labels"),
           "penobscot": ("hc_volume_frac", "HC-candidate volume fraction")}
    fig, axes = plt.subplots(3, len(keys), figsize=(COL2, 4.6), squeeze=False, sharex=True)
    for c, key in enumerate(keys):
        d = df[df.dataset == key]
        specs = rows + [(det.get(key, ("hc_volume_frac", ""))[0], det.get(key, ("", "HC fraction"))[1], True)]
        for r, (col, lab, _) in enumerate(specs):
            ax = axes[r, c]
            if col not in d:
                ax.axis("off")
                continue
            for m, g in d.groupby("method"):
                g = g.sort_values("k")
                ax.plot(g.k, g[col], color=FAMILY_COLORS[fc.family(m)], lw=0.7, alpha=0.45)
            for fam, g in d.assign(fam=d.method.map(fc.family)).groupby("fam"):
                med = g.groupby("k")[col].median()
                ax.plot(med.index, med.values, color=FAMILY_COLORS[fam], lw=2.0, marker="o", ms=3)
            ax.axvline(fc.pipe.k, color=INK, lw=0.6, zorder=0)
            ax.grid(True, axis="y")
            ax.set_ylabel(lab, fontsize=6.5)
            if r == 0:
                ax.set_title(fc.get(key).ds.label)
            if r == 2:
                ax.set_xlabel("Number of clusters k")
            panel_label(ax, f"({LETTERS[r * len(keys) + c]})")
    h = [Line2D([], [], color=FAMILY_COLORS[f], lw=2, marker="o", ms=3, label=f"{FAMILY_LABELS[f]} (median)")
         for f in FAMILY_COLORS] + [Line2D([], [], color=MUTED, lw=0.7, label="individual methods (thin)"),
                                    Line2D([], [], color=INK, lw=0.6, label=f"selected k = {fc.pipe.k}")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fc.save(fig, "Fig07_k_sensitivity")
    return "Fig07_k_sensitivity", ("Sensitivity to the number of clusters k (seed 0; trained representations re-clustered). "
                                   "Thin lines: individual methods; thick lines: family medians; vertical line: k used "
                                   "for the main comparison.")


# =============================================================================== Fig 8/9
def _grid_axes(n_panels, ncols=4, h_per=1.55, extra=0.5):
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(COL2, h_per * nrows + extra), sharex=True, sharey=True,
                             squeeze=False)
    return fig, axes


def _cluster_legend(fig, k, family=True):
    """Cluster colours (and the family colour of the panel top rule) under the panel grid."""
    cols = cluster_colors(k)
    h = [Patch(fc=cols[i], label=f"C{i + 1}") for i in range(k - 1)] + \
        [Patch(fc=cols[-1], label=f"C{k} · HC candidate")]
    specs = [_lg(handles=h, ncol=k, title="Clusters ordered by mean DHI score (envelope + sweetness), low → high",
                  title_fontsize=6)]
    if family:
        specs.append(_lg(handles=_family_rule_handles(), ncol=2))
    _legends_below(fig, specs)


_LETTER = {"f3": "a", "penobscot": "b", "volve": "c"}


def _appendix(cfg) -> set:
    """Datasets reported in the appendix (reporting.appendix_datasets): their own figures are named FigA*."""
    return set(cfg.get("reporting", {}).get("appendix_datasets", []))


def fig_cluster_sections(fc, key):
    if key not in fc.datasets or fc.get(key).ds.kind != "3d":
        return None
    ctx = fc.get(key)
    ds = ctx.ds
    sname = _set_name(ctx, "inline_")
    idx = ctx.sets[sname]
    il = int(sname.split("_")[1])
    i = int(np.argmin(np.abs(ds.ils - il)))
    fig, axes = _grid_axes(len(fc.methods) + 1)
    ax0 = axes.ravel()[0]
    a = ctx.attrs["amplitude"][idx[:, 0], idx[:, 1], idx[:, 2]]
    img, ext = _section(ctx, idx, a)
    v = _clip(img)
    ax0.imshow(img, cmap=seismic_cmap(), vmin=-v, vmax=v, extent=ext, aspect="auto")
    ax0.set_title("Amplitude")
    k = fc.pipe.k

    def overlay(ax):
        ref = ds.reference or {}
        if ref.get("type") == "polygon_window":
            zr = np.where(ref["mask2d"][i], ref["zref"][i] * 1000, np.nan)
            ax.plot(ds.xls, zr - ref["half_window_s"] * 1000, color=INK, lw=0.6)
            ax.plot(ds.xls, zr + ref["half_window_s"] * 1000, color=INK, lw=0.6)
        if ref.get("type") == "wells":
            for w in ref["wells"]:
                if abs(w["il"] - il) < 3:
                    ax.axvline(w["xl"], color=INK, lw=0.7)
        if ref.get("type") == "well_logs":
            _well_class_overlay(ax, fc, key, ds, i, classes=False)
    overlay(ax0)
    panel_label(ax0, "(a)")
    for n, m in enumerate(fc.methods, start=1):
        ax = axes.ravel()[n]
        pr = fc.pred(key, m)
        if pr is None:
            ax.axis("off")
            continue
        rk = fc.rank_map(key, m)[pr["labels"][sname]]
        img, ext = _section(ctx, idx, rk.astype(float))
        ax.imshow(img, cmap=cluster_cmap(k), vmin=-0.5, vmax=k - 0.5, extent=ext, aspect="auto")
        overlay(ax)
        ax.set_title(METHOD_LABELS[m])
        f1 = _metric_mean(fc, key, m, "f1")
        if np.isfinite(f1):
            _score_tag(ax, f"F1 {f1:.2f}")
        _family_spine(ax, FAMILY_COLORS[fc.family(m)])
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes.ravel()[len(fc.methods) + 1:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Crossline")
    for ax in axes[:, 0]:
        ax.set_ylabel("TWT (ms)")
    _interior_ticks(axes[-1, 0])
    fig.tight_layout()
    _cluster_legend(fig, k)
    name =(f"FigA1_cluster_sections_{key}" if key in _appendix(fc.cfg) else
            f"Fig08{_LETTER.get(key, 'x')}_cluster_sections_{key}")
    fc.save(fig, name)
    rad = fc.cfg["datasets"][key].get("display", {}).get("well_section_radius", 5)
    extra = {"f3": "Black lines bound the bright-spot reference band; F1 = map-level detection score (mean over seeds).",
             "penobscot": "Vertical line: well L-30 (oil and gas shows).",
             "volve": f"Black dots: CPI-labelled well-path voxels within ±{rad} inlines (mainly 15/9-F-11 B); "
                      "F1 = HC-candidate cluster vs HC-bearing CPI voxels (mean over seeds)."}.get(key, "")
    return name, (f"Cluster sections on {ds.label} inline {il} (seed 0). Clusters are re-ordered by mean DHI "
                  f"score so that colours are comparable between methods; orange = HC-candidate cluster. {extra}")


def fig_cluster_maps(fc, key):
    if key not in fc.datasets or fc.get(key).ds.kind != "3d":
        return None
    ctx = fc.get(key)
    ds = ctx.ds
    sname = next((s for s in ("surface", "horizon") if s in ctx.sets), None) or _set_name(ctx, "tslice_")
    if sname is None:
        return None
    idx = ctx.sets[sname]
    k = fc.pipe.k
    fig, axes = _grid_axes(len(fc.methods) + 1, h_per=1.75)
    ax0 = axes.ravel()[0]
    img, ext = _map(ctx, idx, ctx.attrs["envelope"][idx[:, 0], idx[:, 1], idx[:, 2]])
    lo, hi = np.nanpercentile(img, [1, 99])
    ax0.imshow(img, cmap=seq_cmap(), vmin=lo, vmax=hi, extent=ext, origin="lower", aspect="auto")
    ax0.set_title("Envelope")
    ref = ds.reference or {}

    def overlay(ax):
        if ref.get("type") == "polygon_window":
            p = ref["polygon_ilxl"]
            ax.plot(np.r_[p[:, 1], p[0, 1]], np.r_[p[:, 0], p[0, 0]], color=INK, lw=0.7)
        if ref.get("type") == "wells":
            for w in ref["wells"]:
                filled = w["expected"] in ("hc", "hc_shows")
                ax.plot(w["xl"], w["il"], "o", ms=3.5, mfc=HC_COLOR if filled else "white", mec=INK, mew=0.7)
                ax.annotate(w["name"], (w["xl"], w["il"]), xytext=(3, 2), textcoords="offset points", fontsize=5.5)
        if ref.get("type") == "well_logs":  # well paths in map view; HC-bearing voxels emphasised
            v = ref["voxels"]
            for wi in np.unique(ref["well"]):
                m = ref["well"] == wi
                ax.plot(ds.xls[v[m, 1]], ds.ils[v[m, 0]], color=INK, lw=0.6)
            hcm = ref["label"] == ref.get("hc_class", 2)
            ax.scatter(ds.xls[v[hcm, 1]], ds.ils[v[hcm, 0]], s=1.5, c="white", edgecolors=INK, linewidths=0.3,
                       zorder=5)
    overlay(ax0)
    panel_label(ax0, "(a)")
    for n, m in enumerate(fc.methods, start=1):
        ax = axes.ravel()[n]
        pr = fc.pred(key, m)
        if pr is None or sname not in pr["labels"]:
            ax.axis("off")
            continue
        rk = fc.rank_map(key, m)[pr["labels"][sname]]
        img, ext = _map(ctx, idx, rk.astype(float))
        ax.imshow(img, cmap=cluster_cmap(k), vmin=-0.5, vmax=k - 0.5, extent=ext, origin="lower", aspect="auto")
        overlay(ax)
        ax.set_title(METHOD_LABELS[m])
        _family_spine(ax, FAMILY_COLORS[fc.family(m)])
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes.ravel()[len(fc.methods) + 1:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Crossline")
    for ax in axes[:, 0]:
        ax.set_ylabel("Inline")
    _interior_ticks(axes[-1, 0])
    fig.tight_layout()
    _cluster_legend(fig, k)
    name = (f"FigA2_cluster_maps_{key}" if key in _appendix(fc.cfg) else
            f"Fig09{_LETTER.get(key, 'x')}_cluster_maps_{key}")
    fc.save(fig, name)
    if sname == "surface":
        where = "along the interpreted bright-spot surface (black outline = interpreted extent)"
    elif sname == "horizon":
        hm = fc.cfg["datasets"][key]["display"]["horizon_map"]
        where = (f"along the {hm['name']} horizon shifted {hm.get('offset_s', 0) * 1000:.0f} ms down (inside the "
                 "reservoir); black lines = well paths of the CPI wells, white dots = HC-bearing voxels")
    else:
        where = f"on the {int(sname.split('_')[1])} ms time slice (wells marked)"
    return name, f"Map view of clusters on {ds.label} {where}; seed 0, colours as in Fig. 8."


def fig_hc_maps(fc, key="f3"):
    if key not in fc.datasets:
        return None
    ctx = fc.get(key)
    ref = ctx.ds.reference or {}
    if ref.get("type") != "polygon_window" or "band" not in ctx.sets:
        return None
    from ..evaluation.metrics import hc_presence_map
    idx = ctx.sets["band"]
    ds = ctx.ds
    fig, axes = _grid_axes(len(fc.methods) + 1, h_per=1.75)
    ext = [ds.xls[0] - 0.5, ds.xls[-1] + 0.5, ds.ils[0] - 0.5, ds.ils[-1] + 0.5]
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([GRID, HC_COLOR])
    cm.set_bad(alpha=0)
    p = ref["polygon_ilxl"]

    def show(ax, pres, seen, title):
        img = np.where(seen, pres.astype(float), np.nan)
        step = ref.get("map_step", 2)
        ax.imshow(img[::step, ::step], cmap=cm, vmin=0, vmax=1, extent=ext, origin="lower", aspect="auto")
        ax.plot(np.r_[p[:, 1], p[0, 1]], np.r_[p[:, 0], p[0, 0]], color=INK, lw=0.7)
        ax.set_title(title)
    seen = np.zeros(ds.amp.shape[:2], bool)
    seen[idx[:, 0], idx[:, 1]] = True
    show(axes.ravel()[0], ref["mask2d"], seen, "Reference (interpreted)")
    panel_label(axes.ravel()[0], "(a)")
    for n, m in enumerate(fc.methods, start=1):
        ax = axes.ravel()[n]
        pr = fc.pred(key, m)
        if pr is None:
            ax.axis("off")
            continue
        hc = int(np.argmax(fc.rank_map(key, m)))
        pres, sn = hc_presence_map(idx, pr["labels"]["band"] == hc, ds.amp.shape[:2], ref.get("min_voxels", 2))
        f1 = _metric_mean(fc, key, m, "f1")
        sd = (fc.metrics[(fc.metrics.dataset == key) & (fc.metrics.method == m)]["f1"].std()
              if not fc.metrics.empty else np.nan)
        show(ax, pres, sn, METHOD_LABELS[m])
        _score_tag(ax, f"F1 {f1:.2f} ± {0 if np.isnan(sd) else sd:.2f}")
        _family_spine(ax, FAMILY_COLORS[fc.family(m)])
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes.ravel()[len(fc.methods) + 1:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Crossline")
    for ax in axes[:, 0]:
        ax.set_ylabel("Inline")
    _interior_ticks(axes[-1, 0])
    fig.tight_layout()
    h = [Patch(fc=HC_COLOR, label="HC candidate present in band"), Patch(fc=GRID, label="absent"),
         Line2D([], [], color=INK, lw=0.7, label="interpreted bright-spot outline")]
    _legends_below(fig, [_lg(handles=h, ncol=3), _lg(handles=_family_rule_handles(), ncol=2)])
    fc.save(fig, "Fig10_hc_detection_maps_f3")
    return "Fig10_hc_detection_maps_f3", ("F3 hydrocarbon-candidate detection maps: a trace is flagged when ≥ "
                                          f"{ref.get('min_voxels', 2)} voxels of the HC-candidate cluster fall inside "
                                          f"the ±{ref['half_window_s']*1000:.0f} ms band around the interpreted bright-spot "
                                          "time. F1 (mean ± s.d. over seeds) is computed against the interpreted outline.")


# =============================================================================== Fig 11 (Volve)
def fig_volve_strips(fc, key="volve"):
    if key not in fc.datasets:
        return None
    ds = fc.get(key).ds
    if ds.kind == "wells1d":
        return _volve_strips_synthetic(fc, key)
    if (ds.reference or {}).get("type") != "well_logs":
        return None
    from matplotlib.colors import ListedColormap
    from ..data.volve_real import reference_rows
    ctx = fc.get(key)
    ref = ds.reference
    idx = ctx.sets["wellpath"]
    rows = reference_rows(ref, idx)
    wid, md, truth = ref["well"][rows], ref["md"][rows], ref["label"][rows]
    wells = [(wi, w) for wi, w in enumerate(ref["wells"]) if np.any(wid == wi)]
    preds = {m: fc.pred(key, m) for m in fc.methods}
    hcs = {m: int(np.argmax(fc.rank_map(key, m))) for m in fc.methods if preds[m] is not None}
    ncols = min(6, len(wells))                             # few wells (small ROI): no empty columns
    nrows = int(np.ceil(len(wells) / ncols))
    width = COL2 * max(ncols, 3) / 6                       # same strip width as with six columns
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 2.75 * nrows + 0.5), squeeze=False)
    cm_cls = ListedColormap([CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2]])
    cm_bin = ListedColormap([GRID, HC_COLOR])
    for n, (ax, (wi, w)) in enumerate(zip(axes.ravel(), wells)):
        sel = np.nonzero(wid == wi)[0]
        sel = sel[np.argsort(md[sel])]
        nv = sel.size
        ax.imshow(truth[sel][:, None], cmap=cm_cls, vmin=0, vmax=2, aspect="auto",
                  extent=[-0.5, 0.5, nv - 0.5, -0.5], interpolation="nearest")
        for c, m in enumerate(fc.methods, start=1):
            if m not in hcs:
                continue
            b = (preds[m]["labels"]["wellpath"][sel] == hcs[m]).astype(float)
            ax.imshow(b[:, None], cmap=cm_bin, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                      extent=[c + 0.15 - 0.5, c + 0.5, nv - 0.5, -0.5])
        ax.set_xlim(-0.5, len(fc.methods) + 0.5)
        ax.set_ylim(nv - 0.5, -0.5)
        ax.set_xticks(range(len(fc.methods) + 1))
        last_row = n // ncols == nrows - 1 or n + ncols >= len(wells)
        ax.set_xticklabels((["CPI truth"] + [METHOD_LABELS[m] for m in fc.methods]) if last_row else [],
                           rotation=90, fontsize=5.0)
        yt = np.unique(np.linspace(0, nv - 1, 4).astype(int))
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{md[sel][p]:.0f}" for p in yt], fontsize=5.2)
        if n % ncols == 0:
            ax.set_ylabel("MD (m), voxels in path order", fontsize=6)
        ax.set_title(f"{w['name'].replace('15/9-', '')} · {nv} vox", fontsize=6)
        ax.tick_params(length=1.5, pad=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        panel_label(ax, f"({LETTERS[n]})")
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=6.3)   # smaller than the default title
    for ax in axes.ravel()[len(wells):]:
        ax.axis("off")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    h = [Patch(fc=CLASS_COLORS[0], label="CPI: non-reservoir"),
         Patch(fc=CLASS_COLORS[1], label="CPI: water-bearing reservoir"),
         Patch(fc=HC_COLOR, label="CPI: HC-bearing · methods: HC-candidate cluster"),
         Patch(fc=GRID, label="methods: other clusters")]
    _legends_below(fig, [_lg(handles=h, ncol=2 if ncols >= 4 else 1, fontsize=6)])
    fc.save(fig, "Fig11_volve_well_strips")
    return "Fig11_volve_well_strips", ("Volve well paths: CPI petrophysical class of each well-path voxel (left strip, "
                                       "voxels in measured-depth order) versus the HC-candidate cluster selected by "
                                       "the label-free DHI rule for each method (seed 0).")


def _volve_strips_synthetic(fc, key="volve"):
    ctx = fc.get(key)
    ds = ctx.ds
    panel = ctx.sets["panel"]
    tw = ds.meta["trace_well"]
    wells = ds.meta["wells"]
    preds = {m: fc.pred(key, m) for m in fc.methods}
    fig, axes = plt.subplots(1, len(wells), figsize=(COL2, 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    from matplotlib.colors import ListedColormap
    cm_cls = ListedColormap([CLASS_COLORS[0], CLASS_COLORS[1], CLASS_COLORS[2]])
    cm_bin = ListedColormap([GRID, HC_COLOR])
    for wi, (ax, w) in enumerate(zip(axes, wells)):
        sel = np.nonzero(tw[panel[:, 0]] == wi)[0]
        rows = panel[sel]
        order = np.argsort(rows[:, 2])
        rows, sel = rows[order], sel[order]
        t = ds.t[rows[:, 2]] * 1000
        truth = ds.labels[rows[:, 0], 0, rows[:, 2]]
        ext = [-0.5, 0.5, t[-1] + 2, t[0] - 2]
        ax.imshow(truth[:, None], cmap=cm_cls, vmin=0, vmax=2, aspect="auto", extent=ext)
        for n, m in enumerate(fc.methods, start=1):
            pr = preds[m]
            if pr is None:
                continue
            hc = int(np.argmax(fc.rank_map(key, m)))
            b = (pr["labels"]["panel"][sel] == hc).astype(float)
            ax.imshow(b[:, None], cmap=cm_bin, vmin=0, vmax=1, aspect="auto",
                      extent=[n + 0.15 - 0.5, n + 0.5, t[-1] + 2, t[0] - 2])
        ax.set_xlim(-0.5, len(fc.methods) + 0.5)
        ax.set_xticks(range(len(fc.methods) + 1))
        ax.set_xticklabels(["Truth"] + [METHOD_LABELS[m] for m in fc.methods], rotation=90, fontsize=5.3)
        for tl, m in zip(ax.get_xticklabels()[1:], fc.methods):
            tl.set_color(INK)
        ax.set_title(w["name"].replace("15/9-", ""), fontsize=7)
        if wi == 0:
            ax.set_ylabel("TWT (ms)")
        ax.spines["left"].set_visible(True)
        panel_label(ax, f"({LETTERS[wi]})")
    h = [Patch(fc=CLASS_COLORS[0], label="Truth: non-reservoir"),
         Patch(fc=CLASS_COLORS[1], label="Truth: water-bearing reservoir"),
         Patch(fc=HC_COLOR, label="Truth: HC-bearing · Methods: HC-candidate cluster"),
         Patch(fc=GRID, label="Methods: other clusters")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fc.save(fig, "Fig11_volve_well_strips")
    return "Fig11_volve_well_strips", ("Volve synthetic traces (one held-out noise realization per well): "
                                       "petrophysical truth (left strip) versus the HC-candidate cluster selected by "
                                       "the label-free DHI rule for each method.")


# =============================================================================== Fig 12 latent
def fig_embedding(fc):
    show = [m for m in ["kmeans", "pca_kmeans", "ae_kmeans", "cae_kmeans", "vae_gmm", "dec"] if m in fc.methods]
    keys = [k for k in ["f3", "volve", "penobscot"] if k in fc.datasets][:2]
    if not keys:
        return None
    method = fc.cfg["figures"].get("embedding", "tsne")
    npts = int(fc.cfg["figures"].get("embedding_points", 4000))
    fig, axes = plt.subplots(len(keys), len(show), figsize=(COL2, 1.35 * len(keys) + 0.6), squeeze=False)
    k = fc.pipe.k
    for r, key in enumerate(keys):
        ctx = fc.get(key)
        n_eval = len(ctx.sets["eval"])
        sel = np.random.default_rng(0).permutation(n_eval)[:min(npts, n_eval)]
        for c, m in enumerate(show):
            ax = axes[r, c]
            pr = fc.pred(key, m)
            if pr is None:
                ax.axis("off")
                continue
            Z = pr["z_eval"][sel]
            if method == "tsne" and Z.shape[1] > 2:
                from sklearn.manifold import TSNE
                E = TSNE(2, perplexity=30, init="pca", random_state=0, max_iter=750).fit_transform(Z)
            else:
                from sklearn.decomposition import PCA
                E = PCA(2, random_state=0).fit_transform(Z) if Z.shape[1] > 2 else Z
            if ctx.ds.kind == "wells1d":
                ii = ctx.sets["eval"][sel]
                cls = ctx.ds.labels[ii[:, 0], ii[:, 1], ii[:, 2]]
                for cc in (0, 1, 2):
                    mm = cls == cc
                    ax.scatter(E[mm, 0], E[mm, 1], s=1.2 if cc < 2 else 2.5, c=CLASS_COLORS[cc], lw=0,
                               zorder=2 if cc == 2 else 1)
            else:
                rk = fc.rank_map(key, m)[pr["labels"]["eval"][sel]]
                cols = np.array(cluster_colors(k))[rk]
                ax.scatter(E[:, 0], E[:, 1], s=1.0, c=cols, lw=0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
            _family_spine(ax, FAMILY_COLORS[fc.family(m)])
            if r == 0:
                ax.set_title(METHOD_LABELS[m] + ("\n(attribute space)" if m == "kmeans" else "\n(latent space)"
                                                 if fc.family(m) == "autoencoder" else "\n(PCA space)"), fontsize=6.3)
            if c == 0:
                ax.set_ylabel(ctx.ds.label.split(" (")[0] + ("\ncolour = true class" if ctx.ds.kind == "wells1d"
                                                            else "\ncolour = cluster"), fontsize=6.3)
            panel_label(ax, f"({LETTERS[r * len(show) + c]})")
    fig.tight_layout()
    fc.save(fig, "Fig12_latent_embeddings")
    names = " and ".join(fc.get(k).ds.label.split(" (")[0] for k in keys)
    if any(fc.get(k).ds.kind == "wells1d" for k in keys):
        colour = ("Top: coloured by cluster (DHI-ordered; orange = HC candidate). Bottom (Volve synthetic): coloured "
                  "by petrophysical class (grey non-reservoir, blue water-bearing, orange HC-bearing).")
    else:
        colour = "Coloured by cluster (DHI-ordered as in Fig. 8; orange = HC candidate)."
    return "Fig12_latent_embeddings", (f"{'t-SNE' if method == 'tsne' else 'PCA'} projections of the representation "
                                       f"each method clusters ({names}, evaluation voxels). {colour}")


# =============================================================================== Fig 13 summary
def _dot_panel(ax, fc, df, col, title, marker_by_dataset=None, xlim=None):
    y = np.arange(len(fc.methods))[::-1].astype(float)
    y[[i for i, m in enumerate(fc.methods) if fc.family(m) != "conventional"]] -= 0.6
    ypos = dict(zip(fc.methods, y))
    if marker_by_dataset:
        offs = np.linspace(-0.22, 0.22, len(marker_by_dataset))
        for (key, mk), off in zip(marker_by_dataset.items(), offs):
            d = df[df.dataset == key]
            for m in fc.methods:
                v = d[d.method == m][col].dropna()
                if v.empty:
                    continue
                col_ = FAMILY_COLORS[fc.family(m)]
                ax.errorbar(v.mean(), ypos[m] + off, xerr=v.std() if len(v) > 1 else None, fmt=mk, ms=3.5,
                            mfc=col_, mec="white", mew=0.5, ecolor=col_, elinewidth=0.8, capsize=0)
    else:
        for m in fc.methods:
            v = df[df.method == m][col].dropna()
            if v.empty:
                continue
            col_ = FAMILY_COLORS[fc.family(m)]
            ax.errorbar(v.mean(), ypos[m], xerr=v.std() if len(v) > 1 else None, fmt="o", ms=4,
                        mfc=col_, mec="white", mew=0.6, ecolor=col_, elinewidth=0.9, capsize=0)
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([METHOD_LABELS[m] for m in fc.methods])
    ax.grid(True, axis="x")
    ax.set_title(title, fontsize=6.6)
    if xlim:
        ax.set_xlim(*xlim)
    ax.tick_params(axis="y", length=0)


def fig_summary(fc):
    df = fc.metrics
    if df.empty:
        return None
    panels = []
    if "f3" in fc.datasets and "f1" in df:
        panels.append((df[df.dataset == "f3"], "f1", "F3\nmap F1", None, (0, 1)))
    if "volve" in fc.datasets and "ari" in df:
        panels.append((df[df.dataset == "volve"], "ari", "Volve\nARI", None, None))
        panels.append((df[df.dataset == "volve"], "oracle_f1", "Volve\noracle HC F1", None, (0, 1)))
    if "penobscot" in fc.datasets and "well_contrast" in df:
        panels.append((df[df.dataset == "penobscot"], "well_contrast", "Penobscot\nL-30 − B-41", None, None))
    mk = {k: s for k, s in zip(fc.datasets, ["o", "s", "^"])}
    panels.append((df, "silhouette", "All data\nsilhouette", mk, None))
    panels.append((df, "stability_ari_mean", "All data\nstability ARI", mk, (0, 1.02)))
    fig, axes = plt.subplots(1, len(panels), figsize=(COL2, 2.9 + 0.12 * max(0, len(fc.methods) - 10)),
                             sharey=True)
    axes = np.atleast_1d(axes)
    base = volve_f1_baseline(fc.pipe.out)
    for n, (ax, (d, col, ttl, mbd, xl)) in enumerate(zip(axes, panels)):
        _dot_panel(ax, fc, d, col, ttl, mbd, xl)
        if xl is None:                                     # free limits: no tick label at the panel edge
            _interior_ticks(ax, nbins=4)
        if col == "oracle_f1" and base is not None:
            ax.axvline(base, color=MUTED, ls="--", lw=0.8, zorder=0)
        if col == "well_contrast":
            ax.axvline(0, color=MUTED, lw=0.7)
        panel_label(ax, f"({LETTERS[n]})", x=0.0)
    h = [Line2D([], [], marker="o", ls="", mfc=FAMILY_COLORS[f], mec="white", ms=5, label=FAMILY_LABELS[f])
         for f in FAMILY_COLORS]
    h += [Line2D([], [], marker=s, ls="", mfc=MUTED, mec="white", ms=4.5, label=fc.get(k).ds.label.split(" (")[0])
          for k, s in mk.items()]
    fig.tight_layout(w_pad=1.6)                            # room between the x tick labels of adjacent panels
    _legends_below(fig, [_lg(handles=h, ncol=len(h))])
    fc.save(fig, "Fig13_performance_summary")
    return "Fig13_performance_summary", ("Performance summary (mean ± s.d. over seeds): (a) F3 map-level F1 of the "
                                         "label-free DHI rule; (b) Volve ARI against the CPI petrophysical classes of "
                                         "the well-path voxels; (c) Volve "
                                         "oracle HC F1; (d) Penobscot HC-candidate fraction at L-30 minus B-41; "
                                         "(e) silhouette in the common attribute space; (f) run-to-run stability (ARI). "
                                         + ("Dashed line in (c): F1 of labelling every Volve well-path voxel HC "
                                            f"(prevalence baseline, {base:.2f}). " if base is not None else "") +
                                         "Colour = method family; marker shape = dataset in (e)–(f).")


# =============================================================================== Fig 14 noise
NOISE_PANELS = {"f3": [("f1", "Map F1 (DHI rule)"), ("oracle_f1", "Oracle map F1"), ("mcc", "MCC (DHI rule)"),
                        ("silhouette", "Silhouette")],
                "volve": [("ari", "ARI"), ("nmi", "NMI"), ("oracle_f1", "Oracle HC F1"), ("f1", "HC F1 (DHI rule)")]}


def fig_noise(fc):
    p = fc.pipe.out / "metrics" / "noise_sweep.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df["base"] = (df["base_dataset"].fillna(df["dataset"].str.split("_snr").str[0]) if "base_dataset" in df
                  else df["dataset"].str.split("_snr").str[0])
    synthetic = fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic"
    bases = [b for b in ("f3", "volve") if b in set(df.base)]
    if not bases:
        return None
    ncol = 4
    fig, axes = plt.subplots(len(bases), ncol, figsize=(COL2, 2.05 * len(bases) + 0.45), sharex=True,
                             squeeze=False)
    n = 0
    to_label = []  # (ax, items, obstacles): placed after the final layout
    has_baseline = False
    for r, base in enumerate(bases):
        d = df[df.base == base]
        agg = d.groupby(["method", "snr_db"]).mean(numeric_only=True).reset_index()
        panels = [c for c in NOISE_PANELS[base] if c[0] in agg and agg[c[0]].notna().any()][:ncol]
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(panels):
                ax.axis("off")
                continue
            col, lab = panels[c]
            obstacles = []
            low = agg[agg.snr_db == agg.snr_db.min()].dropna(subset=[col])
            best = low.loc[low[col].idxmax()] if len(low) else None
            for m, g in agg.groupby("method"):
                g = g.sort_values("snr_db")
                hi = best is not None and m == best.method  # the labelled method's curve is drawn stronger
                ax.plot(g.snr_db, g[col], color=FAMILY_COLORS[fc.family(m)], lw=1.1 if hi else 0.7,
                        alpha=0.95 if hi else 0.45, zorder=3 if hi else 2)
                obstacles.append(_curve_obstacles(g.snr_db, g[col], log=False))
            fam = agg.assign(fam=agg.method.map(fc.family))
            for f, g in fam.groupby("fam"):
                med = g.groupby("snr_db")[col].median()
                ax.plot(med.index, med.values, color=FAMILY_COLORS[f], lw=2, marker="o", ms=3)
                obstacles.append(_curve_obstacles(med.index, med.values, log=False))
            if base == "volve" and col == "oracle_f1" and not synthetic and volve_f1_baseline(fc.pipe.out):
                yb = volve_f1_baseline(fc.pipe.out)
                ax.axhline(yb, color=MUTED, ls="--", lw=0.8, zorder=0)
                obstacles.append(np.c_[np.linspace(agg.snr_db.min(), agg.snr_db.max(), 200), np.full(200, yb)])
                has_baseline = True
            if best is not None:
                to_label.append((ax, [(best.snr_db, best[col], METHOD_LABELS.get(best.method, best.method))],
                                 obstacles))
            ax.set_title(f"{_DSN.get(base, base)} · {lab}", fontsize=6.6)
            if r == len(bases) - 1:
                ax.set_xlabel("SNR (dB)" if (synthetic and base == "volve") else "SNR of added noise (dB)")
            ax.grid(True, axis="y")
            panel_label(ax, f"({LETTERS[n]})")
            n += 1
    h = [Line2D([], [], color=FAMILY_COLORS[f], lw=2, marker="o", ms=3, label=f"{FAMILY_LABELS[f]} (median)")
         for f in FAMILY_COLORS] + [Line2D([], [], color=FAMILY_COLORS["conventional"], lw=0.7, alpha=0.45,
                                           label="individual methods (thin)")]
    if has_baseline:
        h.append(Line2D([], [], color=MUTED, ls="--", lw=0.8, label="Volve all-HC baseline"))
    axes[0, 0].invert_xaxis()  # x is shared by all panels: invert once so that noise increases to the right
    fig.legend(handles=h, loc="lower center", ncol=len(h),
               bbox_to_anchor=(0.5, -0.04 if len(bases) > 1 else -0.08))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ax, items, obstacles in to_label:
        place_point_labels(ax, items, obstacles, fontsize=5.5, offsets=FAR_LABEL_OFFSETS, box=True)
    fc.save(fig, "Fig14_noise_robustness")
    parts = []
    if "f3" in bases:
        parts.append("F3: map-level detection of the interpreted bright spot")
    if "volve" in bases:
        parts.append("Volve synthetic data" if synthetic else
                     "Volve: metrics against the CPI well-path labels (dashed line = F1 of labelling every "
                     "well-path voxel HC)")
    return "Fig14_noise_robustness", ("Robustness to noise: random noise with the mean amplitude spectrum of each "
                                      "dataset added at a prescribed SNR (signal RMS / noise RMS in the analysis "
                                      "window; one noise realisation scaled per level), all methods refitted, mean "
                                      "over seeds. " + "; ".join(parts) + ". Noise increases to the right; the best "
                                      "method at the lowest SNR is labelled and its curve drawn stronger.")


# =============================================================================== Fig 15 CD
def _cd_axis(ax, res, title, fc):
    ranks = res["avg_ranks"]
    if not ranks:
        ax.axis("off")
        return
    k = len(ranks)
    order = sorted(ranks.items(), key=lambda kv: kv[1])
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.hlines(0.78, 1, k, color=INK2, lw=0.8)
    for r in range(1, k + 1):
        ax.vlines(r, 0.78, 0.82, color=INK2, lw=0.6)
        ax.text(r, 0.85, str(r), ha="center", fontsize=6, color=INK2)
    cd = res["cd"]
    ax.hlines(0.95, 1, 1 + cd, color=INK, lw=1.4)
    ax.text(1 + cd / 2, 0.97, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6)
    half = int(np.ceil(k / 2))
    for i, (m, rnk) in enumerate(order):
        left = i < half
        yy = 0.68 - 0.105 * (i if left else (k - 1 - i))
        xt = 0.6 if left else k + 0.4
        ax.plot([rnk, rnk, xt], [0.78, yy, yy], color=MUTED, lw=0.6)
        ax.plot(rnk, 0.78, "o", ms=3, color=FAMILY_COLORS[fc.family(m)])
        ax.text(xt + (-0.05 if left else 0.05), yy, f"{METHOD_LABELS[m]} ({rnk:.1f})", ha="right" if left else "left",
                va="center", fontsize=5.8)
    # cliques (not significantly different)
    vals = [v for _, v in order]
    cl, y0 = [], 0.73
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n, (a, b) in enumerate(cl):
        ax.hlines(y0 - 0.025 * n, vals[a] - 0.05, vals[b] + 0.05, color=INK, lw=1.6)
    ax.set_ylim(0.68 - 0.105 * (half - 1) - 0.06, 1.0)    # no empty band under the lowest method label
    ax.set_title(f"{title}\nFriedman χ² = {res['statistic']:.1f}, p = {res['p_value']:.2g}, "
                 f"N = {res['n_blocks']} blocks", fontsize=6.5)


def fig_cd(fc):
    from ..evaluation.stats import friedman_nemenyi
    df = fc.metrics
    if df.empty:
        return None
    excl = set(fc.cfg.get("evaluation", {}).get("ranking_exclude", []))
    df = df[~df.method.isin(excl)]
    tests = [("silhouette", df, "Silhouette (attribute space), all datasets")]
    det = []
    if "f1" in df:
        det.append(df[df.dataset == "f3"].assign(score=df[df.dataset == "f3"]["f1"]))
    if "oracle_f1" in df and "volve" in fc.datasets:
        v = df[df.dataset == "volve"]
        det.append(v.assign(score=v["oracle_f1"]))
    if det:
        tests.append(("score", pd.concat(det), "HC detection (F3 map F1, Volve oracle F1)"))
    if "own_silhouette" in df:
        tests.append(("own_silhouette", df, "Silhouette (own representation), all datasets"))
    fig, axes = plt.subplots(len(tests), 1, figsize=(COL2, 1.55 * len(tests)))
    axes = np.atleast_1d(axes)
    out = {}
    for n, (ax, (col, d, ttl)) in enumerate(zip(axes, tests)):
        res = friedman_nemenyi(d.dropna(subset=[col]), ["dataset", "seed"], "method", col, True)
        _cd_axis(ax, res, ttl, fc)
        panel_label(ax, f"({LETTERS[n]})", x=0.02, y=0.92)
        out[ttl] = {k: v for k, v in res.items() if k != "wide"}
    fig.tight_layout(h_pad=1.2)
    _legends_below(fig, [_lg(handles=[Line2D([], [], marker="o", ls="", ms=4, color=FAMILY_COLORS[f],
                                              label=FAMILY_LABELS[f]) for f in FAMILY_COLORS] +
                              [Line2D([], [], color=INK, lw=1.6, label="not significantly different (Nemenyi)")],
                              ncol=3)])
    fc.save(fig, "Fig15_critical_difference")
    return "Fig15_critical_difference", (
        "Critical-difference diagrams pooled over datasets (supplementary; Friedman test with Nemenyi post-hoc, "
        "α = 0.05; blocks = dataset × seed, which treats repeated runs on one survey as replicates). Lower average "
        "rank is better; methods joined by a black bar are not significantly different. Dot colour = family." +
        (f" {', '.join(METHOD_LABELS.get(m, m) for m in sorted(excl))} left out (degenerate partitions)."
         if excl else ""))


# =============================================================================== Fig 16 runtime
def fig_runtime(fc):
    df = fc.metrics
    if df.empty:
        return None
    targets = [(k, c, lab) for k, c, lab in [("f3", "f1", "F3 map F1"), ("volve", "oracle_f1", "Volve oracle HC F1")]
               if k in fc.datasets and c in df]
    if not targets:
        return None
    fig, axes = plt.subplots(1, len(targets), figsize=(COL2, 2.5))
    axes = np.atleast_1d(axes)
    vbase = volve_f1_baseline(fc.pipe.out)
    labels = []
    for n, (ax, (key, col, lab)) in enumerate(zip(axes, targets)):
        d = df[df.dataset == key].groupby("method").mean(numeric_only=True)
        ms = [m for m in fc.methods if m in d.index]
        xs, ys = d.loc[ms, "fit_time_s"].to_numpy(), d.loc[ms, col].to_numpy()
        for m, x, y in zip(ms, xs, ys):
            ax.plot(x, y, "o", ms=5, mfc=FAMILY_COLORS[fc.family(m)], mec="white", mew=0.8, zorder=4)
        base = vbase if (col == "oracle_f1" and key == "volve") else None
        ax.set_xscale("log")
        ax.margins(x=0.12, y=0.12)
        ax.set_xlabel("Fit time (s, log scale)")
        ax.set_ylabel(lab)
        if base is not None:
            ax.axhline(base, color=MUTED, ls="--", lw=0.8, zorder=0)
        ax.grid(True)
        ax.set_title(fc.get(key).ds.label)
        panel_label(ax, f"({LETTERS[n]})")
        # labels are placed after the layout (display coordinates): they avoid every point and the baseline
        obstacles = [np.array([[x, y]]) for x, y in zip(xs, ys)]
        if base is not None:
            obstacles.append(np.c_[np.geomspace(xs.min() / 3, xs.max() * 3, 300), np.full(300, base)])
        order = np.argsort(-ys)
        labels.append((ax, [(xs[i], ys[i], METHOD_LABELS[ms[i]]) for i in order], obstacles))
    h = [Line2D([], [], marker="o", ls="", mfc=FAMILY_COLORS[f], mec="white", ms=5, label=FAMILY_LABELS[f])
         for f in FAMILY_COLORS]
    if "volve" in [t[0] for t in targets] and vbase is not None:
        h.append(Line2D([], [], color=MUTED, ls="--", lw=0.8, label="all-HC baseline (Volve)"))
    fig.tight_layout(w_pad=1.5)
    for ax, items, obstacles in labels:
        place_point_labels(ax, items, obstacles, fontsize=5.6)
    _legends_below(fig, [_lg(handles=h, ncol=len(h))])
    fc.save(fig, "Fig16_runtime_tradeoff")
    return "Fig16_runtime_tradeoff", ("Accuracy–cost trade-off: mean fit time on the training voxels (CPU) versus "
                                      "detection score (mean over seeds)." +
                                      (f" Dashed line (Volve): all-HC prevalence baseline F1 = {vbase:.2f}."
                                       if vbase is not None and "volve" in fc.datasets else ""))


# =============================================================================== Fig 17 ablation
def fig_ablation(fc):
    p = fc.pipe.out / "metrics" / "ablation_long.csv"
    if not p.exists():
        return None
    from ..ablation import REP_LABELS, existing_method
    from ..reporting.tables import ABL_SPECS, ablation_matrix
    df = pd.read_csv(p)
    specs = [s for s in ABL_SPECS if ablation_matrix(df, s[0], s[1])[0] is not None]
    if not specs:
        return None
    base = None if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else         volve_f1_baseline(fc.pipe.out)
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 4.9), squeeze=False)
    for n, (ax, (key, col, lab, _)) in enumerate(zip(axes.ravel(), specs)):
        mu, _sd = ablation_matrix(df, key, col)
        v = mu.to_numpy(float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        im = ax.imshow(v, cmap=seq_cmap(), vmin=lo, vmax=hi if hi > lo else lo + 1e-6, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                t = (v[i, j] - lo) / max(hi - lo, 1e-9)
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                        color="white" if t > 0.6 else INK, fontweight="bold" if np.isclose(v[i, j], hi) else None)
                if existing_method(mu.index[i], mu.columns[j]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
        ax.set_xticks(range(v.shape[1]))
        ax.set_xticklabels([METHOD_LABELS.get(a, a) for a in mu.columns], fontsize=6)
        ax.set_yticks(range(v.shape[0]))
        ax.set_yticklabels([REP_LABELS[r].replace(" (8-D)", "").replace(" (11-D)", "") for r in mu.index], fontsize=6)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ttl = (lab[0].upper() + lab[1:]).replace(", mean over datasets", ", dataset mean") \
            .replace("Silhouette in the common attribute space", "Silhouette (attribute space)") \
            .replace("Stability (ARI across seeds)", "Stability (ARI across seeds)")
        ax.set_title(ttl, fontsize=6.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=5.5)
        if key == "volve" and col == "oracle_f1" and base is not None:
            for i in range(v.shape[0]):
                for j in range(v.shape[1]):
                    if v[i, j] > base:
                        ax.text(j + 0.42, i - 0.40, "▲", ha="right", va="top", fontsize=4.6, color=HC_COLOR)
            if lo <= base <= hi:
                cb.ax.axhline(base, color=HC_COLOR, ls="-", lw=1.6)
            ax.set_title(f"{ttl} (▲ > baseline {base:.2f})", fontsize=6.8)
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes.ravel()[len(specs):]:
        ax.axis("off")
    fig.tight_layout()
    fc.save(fig, "Fig17_ablation_representation_algorithm")
    return "Fig17_ablation_representation_algorithm", (
        "Representation × clustering-algorithm ablation (mean over seeds; (c)–(d) averaged over datasets). Rows: the "
        "representation that is clustered (standardised attributes, PCA scores, AE/CAE/VAE latent codes of the trained "
        "main-comparison models); columns: the clustering algorithm. Framed cells are methods of the main comparison; "
        "the best value per panel is bold." +
        (f" In (b) triangles mark the cells above the all-HC prevalence baseline (F1 = {base:.2f}, orange line on the "
         "colour bar); the other cells score no better than labelling every voxel HC." if base is not None else ""))


# =============================================================================== driver
# =============================================================================== Fig 18 latent sensitivity
LATENT_MARKERS = {"ae_kmeans": "o", "cae_kmeans": "s", "vae_gmm": "^"}
LATENT_SHORT = {"ae_kmeans": "AE", "cae_kmeans": "CAE", "vae_gmm": "VAE"}
LATENT_SHADES = {"ae_kmeans": "#eb6834", "cae_kmeans": "#b54a1d", "vae_gmm": "#f2a07c"}


def fig_latent(fc):
    p = fc.pipe.out / "metrics" / "latent_sensitivity.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    synthetic = fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic"
    base = None if synthetic else volve_f1_baseline(fc.pipe.out)
    panels = [("f3", "f1", "F3 map F1 (label-free DHI rule)"),
              ("volve", "oracle_f1", "Volve oracle HC F1"),
              (None, "stability_ari_mean", "Stability (ARI across seeds), dataset mean"),
              ("f3", "best_val_loss", "F3 best validation loss (AE/CAE: MSE; VAE: MSE + β·KL)")]
    panels = [s for s in panels if s[1] in df and df[s[1]].notna().any()
              and (s[0] is None or s[0] in set(df.dataset))]
    if not panels:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 4.4), squeeze=False)
    dims = sorted(df.latent_dim.unique())
    for n, (ax, (key, col, lab)) in enumerate(zip(axes.ravel(), panels)):
        d = df if key is None else df[df.dataset == key]
        algs = ["own", "agglomerative"] if col != "best_val_loss" else ["own"]
        series = [(m, a) for m in LATENT_SHORT if m in set(d.method) for a in algs]
        dodge = dict(zip(series, np.linspace(-0.13, 0.13, len(series))))   # log2 units: error bars side by side
        for m in [m for m in LATENT_SHORT if m in set(d.method)]:
            dm = d[d.method == m]
            own = dm.algorithm.iloc[0] if len(dm) else None
            for a in algs:
                alg = own if a == "own" else a
                g = dm[dm.algorithm == alg]
                if col == "best_val_loss":
                    g = g.drop_duplicates(["latent_dim", "seed"])
                if g.empty or g[col].isna().all():
                    continue
                if key is None:  # mean of per-dataset means
                    s = g.groupby(["dataset", "latent_dim"])[col].mean().groupby("latent_dim")
                    mu, sd = s.mean(), s.std()
                else:
                    mu, sd = g.groupby("latent_dim")[col].mean(), g.groupby("latent_dim")[col].std()
                ax.errorbar(mu.index * 2 ** dodge[(m, a)], mu.values, yerr=sd.reindex(mu.index).fillna(0).values,
                            color=LATENT_SHADES[m], marker=LATENT_MARKERS[m], ms=3.5, lw=1.1, capsize=1.5,
                            elinewidth=0.7, ls="-" if a == "own" else "--",
                            label=f"{LATENT_SHORT[m]} + {METHOD_LABELS.get(alg, alg)}")
        if key == "volve" and col == "oracle_f1" and base is not None:
            ax.axhline(base, color=MUTED, ls=":", lw=0.9, zorder=0)   # labelled in the legend
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(int(x)) for x in dims])
        ax.set_xlabel("Latent dimension")
        ax.set_title(lab, fontsize=6.8)
        ax.grid(True)
        panel_label(ax, f"({LETTERS[n]})")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    h, lbl = axes.ravel()[0].get_legend_handles_labels()
    for hh, ll in zip(h, lbl):
        hh.set_label(ll)
    own = [hh for hh in h if "Ward-HC" not in hh.get_label()]       # row 1: own head, row 2: Ward-HC
    ward = [hh for hh in h if "Ward-HC" in hh.get_label()]
    extra = ([Line2D([], [], color=MUTED, ls=":", lw=0.9, label="all-HC baseline (Volve)")]
             if base is not None and any(p[0] == "volve" for p in panels) else [])
    fig.tight_layout()
    _legends_below(fig, [_lg(handles=own + extra + ward, ncol=len(own) + len(extra), fontsize=6)])
    fc.save(fig, "Fig18_latent_sensitivity")
    return "Fig18_latent_sensitivity", (
        "Latent-dimension sensitivity of the autoencoder methods (mean ± s.d. over seeds; models trained to "
        "convergence). Solid: the method's own clustering head (K-Means for AE/CAE, GMM for VAE); dashed: the same "
        "latent code clustered with Ward-HC. The main comparison uses latent dimension "
        f"{int(fc.cfg['methods']['ae_kmeans'].get('latent_dim', 8))}." +
        (f" Dotted line in (b): all-HC prevalence baseline (F1 = {base:.2f})." if base is not None else ""))


# =============================================================================== attribute autoencoder, DHI baseline, cross-k
ATTR_REP_COLORS = {"attributes": FAMILY_COLORS["conventional"], "pca_attr": BLUE[250], "ae_attr": "#eb6834",
                   "window": "#b54a1d"}


def fig_attribute_ae(fc):
    p = fc.pipe.out / "metrics" / "attribute_ae.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    ab_p = fc.pipe.out / "metrics" / "ablation_long.csv"
    ab = pd.read_csv(ab_p) if ab_p.exists() else pd.DataFrame()
    base = None if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else \
        volve_f1_baseline(fc.pipe.out)
    panels = [(k, c, lab) for k, c, lab in (("f3", "f1", "F3 map F1 (label-free DHI rule)"),
                                            ("volve", "oracle_f1", "Volve oracle HC F1"))
              if k in set(df.dataset) and c in df and df[df.dataset == k][c].notna().any()]
    if not panels:
        return None
    algs = [a for a in ("kmeans", "gmm", "agglomerative", "fcm", "som") if a in set(df.algorithm)]
    dims = sorted(int(d) for d in df[df.representation != "attributes"].latent_dim.unique())
    n_attr = int(df[df.representation == "attributes"].latent_dim.max()) if (df.representation == "attributes").any() \
        else 11
    bars = [("attributes", n_attr, f"Attributes ({n_attr}-D)")]
    bars += [("pca_attr", d, f"PCA of attributes ({d}-D)") for d in dims]
    bars += [("ae_attr", d, f"AE on attributes ({d}-D)") for d in dims]
    if not ab.empty:
        bars.append(("window", 8, "AE on waveform windows (8-D, main)"))
    shades = {("pca_attr", d): c for d, c in zip(dims, [BLUE[150], BLUE[250], BLUE[350], BLUE[450]])}
    shades.update({("ae_attr", d): c for d, c in zip(dims, ["#f6c3a8", "#f2a07c", "#eb6834", "#b54a1d"])})
    fig, axes = plt.subplots(1, len(panels), figsize=(COL2, 2.7), squeeze=False)
    w = 0.85 / len(bars)
    for n, (ax, (key, col, lab)) in enumerate(zip(axes.ravel(), panels)):
        for i, (rep, dim, blab) in enumerate(bars):
            mus, sds = [], []
            for a in algs:
                if rep == "window":
                    x = ab[(ab.dataset == key) & (ab.representation == "ae") & (ab.algorithm == a)][col] \
                        if col in ab else pd.Series(dtype=float)
                else:
                    x = df[(df.dataset == key) & (df.representation == rep) & (df.latent_dim == dim)
                           & (df.algorithm == a)][col]
                mus.append(x.mean() if len(x) else np.nan)
                sds.append(x.std() if len(x) > 1 else 0.0)
            color = shades.get((rep, dim), ATTR_REP_COLORS.get(rep, MUTED))
            xpos = np.arange(len(algs)) - 0.425 + (i + 0.5) * w
            mu_, sd_ = np.asarray(mus, float), np.nan_to_num(np.asarray(sds, float))
            yerr = np.vstack([np.minimum(sd_, np.clip(mu_, 0, None)),        # ±1 s.d., clipped to F1 ∈ [0, 1]
                              np.minimum(sd_, np.clip(1 - mu_, 0, None))])
            ax.bar(xpos, mus, w * 0.92, yerr=yerr, color=color, ec="white", lw=0.3, label=blab,
                   hatch="////" if rep == "window" else None, error_kw={"lw": 0.5, "capsize": 1.2})
        if key == "volve" and base is not None:
            ax.axhline(base, color=MUTED, ls=":", lw=0.9, zorder=0)  # labelled in the legend (bars fill the panel)
        ax.set_xticks(range(len(algs)))
        ax.set_xticklabels([METHOD_LABELS.get(a, a) for a in algs])
        ax.set_ylabel(lab.split(" (")[0])
        ax.set_title(lab, fontsize=6.8)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        panel_label(ax, f"({LETTERS[n]})")
    h, lbl = axes.ravel()[0].get_legend_handles_labels()
    if base is not None and any(p[0] == "volve" for p in panels):
        h.append(Line2D([], [], color=MUTED, ls=":", lw=0.9))
        lbl.append("All-HC baseline (Volve)")
    for hh, ll in zip(h, lbl):
        hh.set_label(ll)
    fig.tight_layout()
    _legends_below(fig, [_lg(handles=h, ncol=4, fontsize=5.8)])   # row 1: attributes / PCA, row 2: AE
    fc.save(fig, "Fig19_attribute_autoencoder")
    return "Fig19_attribute_autoencoder", (
        "Same input, different representation: the 11-D attribute vector clustered directly (blue), after PCA to "
        f"{'/'.join(str(d) for d in dims)} dimensions (light blue) and after an autoencoder trained on the same "
        "attribute vectors (orange shades), each with the same clustering algorithms (mean ± s.d. over seeds, "
        "error bars clipped to the valid range of F1). "
        "Hatched: the waveform-window AE of the main comparison clustered with the same algorithms (ablation)." +
        (f" Dotted line in (b): all-HC prevalence baseline (F1 = {base:.2f})." if base is not None and
         any(p[0] == "volve" for p in panels) else ""))


DHI_SCORE_STYLE = {"dhi": ("#0b0b0b", "-"), "envelope": (BLUE[450], "--"), "sweetness": (BLUE[250], ":")}


LABEL_OFFSETS = [(9, 7), (9, -7), (-9, 7), (-9, -7), (16, 17), (-16, 17), (16, -17), (-16, -17),
                 (26, 4), (-26, 4), (26, -4), (-26, -4)]


FAR_LABEL_OFFSETS = LABEL_OFFSETS + [(dx, dy) for dx in (-30, -50, -70) for dy in (-34, -22, -10, 10, 22, 34)]


def place_point_labels(ax, items, obstacles, fontsize=5.0, color=None, offsets=None, box=False):
    """Label points with short leader lines, each at the candidate offset that hides the fewest obstacles.

    items: [(x, y, text)] in data coordinates, placed in the given order; obstacles: list of (n, 2) arrays in data
    coordinates, one per object a label should not cover (a densely sampled curve, a marker, a reference line);
    each object counts once, however many of its samples a label covers. offsets: candidate offsets in points
    (default LABEL_OFFSETS); box: light background behind the text, for panels where no free spot exists. Call
    after the final layout (tight_layout), because the search works in display coordinates."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    obs = [ax.transData.transform(np.asarray(o, float).reshape(-1, 2)) for o in obstacles]
    box_ax = ax.get_window_extent(renderer)
    bbox = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85} if box else None
    taken = []
    for x, y, text in items:
        best = None
        for dx, dy in offsets or LABEL_OFFSETS:
            a = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize,
                            color=color or INK2, ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top",
                            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.4, "shrinkA": 0.5, "shrinkB": 2.5},
                            bbox=bbox, annotation_clip=False, zorder=8)
            a.update_positions(renderer)  # text box only: Annotation.get_window_extent also spans the leader line
            bb = Text.get_window_extent(a, renderer).expanded(1.08, 1.25)
            hits = sum(bool(np.any((o[:, 0] >= bb.x0) & (o[:, 0] <= bb.x1) & (o[:, 1] >= bb.y0)
                                   & (o[:, 1] <= bb.y1))) for o in obs)
            clash = sum(bb.overlaps(t) for t in taken)
            outside = not (box_ax.x0 <= bb.x0 and bb.x1 <= box_ax.x1 and box_ax.y0 <= bb.y0 and bb.y1 <= box_ax.y1)
            score = hits + 50 * clash + 100 * outside + 0.01 * np.hypot(dx, dy)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, a, bb)
            else:
                a.remove()
        taken.append(best[2])


def _curve_obstacles(x, y, n=400, log=True):
    """Dense samples along a polyline (log-x interpolation) so labels also avoid the segments between points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) if log else True)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return np.c_[x, y]
    o = np.argsort(x)
    x, y = x[o], y[o]
    u = np.log10(x) if log else x
    t = np.linspace(u[0], u[-1], n)
    return np.c_[10 ** t if log else t, np.interp(t, u, y)]


def fig_dhi_baseline(fc):
    p = fc.pipe.out / "metrics" / "dhi_baseline_curve.csv"
    q = fc.pipe.out / "metrics" / "dhi_baseline.csv"
    if not (p.exists() and q.exists()):
        return None
    from ..dhi_baseline import RULE_LABELS, SCORE_LABELS
    cv, rules = pd.read_csv(p), pd.read_csv(q)
    met = fc.metrics
    base = None if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else \
        volve_f1_baseline(fc.pipe.out)
    panels = [(k, lab) for k, lab in (("f3", "F3 map F1 vs flagged volume"), ("volve", "Volve well-path F1 vs "
                                                                                    "flagged volume"))
              if k in set(cv.dataset) and "f1" in cv and cv[cv.dataset == k].f1.notna().any()]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(COL2, 2.9), squeeze=False)
    marks = {"top_1_over_k": "v", "mean_plus_1sd": "D", "mean_plus_2sd": "P", "otsu": "X", "matched": "*"}
    to_label = []  # (ax, [(x, y, text)], obstacles): placed after the final layout
    for n, (ax, (key, lab)) in enumerate(zip(axes.ravel(), panels)):
        d = cv[cv.dataset == key]
        obstacles = []
        for sc, g in d.groupby("score"):
            col, ls = DHI_SCORE_STYLE.get(sc, (MUTED, "-"))
            g = g.sort_values("hc_volume_frac")
            name = "DHI score" if sc == "dhi" else SCORE_LABELS.get(sc, sc).lower()
            ax.plot(100 * g.hc_volume_frac, g.f1, color=col, ls=ls, lw=1.0, label=f"Threshold on {name}")
            obstacles.append(_curve_obstacles(100 * g.hc_volume_frac, g.f1))
        r = rules[(rules.dataset == key) & (rules.score == "dhi") & (rules.rule.isin(list(marks)))]
        for rule, g in r.groupby("rule"):
            rl = RULE_LABELS[rule]
            ax.scatter(100 * g.hc_volume_frac.mean(), g.f1.mean(), marker=marks[rule], s=22, color="#0b0b0b",
                       zorder=5, label=f"DHI: {rl[0].lower() + rl[1:]}")
            obstacles.append([[100 * g.hc_volume_frac.mean(), g.f1.mean()]])
        xmin = 0.3
        if not met.empty and "hc_volume_frac" in met:
            mm = met[met.dataset == key].groupby("method")[["hc_volume_frac", "f1"]].mean().dropna()
            fam_of = {m: (fc.family(m) if m in fc.cfg["methods"] else "conventional") for m in mm.index}
            ae = [m for m in mm.index if fam_of[m] == "autoencoder"]
            named = {fc.cfg.get("dhi_baseline", {}).get("matched_method", "kmeans")}
            if len(mm):
                named.add(mm.f1.idxmax())
            if ae:
                named.add(mm.loc[ae, "f1"].idxmax())
            items = []
            for m, row in mm.sort_values("hc_volume_frac").iterrows():
                ax.scatter(100 * row.hc_volume_frac, row.f1, s=14, color=FAMILY_COLORS[fam_of[m]], ec="white",
                           lw=0.4, zorder=6)
                obstacles.append([[100 * row.hc_volume_frac, row.f1]])
                if m in named:  # label only the matched, best and best autoencoder method (others: legend colour)
                    items.append((100 * row.hc_volume_frac, row.f1, METHOD_LABELS.get(m, m)))
            items.sort(key=lambda t: -t[1])
            pos = mm.hc_volume_frac[mm.hc_volume_frac > 0]
            if len(pos):  # keep every method visible (e.g. a near-empty DBSCAN cluster below 0.3 %)
                xmin = min(xmin, 75 * pos.min())
        else:
            items = []
        xmax = 100
        if key == "volve":                                 # reference lines, named in the legend
            for yline, col, ls, lw in (
                    (base, MUTED, ":", 0.9),
                    (met[met.dataset == "volve"].groupby("method")["oracle_f1"].mean().max()
                     if not met.empty and "oracle_f1" in met else None, FAMILY_COLORS["autoencoder"], "--", 0.7)):
                if yline is None:
                    continue
                ax.axhline(yline, color=col, ls=ls, lw=lw, zorder=0)
                obstacles.append(np.c_[np.logspace(np.log10(xmin), np.log10(xmax), 200), np.full(200, yline)])
        to_label.append((ax, items, obstacles))
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("Voxels flagged HC (% of evaluation voxels, log scale)")
        ax.set_ylabel("F1")
        ax.set_title(lab, fontsize=6.8)
        ax.grid(True)
        panel_label(ax, f"({LETTERS[n]})")
    h, lbl = axes.ravel()[0].get_legend_handles_labels()
    for hh, ll in zip(h, lbl):
        hh.set_label(ll)
    lines = [hh for hh in h if isinstance(hh, Line2D)]       # threshold curves
    rule_marks = [hh for hh in h if not isinstance(hh, Line2D)]
    volve = any(p[0] == "volve" for p in panels)
    best = [Line2D([], [], color=FAMILY_COLORS["autoencoder"], ls="--", lw=0.7,
                   label="best cluster oracle F1 (Volve)")] if volve else []
    allhc = [Line2D([], [], color=MUTED, ls=":", lw=0.9, label="all-HC baseline (Volve)")] \
        if volve and base is not None else []
    dots = [Line2D([], [], marker="o", ls="", color=FAMILY_COLORS[f], ms=3.5,
                   label=f"Clustering method (HC cluster), {'conventional' if f == 'conventional' else 'autoencoder'}")
            for f in FAMILY_COLORS]
    fig.tight_layout()
    for ax, items, obstacles in to_label:
        place_point_labels(ax, items, obstacles)
    _legends_below(fig, [_lg(handles=lines + best + rule_marks + dots + allhc, ncol=4, fontsize=5.6)])
    fc.save(fig, "Fig20_dhi_threshold_baseline")
    return "Fig20_dhi_threshold_baseline", (
        "Baseline without clustering: F1 of the voxels flagged HC by a threshold on the DHI score (solid), envelope "
        "(dashed) or sweetness (dotted), against the flagged volume. Black markers: label-free DHI thresholds; dots: "
        f"HC-candidate clusters of the main comparison (k = {fc.pipe.k}, mean over seeds; labelled: the method whose "
        "volume the 'same volume' threshold copies, the best method and the best autoencoder method)." +
        (f" In (b) dotted line: all-HC prevalence baseline (F1 = {base:.2f}); dashed: best cluster oracle F1 of the "
         "main comparison." if base is not None and len(panels) > 1 else ""))


KX_HIGHLIGHT = {"kmeans": (FAMILY_COLORS["conventional"], "-", "o"), "agglomerative": (BLUE[650], "-", "s"),
                "gmm": (BLUE[300], "-", "^"), "ae_kmeans": ("#eb6834", "-", "o"), "cae_kmeans": ("#b54a1d", "-", "s"),
                "vae_gmm": ("#f2a07c", "-", "^"), "ae__agglomerative": ("#eb6834", "--", "D"),
                "cae__agglomerative": ("#b54a1d", "--", "D")}


def fig_k_cross(fc):
    p = fc.pipe.out / "metrics" / "k_cross.csv"
    if not p.exists():
        return None
    from ..k_cross import DETECT, cell_label, summary
    df = pd.read_csv(p)
    if df.empty:
        return None
    kc = fc.cfg.get("k_cross", {})
    kr = tuple(int(k) for k in kc.get("summary_k", [4, 10]))
    keys = [k for k in ("f3", "volve") if k in set(df.dataset) and DETECT[k][0] in df
            and df[df.dataset == k][DETECT[k][0]].notna().any()]
    if not keys:
        return None
    base = None if fc.cfg["datasets"].get("volve", {}).get("mode", "segy") == "synthetic" else \
        volve_f1_baseline(fc.pipe.out)
    fig, axes = plt.subplots(2, len(keys), figsize=(COL2, 5.4), squeeze=False,
                             gridspec_kw={"height_ratios": [1.0, 1.1]})
    for j, key in enumerate(keys):
        col, lab = DETECT[key]
        d = df[df.dataset == key]
        ax = axes[0, j]
        ax.axvspan(kr[0] - 0.5, kr[1] + 0.5, color=NEUTRAL, alpha=0.55, zorder=0, lw=0)
        for cell, g in d.groupby("cell"):
            curve = g.groupby("k")[col]
            mu, sd = curve.mean(), curve.std().fillna(0)
            if cell in KX_HIGHLIGHT:
                c, ls, mk = KX_HIGHLIGHT[cell]
                ax.plot(mu.index, mu.values, color=c, ls=ls, marker=mk, ms=2.6, lw=1.0, label=cell_label(cell),
                        zorder=4)
                ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.06, lw=0, zorder=3)
            else:
                ax.plot(mu.index, mu.values, color=AXIS, lw=0.6, zorder=2)
        if key == "volve" and base is not None:
            ax.axhline(base, color=MUTED, ls=":", lw=0.9, zorder=1)  # labelled in the legend (curves cross it)
        ax.axvline(fc.pipe.k, color=MUTED, lw=0.6, ls="--", zorder=1)
        ax.set_xticks(sorted(d.k.unique()))
        ax.set_xlabel("Number of clusters k")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab} vs k", fontsize=6.8)
        ax.grid(True)
        panel_label(ax, f"({LETTERS[j]})")
        ax2 = axes[1, j]
        s = summary(df, key, col, kr, fc.pipe.k).sort_values("range_mean")
        colors = [FAMILY_COLORS["autoencoder"] if (c in fc.cfg["methods"] and fc.family(c) == "autoencoder")
                  or s.loc[c, "source"] == "ablation" else FAMILY_COLORS["conventional"] for c in s.index]
        y = np.arange(len(s))
        ax2.barh(y, s.range_mean, xerr=s.range_std.fillna(0), color=colors, height=0.7,
                 hatch=["////" if src == "ablation" else None for src in s.source], ec="white", lw=0.3,
                 error_kw={"lw": 0.5, "capsize": 1.2})
        ax2.scatter(s.at_base_mean, y, marker="|", color=INK, s=30, zorder=5, label=f"k = {fc.pipe.k}")
        ax2.set_yticks(y)
        ax2.set_yticklabels(s.label, fontsize=5.6)
        if key == "volve" and base is not None:
            ax2.axvline(base, color=MUTED, ls=":", lw=0.9)
        ax2.set_xlabel(f"{lab}, mean over k = {kr[0]}–{kr[1]}")
        ax2.set_title(f"Cross-k summary: {lab}", fontsize=6.8)
        ax2.grid(True, axis="x")
        ax2.set_axisbelow(True)
        lo = np.nanmin(np.r_[s.range_mean - s.range_std.fillna(0), s.at_base_mean])
        ax2.set_xlim(max(0, lo - 0.05), None)
        panel_label(ax2, f"({LETTERS[len(keys) + j]})")
    cells = set(df.cell)
    hl = {c: Line2D([], [], color=KX_HIGHLIGHT[c][0], ls=KX_HIGHLIGHT[c][1], marker=KX_HIGHLIGHT[c][2], ms=2.6,
                    lw=1.0, label=cell_label(c)) for c in KX_HIGHLIGHT if c in cells}
    conv = [hl[c] for c in ("kmeans", "agglomerative", "gmm") if c in hl]
    aes = [hl[c] for c in ("ae_kmeans", "cae_kmeans", "vae_gmm") if c in hl]
    abl = [hl[c] for c in ("ae__agglomerative", "cae__agglomerative") if c in hl]
    refs = [Line2D([], [], color=AXIS, lw=0.6, label="other cells"),
            Line2D([], [], color=MUTED, ls="--", lw=0.6, label=f"k = {fc.pipe.k} (main comparison)")]
    if base is not None and "volve" in keys:
        refs.append(Line2D([], [], color=MUTED, ls=":", lw=0.9, label="all-HC baseline (Volve)"))
    bars = [Patch(fc=FAMILY_COLORS["conventional"], label="conventional"),
            Patch(fc=FAMILY_COLORS["autoencoder"], label="autoencoder-based"),
            Patch(fc=FAMILY_COLORS["autoencoder"], hatch="////", ec="white", label="ablation cell"),
            Line2D([], [], marker="|", ls="", color=INK, ms=6, label=f"value at k = {fc.pipe.k}")]
    ncol = max(len(conv), len(aes), len(abl)) + 1

    def pad(row, n):                                       # empty slots keep the reference lines in one column
        return row + [Line2D([], [], ls="", label=" ")] * (n - len(row))
    fig.tight_layout(h_pad=1.4)
    _legends_below(fig, [_lg(handles=pad(conv, ncol - 1) + refs[:1] + pad(aes, ncol - 1) + refs[1:2] +
                              pad(abl, ncol - 1) + refs[2:3], ncol=ncol, fontsize=5.8,
                              title="(a)–(b): mean over seeds (bands ± s.d.); grey shading = summary range",
                              title_fontsize=5.8),
                         _lg(handles=bars, ncol=4, fontsize=5.8, title="(c)–(d): bar = mean over the summary range "
                              "± s.d.", title_fontsize=5.8)])
    fc.save(fig, "Fig21_cross_k")
    return "Fig21_cross_k", (
        f"Robustness to the number of clusters: every main-comparison method (except DEC) and selected ablation "
        f"cells re-clustered at k = {', '.join(str(k) for k in sorted(df.k.unique()))} for all seeds, with the "
        f"trained representations reused. (a)–(b) score against k (shaded: summary range k = {kr[0]}–{kr[1]}; "
        f"dashed vertical line: k = {fc.pipe.k} of the main comparison). (c)–(d) mean over the summary range ± s.d. "
        "over seeds; hatched bars are ablation cells (representation × algorithm), blue conventional, orange "
        "autoencoder-based." + (f" Dotted line: all-HC prevalence baseline (F1 = {base:.2f})." if base is not None
                                and "volve" in keys else ""))


# =============================================================================== F3 scoring variants
def _zone_q(fc) -> str:
    q = fc.cfg.get("f3_reference", {}).get("zone_quantiles", [0.25])[0]
    return f"{100 * float(q):.0f}th-percentile"


def fig_f3_reference(fc):
    p = fc.pipe.out / "metrics" / "f3_reference.csv"
    q = fc.pipe.out / "metrics" / "f3_reference_maps.npz"
    if not (p.exists() and q.exists()):
        return None
    from matplotlib.colors import ListedColormap
    df = pd.read_csv(p)
    z = np.load(q)
    dmap, zone, mask, ils, xls, pres = z["dhi_map"], z["zone"], z["mask2d"], z["ils"], z["xls"], z["method_map"]
    step = int(z["step"])
    ext = [xls[0], xls[-1], ils[0], ils[-1]]
    fig = plt.figure(figsize=(COL2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(np.ma.masked_invalid(dmap[::step, ::step]), origin="lower", extent=ext, aspect="auto",
                   cmap=seq_cmap())
    yy, xx = np.meshgrid(ils, xls, indexing="ij")
    ax.contour(xx, yy, mask.astype(float), levels=[0.5], colors=INK, linewidths=0.8)
    if zone.any():
        ax.contour(xx[::step, ::step], yy[::step, ::step], zone[::step, ::step].astype(float), levels=[0.5],
                   colors=HC_COLOR, linewidths=0.8, linestyles="--")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=5.5)
    ax.set_xlabel("Crossline")
    ax.set_ylabel("Inline")
    ax.set_title("Band-mean DHI score", fontsize=6.6)
    panel_label(ax, "(a)")
    ax = fig.add_subplot(gs[1])
    cat = np.full(mask.shape, np.nan)
    seen = np.isfinite(dmap)
    cat[seen & ~pres & ~mask] = 0
    cat[seen & ~pres & mask] = 1
    cat[seen & pres & mask] = 2
    cat[seen & pres & ~mask & zone] = 3
    cat[seen & pres & ~mask & ~zone] = 4
    cols = [NEUTRAL, BLUE[200], BLUE[550], "#f2a07c", "#b33232"]
    ax.imshow(np.ma.masked_invalid(cat[::step, ::step]), origin="lower", extent=ext, aspect="auto",
              cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5)
    ax.contour(xx, yy, mask.astype(float), levels=[0.5], colors=INK, linewidths=0.6)
    mm = fc.cfg.get("f3_reference", {}).get("map_method", "kmeans")
    ax.set_title(f"{METHOD_LABELS.get(mm, mm)} (seed {fc.seed0}) vs reference", fontsize=6.6)
    ax.set_xlabel("Crossline")
    ax.set_yticklabels([])
    h = [Patch(color=c, label=lab) for c, lab in zip(cols[1:], ["missed (FN)", "detected (TP)", "FP in bright zone",
                                                             "FP elsewhere"])]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.4)
    panel_label(ax, "(b)")
    ax = fig.add_subplot(gs[2])
    d = df[df.source == "main"]
    order = [m for m in fc.methods if m in set(d.method)]
    mu = d.groupby("method")[["map_f1", "map_f1_zone_unknown", "vox_f1"]].mean().reindex(order)
    y = np.arange(len(order))
    for i, (c, lab, col) in enumerate((("map_f1", "Map F1 (standard)", BLUE[450]),
                                       ("map_f1_zone_unknown", "Map F1, bright zone unscored", "#f2a07c"),
                                       ("vox_f1", "Voxel F1 (3-D ROI)", INK2))):
        ax.barh(y + (i - 1) * 0.27, mu[c], 0.26, color=col, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in order], fontsize=5.6)
    ax.invert_yaxis()
    ax.set_xlabel("F1 (mean over seeds)")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.4)
    ax.set_title("Scoring variants", fontsize=6.6)
    panel_label(ax, "(c)")
    fig.tight_layout()
    fc.save(fig, "Fig22_f3_scoring_variants")
    return "Fig22_f3_scoring_variants", (
        "F3 scoring variants. (a) Mean DHI score of the band around the interpreted bright-spot time, with the "
        "interpreted outline (black) and the bright zone outside it (dashed orange: traces at least as bright as the "
        f"{_zone_q(fc)} quantile of the traces inside the outline). (b) Map-level detection of one method against "
        "the outline: false "
        "positives inside the bright zone may be uninterpreted gas. (c) Map F1 as in the main comparison, with the "
        "bright zone left unscored, and the voxel-level F1 over the whole 3-D ROI (false positives above or below the "
        "band count).")


AVO_REP_COLORS = {"post": FAMILY_COLORS["conventional"], "post_avo": "#1b8a7a", "avo": "#94d2c5",
                  "ae_post_avo": "#eb6834", "post_windows": "#f2a07c", "angle_windows": "#b54a1d"}


def fig_avo(fc):
    p = fc.pipe.out / "metrics" / "avo.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty or "oracle_f1" not in df:
        return None
    sp = fc.pipe.out / "metrics" / "avo_summary.json"
    base = json.load(open(sp, encoding="utf-8")).get("all_hc_baseline_f1") if sp.exists() else None
    from ..avo import REP_LABELS as AVO_LABELS
    point_reps = [r for r in ("post", "post_avo", "avo", "ae_post_avo") if r in set(df.representation)]
    win_reps = [r for r in ("post_windows", "angle_windows") if r in set(df.representation)]
    algs = [a for a in ("kmeans", "gmm", "agglomerative", "fcm", "som")
            if a in set(df[df.representation.isin(point_reps)].algorithm)]
    wm = [m for m in ("ae_kmeans", "cae_kmeans", "vae_gmm") if m in set(df[df.representation.isin(win_reps)].algorithm)]
    groups = [(point_reps, algs, "Point inputs (attributes)")] + ([(win_reps, wm, "Window autoencoders")] if wm else [])
    fig, axes = plt.subplots(1, len(groups), figsize=(COL2, 2.7), squeeze=False,
                             gridspec_kw={"width_ratios": [max(1, len(g[1])) for g in groups]})
    for n, (ax, (reps, xs, title)) in enumerate(zip(axes.ravel(), groups)):
        w = 0.85 / max(1, len(reps))
        for i, rep in enumerate(reps):
            sub = df[df.representation == rep]
            mus = [sub[sub.algorithm == a].oracle_f1.mean() for a in xs]
            sds = [sub[sub.algorithm == a].oracle_f1.std() if (sub.algorithm == a).sum() > 1 else 0.0 for a in xs]
            ax.bar(np.arange(len(xs)) - 0.425 + (i + 0.5) * w, mus, w * 0.92, yerr=sds,
                   color=AVO_REP_COLORS.get(rep, MUTED), ec="white", lw=0.3, label=AVO_LABELS.get(rep, rep),
                   error_kw={"lw": 0.5, "capsize": 1.2})
        if base is not None:
            ax.axhline(base, color=MUTED, ls=":", lw=0.9, zorder=0)       # named in the legend
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([METHOD_LABELS.get(a, a) for a in xs])
        if n == 0:
            ax.set_ylabel("Volve oracle HC F1")
        ax.set_title(title, fontsize=6.8)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        panel_label(ax, f"({LETTERS[n]})")
    lo = np.nanmin(df.oracle_f1) if df.oracle_f1.notna().any() else 0.0
    ylo = max(0.0, min(lo, base or lo) - 0.08)
    yhi = max(ax.get_ylim()[1] for ax in axes.ravel())
    for ax in axes.ravel():                                # one scale: the panels are compared with each other
        ax.set_ylim(ylo, yhi)
    h = [hh for ax in axes.ravel() for hh in ax.get_legend_handles_labels()[0]]
    if base is not None:
        h.append(Line2D([], [], color=MUTED, ls=":", lw=0.9, label="all-HC baseline"))
    fig.tight_layout()
    _legends_below(fig, [_lg(handles=h, ncol=4, fontsize=5.8)])
    fc.save(fig, "Fig23_avo_input")
    return "Fig23_avo_input", (
        "Volve: does angle information help? Oracle HC F1 along the well paths (mean ± s.d. over seeds) with the "
        "11 post-stack attributes of the main comparison, with four AVO attributes added (two-term Shuey intercept, "
        "gradient, their product and the far–near envelope difference), with the AVO attributes alone and after an "
        "attribute autoencoder (a); window autoencoders trained on post-stack channels (main) or on the near/mid/far "
        "angle-stack waveforms (b). Dotted: all-HC prevalence baseline.")


def make_all_figures(pipe, datasets):
    apply_style()
    fc = FigCtx(pipe, datasets)
    jobs = [fig_workflow, fig_study_areas, fig_sections, fig_attributes, fig_attr_corr, fig_training,
            fig_k_analysis, lambda f: fig_cluster_sections(f, "f3"), lambda f: fig_cluster_sections(f, "penobscot"),
            lambda f: fig_cluster_sections(f, "volve"),
            lambda f: fig_cluster_maps(f, "f3"), lambda f: fig_cluster_maps(f, "penobscot"),
            lambda f: fig_cluster_maps(f, "volve"), fig_hc_maps,
            fig_volve_strips, fig_embedding, fig_summary, fig_noise, fig_cd, fig_runtime, fig_ablation, fig_latent,
            fig_attribute_ae, fig_dhi_baseline, fig_k_cross, fig_f3_reference, fig_avo]
    caps = []
    for job in jobs:
        try:
            r = job(fc)
            if r:
                caps.append(r)
                pipe.log.info(f"figure {r[0]} written")
        except Exception:  # keep going, report
            pipe.log.error(f"figure job failed:\n{traceback.format_exc()}")
    with open(fc.out / "figure_captions.md", "w", encoding="utf-8") as fh:
        fh.write("# Figure captions\n\n")
        for name, cap in caps:
            fh.write(f"**{name}** — {cap}\n\n")
    return caps
