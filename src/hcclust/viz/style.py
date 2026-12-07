"""Publication style: journal sizes, embedded fonts, validated colour roles.

Colour roles (validated with the dataviz palette validator on a white surface):
* method family  : conventional = blue #2a78d6, autoencoder = orange #eb6834
                   (all-pairs CVD dE 24.7, normal-vision dE 33.6, both >= 3:1 contrast)
* cluster maps   : non-HC clusters ordered by DHI score on a single-hue blue ordinal ramp
                   (#86b6ef..#104281, monotone L, adjacent dL >= 0.06), HC-candidate in orange
* amplitude      : diverging blue <-> red with neutral grey midpoint
* magnitudes     : single-hue blue sequential ramp
Method identity is carried by axis labels / panel titles, never by >8 hues.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
NEUTRAL = "#f0efec"
FAMILY_COLORS = {"conventional": "#2a78d6", "autoencoder": "#eb6834"}
FAMILY_LABELS = {"conventional": "Conventional", "autoencoder": "Autoencoder-based"}
HC_COLOR = "#eb6834"
BLUE = {100: "#cde2fb", 150: "#b7d3f6", 200: "#9ec5f4", 250: "#86b6ef", 300: "#6da7ec",
        350: "#5598e7", 400: "#3987e5", 450: "#2a78d6", 500: "#256abf", 550: "#1c5cab",
        600: "#184f95", 650: "#104281", 700: "#0d366b"}
CLASS_COLORS = {0: "#c3c2b7", 1: "#2a78d6", 2: "#eb6834"}  # non-res, water, HC

COL1, COL2 = 3.5, 7.2  # inches: single / double column (89 / 183 mm)


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "image.interpolation": "nearest",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
    })


def seismic_cmap():
    return LinearSegmentedColormap.from_list(
        "seis_div", [BLUE[700], BLUE[450], NEUTRAL, "#e34948", "#7a1f1f"])


def seq_cmap():
    return LinearSegmentedColormap.from_list(
        "seq_blue", [BLUE[100], BLUE[300], BLUE[450], BLUE[600], BLUE[700]])


def div_cmap():
    return LinearSegmentedColormap.from_list("div", [BLUE[600], BLUE[300], NEUTRAL, "#ec8a89", "#b33232"])


def cluster_colors(k: int):
    """k colours: ranks 0..k-2 (ascending DHI) on the blue ordinal ramp, rank k-1 = HC (orange)."""
    steps = [250, 350, 450, 550, 650]
    if k - 1 <= len(steps):
        idx = np.round(np.linspace(0, len(steps) - 1, k - 1)).astype(int) if k > 2 else [2]
        ramp = [BLUE[steps[i]] for i in idx]
    else:  # beyond 5 non-HC classes the ramp is interpolated (only used for k-analysis)
        cm = LinearSegmentedColormap.from_list("r", [BLUE[250], BLUE[700]])
        ramp = [matplotlib.colors.to_hex(cm(x)) for x in np.linspace(0, 1, k - 1)]
    return list(ramp) + [HC_COLOR]


def cluster_cmap(k: int):
    cm = ListedColormap(cluster_colors(k))
    cm.set_bad(alpha=0.0)
    return cm


def panel_label(ax, text, **_):
    """Prefix the panel letter to the (left-aligned) title so it can never collide with it."""
    t = ax.get_title(loc="center")
    letter = r"$\mathbf{" + text.replace("(", r"(").replace(")", r")") + "}$"
    if t:
        ax.set_title("", loc="center")
        ax.set_title(f"{letter} {t}", loc="left", fontsize=plt.rcParams["axes.titlesize"])
    else:
        ax.set_title(letter, loc="left", fontsize=plt.rcParams["axes.titlesize"])


def save_figure(fig, out_dir: Path, name: str, formats=("png", "pdf"), dpi=600):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi if fmt in ("png", "tif", "tiff", "jpg") else None)
        paths.append(p)
    plt.close(fig)
    return paths
