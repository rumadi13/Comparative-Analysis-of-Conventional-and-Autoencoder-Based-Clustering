"""Cross-k evaluation: main methods and selected ablation cells at every k, for all seeds.

The main comparison fixes k = 6, and the k-analysis re-clusters seed 0 only. Here every method of the
main comparison (except DEC, whose refinement depends on k) and selected representation x algorithm cells of the
ablation (by default the PCA / AE / CAE / VAE codes clustered with Ward-HC, and CAE x GMM) are re-clustered at
each k of ``k_cross.k_values`` for every seed. The trained representations are reused (no retraining) and the
scores come from the same code as the main comparison. The summary averages each seed's score over the k range
``k_cross.summary_k`` (default 4-10), so that the ranking does not rest on a single k.

k-NN-extended methods (Ward-HC, DBSCAN) label voxels by a k-NN vote over a fixed subsample. The neighbour
lists of the scoring voxels do not depend on the number of clusters, so they are computed once per model and
reused for every k (identical labels, much faster).

Outputs: ``metrics/k_cross.csv`` (one row per dataset x cell x seed x k), assembled from resumable fragments
under ``metrics/k_cross/<dataset>/``.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from .ablation import REP_LABELS, Representer, _score_sets, existing_method
from .models import METHOD_LABELS, build_method
from .models.conventional import BaseClusterer, _flat
from .utils import atomic_write, ensure_dir, set_seed, timer

MAIN_CELL = {"pca_kmeans": ("pca", "kmeans"), "ae_kmeans": ("ae", "kmeans"), "cae_kmeans": ("cae", "kmeans"),
             "vae_gmm": ("vae", "gmm")}
DETECT = {"f3": ("f1", "F3 map F1"), "volve": ("oracle_f1", "Volve oracle F1"),
          "penobscot": ("well_contrast", "Penobscot well contrast")}
DEFAULT_CELLS = [["pca", "agglomerative"], ["ae", "agglomerative"], ["cae", "agglomerative"],
                 ["vae", "agglomerative"], ["cae", "gmm"]]


def main_cell(m: str):
    """(representation, algorithm) of a main-comparison method."""
    return MAIN_CELL.get(m, ("attributes", m))


def cell_key(rep: str, alg: str) -> str:
    m = existing_method(rep, alg)
    return m if m else f"{rep}__{alg}"


def cell_label(cell: str) -> str:
    if cell in METHOD_LABELS:
        return METHOD_LABELS[cell]
    rep, alg = cell.split("__", 1)
    return f"{REP_LABELS.get(rep, rep).split(' (')[0].replace(' latent', '').replace(' scores', '')} × " \
           f"{METHOD_LABELS.get(alg, alg)}"


class KnnVote:
    """Labels of a k-NN-extended clusterer (``knn_`` fitted on the subsample ``Xs_``) for several k: the
    neighbour lists of each scoring set are computed once and the vote is repeated with the new subsample
    labels. Ties go to the smallest class, as in ``KNeighborsClassifier.predict``."""

    def __init__(self):
        self.Xs, self.neigh = None, {}

    @staticmethod
    def usable(model) -> bool:
        knn = getattr(model, "knn_", None)
        return knn is not None and hasattr(model, "Xs_") and getattr(knn, "weights", "uniform") == "uniform"

    def predict(self, model, name, X):
        knn = model.knn_
        if self.Xs is None or self.Xs.shape != model.Xs_.shape or not np.array_equal(self.Xs, model.Xs_):
            self.Xs, self.neigh = np.array(model.Xs_, copy=True), {}
        if len(X) == 0:
            return np.zeros(0, np.int16)
        if name not in self.neigh:
            self.neigh[name] = knn.kneighbors(_flat(X), return_distance=False)
        nb = self.neigh[name]
        yn = np.asarray(knn._y)[nb]
        votes = np.stack([(yn == c).sum(1) for c in range(len(knn.classes_))], axis=1)
        return np.asarray(knn.classes_)[votes.argmax(1)]


def _labels_at(model, k, Xtr, X, voter, head_Z=None):
    """Re-cluster ``model`` at k and label every scoring set."""
    with timer() as t:
        model.recluster(Xtr, k)
    out = {}
    for s, Xs in X.items():
        if len(Xs) == 0:
            out[s] = np.zeros(0, np.int16)
        elif head_Z is not None:  # autoencoder: head on the cached latent codes
            out[s] = model.head.predict(head_Z[s]).astype(np.int16)
        elif voter is not None and KnnVote.usable(model):
            out[s] = voter.predict(model, s, Xs).astype(np.int16)
        else:
            out[s] = model.predict(Xs).astype(np.int16)
    return out, t["elapsed"]


def _reference_labels(pipe, key, rep, alg, seed):
    """Eval labels of the k = main-k fit already stored (main comparison or ablation), or None."""
    m = existing_method(rep, alg)
    p = (pipe._pred_path(key, m, seed) if m else
         pipe.out / "predictions" / "ablation" / key / f"{rep}__{alg}" / f"seed{seed}.npz")
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return z["labels__eval"]
    except Exception:
        return None


def _rows(pipe, ctx, model, Xtr, X, kvals, seed, P_eval, info, head_Z=None):
    voter = KnnVote()
    ref = _reference_labels(pipe, ctx.key, info["representation"], info["algorithm"], seed)
    rows = []
    for k in kvals:
        labs, rt = _labels_at(model, k, Xtr, X, voter, head_Z)
        row = dict(info, dataset=ctx.key, seed=seed, k=int(k), recluster_time=rt)
        if hasattr(model, "diagnostics"):
            row.update({a: b for a, b in model.diagnostics().items() if isinstance(b, (int, float, bool))})
        if k == pipe.k and ref is not None and len(ref) == len(labs["eval"]):
            row["match_main_k"] = float(np.mean(ref == labs["eval"]))
        row.update(pipe._score(ctx, labs, P_eval, None, k, seed))
        rows.append(row)
    return rows


def _main_method_rows(pipe, ctx, m, seed, kvals, snames, P_eval):
    from .latent import _load_model
    mcfg = pipe.cfg["methods"][m]
    rep, alg = main_cell(m)
    info = {"source": "main", "cell": m, "method": m, "representation": rep, "algorithm": alg}
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    if mcfg.get("family") == "autoencoder":
        path = pipe.out / "models" / ctx.key / f"{m}_seed{seed}.pt"
        if not path.exists():
            pipe.log.warning(f"[{ctx.key}] k-cross: model {path.name} missing - skipped")
            return None
        model = _load_model(pipe, m, seed, int(mcfg.get("latent_dim", 8)), path)
        Xtr = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
        X = {s: ctx.fs.inputs(model.input_kind, ctx.sets[s]) for s in snames}
        Z = {s: (model.embed(x) if len(x) else np.zeros((0, 1), np.float32)) for s, x in X.items()}
        return _rows(pipe, ctx, model, Xtr, X, kvals, seed, P_eval, info, head_Z=Z)
    model = build_method(m, pipe.k, seed, mcfg)
    Xtr = ctx.fs.inputs(model.input_kind, ctx.sets["train"])
    X = {s: ctx.fs.inputs(model.input_kind, ctx.sets[s]) for s in snames}
    if type(model).recluster is not BaseClusterer.recluster:  # SOM / DBSCAN re-cut a fitted structure
        model.fit(Xtr)
    return _rows(pipe, ctx, model, Xtr, X, kvals, seed, P_eval, info)


def _cell_rows(pipe, ctx, rep, alg, seed, kvals, snames, P_eval, emb):
    info = {"source": "ablation", "cell": cell_key(rep, alg), "method": "", "representation": rep, "algorithm": alg}
    if rep not in emb:
        R = Representer(pipe, ctx, rep, seed)
        emb[rep] = {s: R(ctx.sets[s]) for s in ["train"] + snames}
    E = emb[rep]
    set_seed(seed, pipe.cfg["project"].get("n_threads", 8))
    model = build_method(alg, pipe.k, seed, dict(pipe.cfg["methods"][alg], input="point"))
    if type(model).recluster is not BaseClusterer.recluster:
        model.fit(E["train"])
    return _rows(pipe, ctx, model, E["train"], {s: E[s] for s in snames}, kvals, seed, P_eval, info)


def run_k_cross(pipe, datasets):
    kc = pipe.cfg.get("k_cross", {})
    if not kc.get("enabled", True):
        return None
    kvals = [int(k) for k in kc.get("k_values", [3, 4, 5, 6, 7, 8, 9, 10])]
    methods = [m for m in kc.get("methods", pipe.enabled_methods())
               if m in pipe.cfg["methods"] and m != "dec" and pipe.cfg["methods"][m].get("enabled", True)]
    cells = [tuple(c) for c in kc.get("ablation_cells", DEFAULT_CELLS)
             if c[0] in REP_LABELS and c[1] in pipe.cfg["methods"] and existing_method(c[0], c[1]) not in methods]
    seeds = list(kc.get("seeds", pipe.seeds))
    log = pipe.log
    frames = []
    for key in [k for k in kc.get("datasets", datasets) if k in datasets]:
        kdir = ensure_dir(pipe.out / "metrics" / "k_cross" / key)
        todo = [(m, s) for s in seeds for m in methods if not (kdir / f"{m}__seed{s}.csv").exists()]
        todo += [(c, s) for s in seeds for c in cells if not (kdir / f"{cell_key(*c)}__seed{s}.csv").exists()]
        if todo:
            ctx = pipe.prepare(key)
            P_eval = ctx.fs.points(ctx.sets["eval"])
            snames = _score_sets(ctx)
            for seed in seeds:
                emb = {}
                for item, s in [t for t in todo if t[1] == seed]:
                    is_main = isinstance(item, str)
                    name = item if is_main else cell_key(*item)
                    frag = kdir / f"{name}__seed{seed}.csv"
                    with timer() as t:
                        try:
                            rows = (_main_method_rows(pipe, ctx, item, seed, kvals, snames, P_eval) if is_main else
                                    _cell_rows(pipe, ctx, item[0], item[1], seed, kvals, snames, P_eval, emb))
                        except FileNotFoundError as e:  # representation of a missing model
                            log.warning(f"[{key}] k-cross {name} seed={seed} skipped: {e}")
                            rows = None
                    if not rows:
                        continue
                    with atomic_write(frag, "w") as fh:
                        pd.DataFrame(rows).to_csv(fh, index=False)
                    det = DETECT.get(key, (None,))[0]
                    msg = ", ".join(f"{r['k']}:{r.get(det, np.nan):.2f}" for r in rows) if det else ""
                    mk = [r["match_main_k"] for r in rows if "match_main_k" in r]
                    lab = cell_label(name).replace("×", "x")
                    log.info(f"[{key}] k-cross {lab:<22s} seed={seed} ({t['elapsed']:.0f}s) {det} {msg}"
                             + (f" | k={pipe.k} labels identical to stored fit: {mk[0]:.4f}" if mk else ""))
                    gc.collect()
                del emb
            del ctx
            gc.collect()
        for f in sorted(kdir.glob("*__seed*.csv")):
            try:
                frames.append(pd.read_csv(f))
            except Exception as e:  # truncated fragment: recomputed next run
                log.warning(f"k-cross fragment {f.name} unreadable ({e}); removed")
                f.unlink()
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    with atomic_write(pipe.out / "metrics" / "k_cross.csv", "w") as fh:
        df.to_csv(fh, index=False)
    log.info(f"k-cross: {len(df)} rows ({df.groupby(['dataset', 'cell']).ngroups} dataset x cell) written")
    return df


# ----------------------------------------------------------------------------- summaries
def _t_ci(x, level=0.95):
    from scipy.stats import t as tdist
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = tdist.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def kendall_w(ranks: pd.DataFrame) -> float:
    """Kendall's coefficient of concordance of the rankings in the columns (raters) over the rows (items)."""
    R = ranks.dropna().to_numpy(float)
    n, m = R.shape
    if n < 2 or m < 2:
        return np.nan
    S = ((R.sum(1) - m * (n + 1) / 2) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def summary(df: pd.DataFrame, key: str, col: str, k_range=(4, 10), base_k=6) -> pd.DataFrame:
    """Per cell: score at base_k, mean over the k range (mean ± s.d. over seeds of each seed's k-average),
    min / max of the seed-mean curve over the range, best k and mean rank over the range."""
    d = df[(df.dataset == key)].dropna(subset=[col]) if col in df else pd.DataFrame()
    if d.empty:
        return pd.DataFrame()
    lo, hi = k_range
    dr = d[d.k.between(lo, hi)]
    per_seed = dr.groupby(["cell", "seed"])[col].mean()
    curve = d.groupby(["cell", "k"])[col].mean().unstack()
    cr = curve[[k for k in curve.columns if lo <= k <= hi]].dropna(how="all")
    ranks = cr.rank(ascending=False)
    at = d[d.k == base_k].groupby("cell")[col]
    out = pd.DataFrame({"at_base_mean": at.mean(), "at_base_std": at.std(),
                        "range_mean": per_seed.groupby("cell").mean(), "range_std": per_seed.groupby("cell").std(),
                        "range_min": cr.min(axis=1), "range_max": cr.max(axis=1), "best_k": cr.idxmax(axis=1),
                        "mean_rank": ranks.mean(axis=1), "n_seeds": per_seed.groupby("cell").size()})
    src = d.groupby("cell")["source"].first()
    out["source"] = src
    out["label"] = [cell_label(c) for c in out.index]
    return out.sort_values("range_mean", ascending=False)


def paired(df: pd.DataFrame, key: str, col: str, a: str, b: str, k_range=(4, 10)) -> dict:
    """Cell a against cell b: per seed, mean over the k range; paired difference with a 95 % t interval,
    wins, exact Wilcoxon p, and at how many k the seed-mean of a exceeds that of b."""
    from scipy.stats import wilcoxon
    d = df[(df.dataset == key) & df.cell.isin([a, b])].dropna(subset=[col]) if col in df else pd.DataFrame()
    if d.empty or d.cell.nunique() < 2:
        return {}
    lo, hi = k_range
    dr = d[d.k.between(lo, hi)]
    w = dr.groupby(["seed", "cell"])[col].mean().unstack().dropna()
    if a not in w or b not in w or w.empty:
        return {}
    diff = w[a] - w[b]
    ci = _t_ci(diff)
    curve = d.groupby(["k", "cell"])[col].mean().unstack()
    ck = curve[(curve.index >= lo) & (curve.index <= hi)].dropna()
    try:
        p = float(wilcoxon(w[a], w[b]).pvalue) if len(diff) >= 5 and not np.allclose(diff, 0) else np.nan
    except ValueError:
        p = np.nan
    return {"a": a, "b": b, "n": int(len(diff)), "mean_a": float(w[a].mean()), "mean_b": float(w[b].mean()),
            "mean_diff": float(diff.mean()), "ci_low": ci[0], "ci_high": ci[1], "wins": int((diff > 0).sum()),
            "p_value": p, "k_above": int((ck[a] > ck[b]).sum()), "n_k": int(len(ck)),
            "k_list": [int(k) for k in ck.index]}


def concordance(df: pd.DataFrame, key: str, col: str, k_range=(4, 10), source="main") -> float:
    """Kendall's W of the method rankings across the k values of the range (main methods only)."""
    d = df[(df.dataset == key) & (df.source == source)].dropna(subset=[col]) if col in df else pd.DataFrame()
    if d.empty:
        return np.nan
    curve = d[d.k.between(*k_range)].groupby(["cell", "k"])[col].mean().unstack()
    return kendall_w(curve.rank(ascending=False))


def k_cross_facts(df: pd.DataFrame, k_range=(4, 10), base_k=6) -> dict:
    """Numbers used by the report, tables and documents."""
    facts = {"k_range": list(k_range), "k_values": sorted(int(k) for k in df.k.unique())}
    for key, (col, _lab) in DETECT.items():
        s = summary(df, key, col, k_range, base_k)
        if s.empty:
            continue
        main = s[s.source == "main"]
        f = {"metric": col, "best": s.index[0], "best_label": s.label.iloc[0],
             "best_range_mean": float(s.range_mean.iloc[0]),
             "best_main": main.index[0] if len(main) else None,
             "best_main_label": main.label.iloc[0] if len(main) else None,
             "best_main_at_base": (main.at_base_mean.idxmax() if len(main) and main.at_base_mean.notna().any()
                                   else None),
             "kendall_w": concordance(df, key, col, k_range),
             "range_mean": {c: float(v) for c, v in s.range_mean.items()},
             "at_base": {c: float(v) for c, v in s.at_base_mean.items()}}
        comps = {}
        if "ae__agglomerative" in s.index:
            for b in ("kmeans", "agglomerative", "ae_kmeans"):
                if b in s.index:
                    comps[f"ae__agglomerative_vs_{b}"] = paired(df, key, col, "ae__agglomerative", b, k_range)
            if f["best_main"] and f["best_main"] not in ("kmeans", "agglomerative", "ae_kmeans"):
                comps[f"ae__agglomerative_vs_{f['best_main']}"] = paired(df, key, col, "ae__agglomerative",
                                                                         f["best_main"], k_range)
        if "cae_kmeans" in s.index and "kmeans" in s.index:
            comps["cae_kmeans_vs_kmeans"] = paired(df, key, col, "cae_kmeans", "kmeans", k_range)
        f["comparisons"] = comps
        facts[key] = f
    return facts
