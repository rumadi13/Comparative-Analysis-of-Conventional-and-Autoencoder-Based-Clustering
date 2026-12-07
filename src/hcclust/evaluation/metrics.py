"""Clustering quality and hydrocarbon-detection metrics."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, completeness_score,
                             davies_bouldin_score, homogeneity_score, matthews_corrcoef,
                             normalized_mutual_info_score, silhouette_score, v_measure_score)


SILHOUETTE_FULL_MAX = 50000       # largest set for the full-sample silhouette fallback


def internal_metrics(X, labels, sample: int = 10000, seed: int = 0, prefix: str = "") -> dict:
    labels = np.asarray(labels)
    k = np.unique(labels).size
    out = {f"{prefix}silhouette": np.nan, f"{prefix}calinski_harabasz": np.nan,
           f"{prefix}davies_bouldin": np.nan}
    if k < 2 or k >= len(labels):
        return out
    X = np.asarray(X, dtype=np.float64).reshape(len(labels), -1)
    try:
        sil = silhouette_score(X, labels, sample_size=min(sample, len(labels)), random_state=seed)
    except ValueError as e:
        # the random subsample can miss every member of a tiny cluster (e.g. DBSCAN with one large
        # cluster) and then holds a single label: fall back to all samples (exact, only slower)
        if "Number of labels" not in str(e):
            raise
        sil = silhouette_score(X, labels) if len(labels) <= SILHOUETTE_FULL_MAX else np.nan
    out[f"{prefix}silhouette"] = float(sil)
    out[f"{prefix}calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    out[f"{prefix}davies_bouldin"] = float(davies_bouldin_score(X, labels))
    return out


def cluster_balance(labels, k: int) -> dict:
    cnt = np.bincount(np.asarray(labels), minlength=k).astype(float)
    p = cnt / max(cnt.sum(), 1)
    nz = p[p > 0]
    ent = float(-(nz * np.log(nz)).sum() / np.log(k)) if k > 1 else 0.0
    return {"n_clusters_used": int((cnt > 0).sum()), "size_entropy": ent,
            "largest_cluster_frac": float(p.max()), "smallest_cluster_frac": float(p[p > 0].min())}


def hc_cluster_id(labels, dhi_score, k: int) -> int:
    """Label-free HC-candidate rule: cluster with highest mean DHI score (bright-spot proxy)."""
    labels = np.asarray(labels)
    means = np.full(k, -np.inf)
    for c in range(k):
        m = labels == c
        if m.sum() >= max(5, 0.001 * labels.size):
            means[c] = float(np.mean(dhi_score[m]))
    return int(np.argmax(means))


def binary_metrics(pred, true) -> dict:
    pred = np.asarray(pred, bool)
    true = np.asarray(true, bool)
    tp = float(np.sum(pred & true))
    fp = float(np.sum(pred & ~true))
    fn = float(np.sum(~pred & true))
    tn = float(np.sum(~pred & ~true))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    mcc = float(matthews_corrcoef(true, pred)) if (pred.any() and (~pred).any()
                                                   and true.any() and (~true).any()) else 0.0
    bacc = 0.5 * (rec + (tn / (tn + fp) if tn + fp else 0.0))
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou, "mcc": mcc,
            "balanced_accuracy": bacc}


def oracle_best_cluster(labels, true_bool, k: int) -> dict:
    """Upper bound: best single cluster (or best union of up to 2 clusters) w.r.t. labels."""
    best = {"f1": 0.0}
    labels = np.asarray(labels)
    for r in (1, 2):
        for comb in itertools.combinations(range(k), r):
            m = binary_metrics(np.isin(labels, comb), true_bool)
            if m["f1"] > best["f1"]:
                best = dict(m, clusters=list(comb))
    return {f"oracle_{k_}": v for k_, v in best.items()}


def external_metrics(labels, classes) -> dict:
    return {"ari": float(adjusted_rand_score(classes, labels)),
            "nmi": float(normalized_mutual_info_score(classes, labels)),
            "homogeneity": float(homogeneity_score(classes, labels)),
            "completeness": float(completeness_score(classes, labels)),
            "v_measure": float(v_measure_score(classes, labels))}


def hc_presence_map(idx, is_hc, shape2d, min_voxels: int = 2):
    """Map of traces with >= min_voxels HC voxels inside the reference band."""
    count = np.zeros(shape2d, np.int32)
    seen = np.zeros(shape2d, bool)
    np.add.at(count, (idx[:, 0], idx[:, 1]), is_hc.astype(np.int32))
    seen[idx[:, 0], idx[:, 1]] = True
    return count >= min_voxels, seen


def stability(label_sets: list) -> dict:
    if len(label_sets) < 2:
        return {"stability_ari_mean": np.nan, "stability_ari_std": np.nan}
    v = [adjusted_rand_score(a, b) for a, b in itertools.combinations(label_sets, 2)]
    return {"stability_ari_mean": float(np.mean(v)), "stability_ari_std": float(np.std(v))}
