import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from hcclust.evaluation.metrics import (binary_metrics, hc_cluster_id, hc_presence_map, internal_metrics,
                                        oracle_best_cluster, stability)
from hcclust.evaluation.stats import friedman_nemenyi
from hcclust.models import build_method

FAST_AE = {"latent_dim": 4, "hidden": [32, 16], "channels": [8, 16], "epochs": 3, "batch_size": 128,
           "lr": 1e-3, "patience": 3}


def _blobs(n=900, d=6, k=3, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=6, size=(k, d))
    y = rng.integers(0, k, n)
    return (c[y] + rng.normal(size=(n, d))).astype(np.float32), y


@pytest.mark.parametrize("name", ["kmeans", "gmm", "fcm", "som", "agglomerative", "dbscan"])
def test_conventional_recover_blobs(name):
    X, y = _blobs()
    params = {"input": "point", "grid": [5, 5], "epochs": 10, "max_fit": 600}
    m = build_method(name, 3, 0, params).fit(X)
    assert adjusted_rand_score(y, m.predict(X)) > 0.9


@pytest.mark.parametrize("name", ["pca_kmeans", "ae_kmeans", "cae_kmeans", "vae_gmm", "dec"])
def test_window_methods_run_and_are_deterministic(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3, 13)).astype(np.float32)
    p = dict(FAST_AE, input="window", max_epochs_dec=2, n_components=4)
    l1 = build_method(name, 4, 7, p).fit(X).predict(X)
    l2 = build_method(name, 4, 7, p).fit(X).predict(X)
    assert l1.shape == (600,) and l1.max() < 4
    np.testing.assert_array_equal(l1, l2)


def test_binary_and_oracle_metrics():
    true = np.array([1, 1, 0, 0, 1, 0], bool)
    m = binary_metrics(true, true)
    assert m["f1"] == 1.0 and m["iou"] == 1.0 and m["mcc"] == 1.0
    lab = np.array([2, 2, 0, 1, 2, 1])
    assert oracle_best_cluster(lab, true, 3)["oracle_f1"] == 1.0


def test_hc_rule_and_presence_map():
    lab = np.repeat([0, 1, 2], 10)
    dhi = np.r_[np.zeros(10), np.ones(10) * 5, np.ones(10)]
    assert hc_cluster_id(lab, dhi, 3) == 1
    idx = np.array([[0, 0, 5], [0, 0, 6], [1, 1, 5]])
    pres, seen = hc_presence_map(idx, np.array([True, True, True]), (2, 2), min_voxels=2)
    assert pres[0, 0] and not pres[1, 1] and seen.sum() == 2


def test_stability_and_friedman():
    a = np.array([0, 0, 1, 1])
    assert stability([a, 1 - a])["stability_ari_mean"] == 1.0
    rows = [{"dataset": "d", "seed": s, "method": m, "v": v + 0.01 * s}
            for s in range(5) for m, v in [("A", 0.9), ("B", 0.5), ("C", 0.1)]]
    res = friedman_nemenyi(pd.DataFrame(rows), ["dataset", "seed"], "method", "v")
    assert res["avg_ranks"]["A"] == 1.0 and res["p_value"] < 0.05


def test_dbscan_eps_tuned_to_k_and_deterministic():
    X, y = _blobs(n=1200, d=5, k=4, seed=3)
    l1 = build_method("dbscan", 4, 5, {"input": "point"}).fit(X)
    l2 = build_method("dbscan", 4, 5, {"input": "point"}).fit(X)
    np.testing.assert_array_equal(l1.predict(X), l2.predict(X))
    d = l1.diagnostics()
    assert d["dbscan_reached_k"] and d["dbscan_raw_clusters"] >= 4
    assert np.unique(l1.predict(X)).size == 4
    assert adjusted_rand_score(y, l1.predict(X)) > 0.9


def test_internal_metrics_tiny_cluster_missed_by_subsample():
    # one large cluster + 2 outliers: a 100-point random subsample usually holds a single label
    X, _ = _blobs(n=2000, d=3, k=1)
    lab = np.zeros(len(X), int)
    lab[[5, 1500]] = 1
    from sklearn.metrics import silhouette_score
    m = internal_metrics(X, lab, sample=100, seed=0)
    assert np.isfinite(m["silhouette"]) and np.isclose(m["silhouette"], silhouette_score(X, lab))
    # an ordinary case keeps the sampled value (identical to before the fallback existed)
    Xb, yb = _blobs()
    assert np.isclose(internal_metrics(Xb, yb, sample=300, seed=3)["silhouette"],
                      silhouette_score(Xb, yb, sample_size=300, random_state=3))
