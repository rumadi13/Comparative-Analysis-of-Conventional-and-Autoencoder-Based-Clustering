"""k-NN vote reuse across k, cross-k summaries, DHI-threshold helpers, attribute autoencoder."""
import numpy as np
import pandas as pd
import torch

from hcclust.attribute_ae import compare_to_attributes
from hcclust.dhi_baseline import otsu_threshold
from hcclust.k_cross import KnnVote, _labels_at, cell_label, kendall_w, paired, summary
from hcclust.models import build_method
from hcclust.models.autoencoders import MLPAE, train_autoencoder


def _blobs(n=3000, d=5, seed=0):
    rng = np.random.default_rng(seed)
    C = rng.normal(scale=4.0, size=(8, d))
    return (C[rng.integers(0, 8, n)] + rng.normal(size=(n, d))).astype(np.float32)


def test_knn_vote_matches_predict_for_every_k():
    X = _blobs()
    Xq = {"eval": _blobs(800, seed=1), "band": _blobs(500, seed=2), "empty": np.zeros((0, 5), np.float32)}
    params = {"agglomerative": {"max_fit": 1500, "knn": 15},
              "dbscan": {"max_fit": 1200, "graph_neighbors": 60, "n_eps": 12, "knn": 15}}
    for alg, p in params.items():
        model = build_method(alg, 6, 0, p)
        if alg != "agglomerative":
            model.fit(X)
        voter = KnnVote()
        for k in (3, 5, 8):
            labs, _ = _labels_at(model, k, X, Xq, voter)
            for s in ("eval", "band"):
                assert np.array_equal(labs[s], model.predict(Xq[s])), (alg, k, s)
            assert len(labs["empty"]) == 0
        assert set(voter.neigh) == {"eval", "band"}  # neighbour lists computed once


def test_otsu_separates_two_modes():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 5000), rng.normal(8, 1, 1000)])
    t = otsu_threshold(x)
    assert 2.0 < t < 6.0


def test_kendall_w_extremes():
    same = pd.DataFrame({k: [1, 2, 3, 4] for k in range(5)})
    assert np.isclose(kendall_w(same), 1.0)
    opposite = pd.DataFrame({0: [1, 2, 3, 4], 1: [4, 3, 2, 1]})
    assert np.isclose(kendall_w(opposite), 0.0)


def _kdf():
    rows = []
    for seed in range(5):
        for k in range(3, 11):
            rows.append({"dataset": "f3", "cell": "kmeans", "source": "main", "seed": seed, "k": k,
                         "f1": 0.5 + 0.02 * k})
            rows.append({"dataset": "f3", "cell": "ae__agglomerative", "source": "ablation", "seed": seed, "k": k,
                         "f1": 0.6 + 0.02 * k + 0.001 * seed})
    return pd.DataFrame(rows)


def test_cross_k_summary_and_pairing():
    df = _kdf()
    s = summary(df, "f3", "f1", (4, 10), 6)
    assert s.index[0] == "ae__agglomerative" and s.loc["kmeans", "best_k"] == 10
    assert np.isclose(s.loc["kmeans", "range_mean"], 0.5 + 0.02 * 7)
    r = paired(df, "f3", "f1", "ae__agglomerative", "kmeans")
    assert r["wins"] == 5 and r["k_above"] == r["n_k"] == 7 and r["ci_low"] > 0
    assert cell_label("ae__agglomerative") == "AE × Ward-HC" and cell_label("kmeans") == "K-Means"


def test_attribute_autoencoder_and_comparison():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 2))
    X = np.tanh(Z @ rng.normal(size=(2, 11))).astype(np.float32)
    torch.manual_seed(0)
    net = MLPAE((11,), 2, (16, 8))
    h = train_autoencoder(net, X, {"epochs": 40, "batch_size": 128, "lr": 3e-3, "patience": 5,
                                   "min_rel_delta": 1e-3}, seed=0)
    assert h["epochs_run"] >= 1 and np.isfinite(h["best_val_loss"])
    rec = net(torch.from_numpy(X[:5]))[0]
    assert tuple(rec.shape) == (5, 11)
    rows = [{"dataset": "f3", "representation": r, "latent_dim": d, "algorithm": "kmeans", "seed": s, "f1": v + 0.01 * s}
            for s in range(5) for r, d, v in (("attributes", 11, 0.8), ("ae_attr", 5, 0.7), ("pca_attr", 5, 0.8))]
    c = compare_to_attributes(pd.DataFrame(rows), "f3", "f1").set_index("representation")
    assert np.isclose(c.loc["ae_attr", "mean_diff"], -0.1) and c.loc["ae_attr", "wins"] == 0
    assert np.isclose(c.loc["pca_attr", "mean_diff"], 0.0)
