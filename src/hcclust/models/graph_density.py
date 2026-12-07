"""DBSCAN as a conventional clusterer with a fixed number of clusters k.

:class:`DBSCANClusterer` — DBSCAN (Ester et al., 1996). DBSCAN has no k; ``eps`` is chosen from
  a grid (quantiles of the ``min_samples``-th neighbour distance) as the value whose partition has
  at least k clusters with the fewest noise points; the k largest clusters are kept and the
  remaining points (noise and small clusters) are assigned to the nearest kept core point.
It is fitted on a seed-dependent subsample of the training voxels; new voxels are labelled by a
k-NN vote on the fitted points (as for Ward-HC). ``diagnostics()`` (saved with the predictions) gives the
selected eps and min_samples.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from .conventional import BaseClusterer, _flat, _subsample


# =============================================================================== DBSCAN
class DBSCANClusterer(BaseClusterer):
    def fit(self, X):
        Xf = _subsample(_flat(X), int(self.params.get("max_fit", 10000)), self.rng).astype(np.float32)
        n, d = Xf.shape
        # min_samples grid: 2·dim (Sander et al., 1998), dim, dim/2 (>= 4); eps grid per value
        ms_grid = self.params.get("min_samples_grid") or sorted({2 * d, d, max(4, d // 2)}, reverse=True)
        n_graph = int(min(n - 1, self.params.get("graph_neighbors", 150)))
        nn = NearestNeighbors(n_neighbors=n_graph).fit(Xf)
        dist, idx = nn.kneighbors()                       # excludes the point itself
        G = sparse.csr_matrix((dist.ravel().astype(np.float64) + 1e-12,
                               (np.repeat(np.arange(n), n_graph), idx.ravel())), shape=(n, n))
        G = G.maximum(G.T).tocsr()                        # symmetric neighbourhood graph
        q = np.linspace(*self.params.get("eps_quantiles", [0.02, 0.995]), int(self.params.get("n_eps", 30)))
        cap = float(np.quantile(dist[:, -1], 0.9))       # beyond this the truncated graph is incomplete
        self.grid_ = []
        for ms in ms_grid:
            kd = dist[:, int(ms) - 2]                     # min_samples counts the point itself
            for eps in np.unique(np.minimum(np.quantile(kd, q), cap)):
                db = DBSCAN(eps=float(eps), min_samples=int(ms), metric="precomputed").fit(G)
                lab = db.labels_.astype(np.int32)
                core = np.zeros(n, bool)
                core[db.core_sample_indices_] = True
                self.grid_.append({"eps": float(eps), "min_samples": int(ms), "labels": lab, "core": core,
                                   "n_clusters": int(lab.max() + 1), "noise_frac": float(np.mean(lab < 0))})
        self.Xs_ = Xf
        return self._select(self.k)

    def _select(self, k):
        self.k = int(k)
        ok = [g for g in self.grid_ if g["n_clusters"] >= self.k]
        if ok:  # fewest noise points, then fewest surplus clusters, then the larger min_samples
            g = min(ok, key=lambda g: (g["noise_frac"], g["n_clusters"], -g["min_samples"]))
        else:   # cannot reach k clusters: most clusters available
            g = max(self.grid_, key=lambda g: (g["n_clusters"], -g["noise_frac"]))
        self.min_samples_ = g["min_samples"]
        lab, core = g["labels"], g["core"]
        sizes = np.bincount(lab[lab >= 0], minlength=max(g["n_clusters"], 1))
        keep = np.argsort(-sizes)[: self.k]
        remap = np.full(max(g["n_clusters"], 1), -1, np.int32)
        remap[keep] = np.arange(keep.size)
        new = np.where(lab >= 0, remap[np.maximum(lab, 0)], -1)
        anchor = core & (new >= 0)
        if not anchor.any():
            anchor = new >= 0
        if (new < 0).any() and anchor.any():  # noise + small clusters -> nearest kept core point
            nn = NearestNeighbors(n_neighbors=1).fit(self.Xs_[anchor])
            j = nn.kneighbors(self.Xs_[new < 0], return_distance=False)[:, 0]
            new[new < 0] = new[anchor][j]
        new[new < 0] = 0
        self.labels_ = new
        self.knn_ = KNeighborsClassifier(n_neighbors=int(self.params.get("knn", 15)), n_jobs=-1).fit(self.Xs_, new)
        self.selected_ = {"eps": g["eps"], "raw_clusters": g["n_clusters"], "raw_noise_frac": g["noise_frac"],
                          "kept_frac_before_reassign": float(np.mean(np.isin(lab, keep) & (lab >= 0))),
                          "reached_k": bool(g["n_clusters"] >= self.k)}
        return self

    def recluster(self, X, k):
        return self._select(k)

    def predict(self, X):
        return self.knn_.predict(_flat(X))

    def diagnostics(self):
        return {f"dbscan_{a}": v for a, v in self.selected_.items()} | {"dbscan_min_samples": self.min_samples_}

    def n_parameters(self):
        return int(self.Xs_.size)

    def state(self):
        return {"subsample": self.Xs_, "labels": self.labels_, **self.selected_, "min_samples": self.min_samples_}
