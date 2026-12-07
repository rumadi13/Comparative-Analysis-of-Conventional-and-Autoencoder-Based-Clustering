"""Conventional clustering baselines with a common fit/predict/embed interface.

K-Means, Gaussian mixture, fuzzy c-means, self-organising map (two-level SOM + Ward),
agglomerative Ward (fitted on a subsample, extended with k-NN), and PCA + K-Means on
waveform windows (the linear counterpart of the autoencoders).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier


def _subsample(X, n, rng):
    if n is None or X.shape[0] <= n:
        return X
    return X[rng.choice(X.shape[0], n, replace=False)]


def _flat(X):
    return X.reshape(X.shape[0], -1)


class BaseClusterer:
    family = "conventional"
    input_kind = "point"

    def __init__(self, n_clusters: int, seed: int = 0, **params):
        self.k = int(n_clusters)
        self.seed = int(seed)
        self.params = params
        self.history: dict = {}
        self.rng = np.random.default_rng(seed)

    def embed(self, X):
        return _flat(X)

    def recluster(self, X, k):
        self.k = int(k)
        self.rng = np.random.default_rng(self.seed)
        return self.fit(X)

    def n_parameters(self) -> int:
        return 0

    def state(self) -> dict:
        return {}


class KMeansClusterer(BaseClusterer):
    def fit(self, X):
        self.model = KMeans(self.k, n_init=self.params.get("n_init", 10),
                            max_iter=self.params.get("max_iter", 300), random_state=self.seed)
        self.model.fit(_subsample(_flat(X), self.params.get("max_fit"), self.rng))
        return self

    def predict(self, X):
        return self.model.predict(_flat(X))

    def n_parameters(self):
        return int(self.model.cluster_centers_.size)

    def state(self):
        return {"centers": self.model.cluster_centers_}


class GMMClusterer(BaseClusterer):
    def fit(self, X):
        self.model = GaussianMixture(self.k, covariance_type=self.params.get("covariance_type", "full"),
                                     n_init=self.params.get("n_init", 3),
                                     reg_covar=self.params.get("reg_covar", 1e-4),
                                     max_iter=self.params.get("max_iter", 300),
                                     random_state=self.seed)
        self.model.fit(_subsample(_flat(X), self.params.get("max_fit"), self.rng))
        return self

    def predict(self, X):
        return self.model.predict(_flat(X))

    def n_parameters(self):
        m = self.model
        return int(m.means_.size + m.covariances_.size + m.weights_.size)

    def state(self):
        return {"means": self.model.means_, "covariances": self.model.covariances_,
                "weights": self.model.weights_}


class FCMClusterer(BaseClusterer):
    """Fuzzy c-means (Bezdek, 1981) with k-means++ initialisation."""

    def fit(self, X):
        Xf = _subsample(_flat(X), self.params.get("max_fit", 30000), self.rng).astype(np.float64)
        m = float(self.params.get("m", 2.0))
        tol = float(self.params.get("tol", 1e-5))
        C, _ = kmeans_plusplus(Xf, self.k, random_state=self.seed)
        obj = []
        U = self._memberships(Xf, C, m)
        for it in range(int(self.params.get("max_iter", 200))):
            Um = U ** m
            C = (Um.T @ Xf) / Um.sum(0)[:, None]
            U_new = self._memberships(Xf, C, m)
            d2 = self._d2(Xf, C)
            obj.append(float(np.sum((U_new ** m) * d2)))
            if np.max(np.abs(U_new - U)) < tol:
                U = U_new
                break
            U = U_new
        self.centers_, self.m_ = C, m
        self.history = {"objective": obj, "n_iter": len(obj)}
        return self

    @staticmethod
    def _d2(X, C):
        return np.maximum(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), 1e-12)

    def _memberships(self, X, C, m):
        d2 = self._d2(X, C)
        inv = d2 ** (-1.0 / (m - 1.0))
        return inv / inv.sum(1, keepdims=True)

    def predict_proba(self, X):
        out = []
        Xf = _flat(X).astype(np.float64)
        for s in range(0, Xf.shape[0], 50000):
            out.append(self._memberships(Xf[s:s + 50000], self.centers_, self.m_))
        return np.vstack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def n_parameters(self):
        return int(self.centers_.size)

    def state(self):
        return {"centers": self.centers_, "m": self.m_}


class SOMClusterer(BaseClusterer):
    """Batch self-organising map + Ward clustering of prototypes (Vesanto & Alhoniemi, 2000)."""

    def fit(self, X):
        Xf = _subsample(_flat(X), self.params.get("max_fit", 60000), self.rng).astype(np.float32)
        gx, gy = self.params.get("grid", [10, 10])
        epochs = int(self.params.get("epochs", 25))
        s0 = float(self.params.get("sigma0", max(gx, gy) / 2.0))
        s1 = float(self.params.get("sigma_end", 0.7))
        pos = np.array([(a, b) for a in range(gx) for b in range(gy)], dtype=np.float32)
        gd2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        W = Xf[self.rng.choice(Xf.shape[0], gx * gy, replace=False)].copy()
        qe = []
        for e in range(epochs):
            sigma = s0 * (s1 / s0) ** (e / max(epochs - 1, 1))
            bmu, d = self._bmu(Xf, W)
            qe.append(float(np.mean(np.sqrt(d))))
            H = np.exp(-gd2[bmu] / (2 * sigma ** 2)).astype(np.float32)   # (n, nodes)
            W = (H.T @ Xf) / (H.sum(0)[:, None] + 1e-12)
        self.W_, self.grid_ = W, (gx, gy)
        self.node_cluster_ = AgglomerativeClustering(self.k, linkage="ward").fit_predict(W)
        self.history = {"quantization_error": qe}
        return self

    @staticmethod
    def _bmu(X, W):
        out_i, out_d = [], []
        w2 = (W ** 2).sum(1)
        for s in range(0, X.shape[0], 50000):
            x = X[s:s + 50000]
            d = (x ** 2).sum(1)[:, None] - 2 * x @ W.T + w2[None, :]
            out_i.append(d.argmin(1))
            out_d.append(np.maximum(d.min(1), 0))
        return np.concatenate(out_i), np.concatenate(out_d)

    def recluster(self, X, k):
        self.k = int(k)
        self.node_cluster_ = AgglomerativeClustering(self.k, linkage="ward").fit_predict(self.W_)
        return self

    def predict(self, X):
        bmu, _ = self._bmu(_flat(X).astype(np.float32), self.W_)
        return self.node_cluster_[bmu]

    def n_parameters(self):
        return int(self.W_.size)

    def state(self):
        return {"prototypes": self.W_, "grid": self.grid_, "node_cluster": self.node_cluster_}


class AgglomerativeClusterer(BaseClusterer):
    def fit(self, X):
        Xf = _flat(X)
        sub = self.rng.choice(Xf.shape[0], min(Xf.shape[0], int(self.params.get("max_fit", 8000))),
                              replace=False)
        self.Xs_ = Xf[sub]
        lab = AgglomerativeClustering(self.k, linkage=self.params.get("linkage", "ward")).fit_predict(self.Xs_)
        self.knn_ = KNeighborsClassifier(n_neighbors=int(self.params.get("knn", 15))).fit(self.Xs_, lab)
        return self

    def predict(self, X):
        return self.knn_.predict(_flat(X))

    def n_parameters(self):
        return int(self.Xs_.size)

    def state(self):
        return {"subsample": self.Xs_, "labels": self.knn_._y}


class PCAKMeansClusterer(BaseClusterer):
    input_kind = "window"

    def fit(self, X):
        Xf = _flat(X)
        self.pca = PCA(n_components=int(self.params.get("n_components", 8)), random_state=self.seed)
        Z = self.pca.fit_transform(_subsample(Xf, self.params.get("max_fit"), self.rng))
        self.km = KMeans(self.k, n_init=self.params.get("n_init", 10), random_state=self.seed).fit(Z)
        self.history = {"explained_variance_ratio": self.pca.explained_variance_ratio_.tolist()}
        return self

    def embed(self, X):
        return self.pca.transform(_flat(X))

    def recluster(self, X, k):
        self.k = int(k)
        self.km = KMeans(self.k, n_init=self.params.get("n_init", 10),
                         random_state=self.seed).fit(self.embed(X))
        return self

    def predict(self, X):
        return self.km.predict(self.embed(X))

    def n_parameters(self):
        return int(self.pca.components_.size + self.km.cluster_centers_.size)

    def state(self):
        return {"components": self.pca.components_, "mean": self.pca.mean_,
                "centers": self.km.cluster_centers_}
