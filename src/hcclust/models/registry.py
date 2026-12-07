"""Method registry: config key -> class, display labels and families."""
from __future__ import annotations

from .autoencoders import DEC, AEKMeans, CAEKMeans, VAEGMM
from .conventional import (AgglomerativeClusterer, FCMClusterer, GMMClusterer, KMeansClusterer,
                           PCAKMeansClusterer, SOMClusterer)
from .graph_density import DBSCANClusterer

REGISTRY = {
    "kmeans": KMeansClusterer,
    "gmm": GMMClusterer,
    "fcm": FCMClusterer,
    "som": SOMClusterer,
    "agglomerative": AgglomerativeClusterer,
    "dbscan": DBSCANClusterer,
    "pca_kmeans": PCAKMeansClusterer,
    "ae_kmeans": AEKMeans,
    "cae_kmeans": CAEKMeans,
    "vae_gmm": VAEGMM,
    "dec": DEC,
}

METHOD_LABELS = {
    "kmeans": "K-Means",
    "gmm": "GMM",
    "fcm": "FCM",
    "som": "SOM",
    "agglomerative": "Ward-HC",
    "dbscan": "DBSCAN",
    "pca_kmeans": "PCA+K-Means",
    "ae_kmeans": "AE+K-Means",
    "cae_kmeans": "CAE+K-Means",
    "vae_gmm": "VAE+GMM",
    "dec": "IDEC",  # DEC clustering loss + reconstruction loss (Guo et al., 2017)
}


def build_method(key: str, n_clusters: int, seed: int, params: dict, **extra):
    cls = REGISTRY[key]
    p = {k: v for k, v in (params or {}).items() if k not in ("enabled", "label", "family", "input")}
    obj = cls(n_clusters, seed, **p, **extra)
    if params and params.get("input"):
        obj.input_kind = params["input"]
    return obj
