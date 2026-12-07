"""Representation x algorithm ablation: cell mapping and statistics."""
import numpy as np
import pandas as pd

from hcclust.ablation import (POOLED, ablation_summary, ablation_tests, best_cell, detection_label,
                              existing_method, min_wilcoxon_p)


def test_existing_cells_map_to_main_methods():
    assert existing_method("attributes", "gmm") == "gmm"
    assert existing_method("ae", "kmeans") == "ae_kmeans"
    assert existing_method("cae", "kmeans") == "cae_kmeans"
    assert existing_method("vae", "gmm") == "vae_gmm"
    assert existing_method("pca", "kmeans") == "pca_kmeans"
    assert existing_method("ae", "gmm") is None and existing_method("vae", "kmeans") is None


def test_ablation_tests_detect_representation_effect():
    rng = np.random.default_rng(0)
    rows = []
    for ds in ("f3", "volve"):
        for seed in range(5):
            for alg in ("kmeans", "gmm", "fcm"):
                for rep, shift in (("attributes", 0.0), ("ae", 0.2), ("vae", 0.1)):
                    v = 0.4 + shift + rng.normal(scale=0.01)
                    rows.append({"dataset": ds, "seed": seed, "algorithm": alg, "representation": rep,
                                 "f1": v, "oracle_f1": v, "silhouette": 0.1, "stability_ari_mean": 0.5})
    res = ablation_tests(pd.DataFrame(rows))
    det = res[POOLED]
    assert det["representation"]["p_value"] < 1e-6
    assert min(det["representation"]["avg_ranks"], key=det["representation"]["avg_ranks"].get) == "ae"
    assert det["latent_vs_attributes"]["ae"]["median_diff"] > 0.15


def _grid(f3_shift, volve_shift, seeds=5):
    rng = np.random.default_rng(1)
    rows = []
    for ds, shift in (("f3", f3_shift), ("volve", volve_shift)):
        for seed in range(seeds):
            for alg in ("kmeans", "gmm", "agglomerative"):
                for rep in ("attributes", "ae"):
                    v = 0.5 + (shift.get((rep, alg), 0.0)) + rng.normal(scale=0.005)
                    rows.append({"dataset": ds, "seed": seed, "algorithm": alg, "representation": rep, "f1": v,
                                 "oracle_f1": v, "silhouette": 0.1, "stability_ari_mean": 0.9 if rep == "attributes" else 0.3,
                                 "hc_volume_frac": 0.1})
    return pd.DataFrame(rows)


def test_per_dataset_tests_and_best_cell():
    df = _grid({("ae", "agglomerative"): 0.3}, {("ae", "kmeans"): 0.05, ("ae", "gmm"): 0.05, ("ae", "agglomerative"): 0.05})
    res = ablation_tests(df)
    assert {detection_label("f3"), detection_label("volve"), POOLED} <= set(res)
    bc = res[detection_label("f3")]["best_cell"]
    assert bc["best"] == ["ae", "agglomerative"] and bc["best_main_method"] is not None
    assert bc["wins"] == bc["n"] == 5 and bc["mean_diff"] > 0.25
    assert np.isclose(bc["p_value"], min_wilcoxon_p(5))
    w = res[detection_label("f3")]["latent_vs_attributes"]["ae"]
    assert w["wins"] >= 5 and w["n"] == 15  # 5 shifted pairs + chance wins in the tied cells


def test_best_cell_skips_degenerate_cells():
    df = _grid({("ae", "agglomerative"): 0.3}, {})
    df.loc[(df.representation == "ae") & (df.algorithm == "agglomerative"), "hc_volume_frac"] = 0.99
    bc = best_cell(df[df.dataset == "f3"], "f1")
    assert bc["best"] != ["ae", "agglomerative"]


def test_summary_flags_latent_best_and_stability():
    df = _grid({("ae", "agglomerative"): 0.3}, {})
    S = ablation_summary(df)
    assert S["latent_best_f3"] is True
    assert "ae" in S["less_stable"] or S["stability_diff"]["ae"] < 0
    assert min_wilcoxon_p(5) == 0.0625
