"""Effect sizes / TOST, per-dataset Friedman, well-bootstrap oracle, bright zone, manifest helpers."""
import numpy as np
import pandas as pd

from hcclust.evaluation.effects import effect_sizes, paired_effect, per_dataset_tests
from hcclust.evaluation.metrics import oracle_best_cluster
from hcclust.f3_reference import bright_zone
from hcclust.manifest import environment_lock
from hcclust.volve_wells import _combos, _oracle_from_counts


def test_paired_effect_verdicts():
    rng = np.random.default_rng(0)
    b = rng.uniform(0.6, 0.8, 5)
    assert paired_effect(b + 0.10 + rng.normal(0, 0.005, 5), b)["verdict"] == "higher"
    assert paired_effect(b - 0.10 + rng.normal(0, 0.005, 5), b)["verdict"] == "lower"
    eq = paired_effect(b + rng.normal(0, 0.004, 5), b, margin=0.05)
    assert eq["verdict"].startswith("equivalent") and eq["p_tost"] < 0.05
    noisy = paired_effect(b + np.array([0.2, -0.2, 0.15, -0.18, 0.01]), b, margin=0.05)
    assert noisy["verdict"] == "inconclusive"
    r = paired_effect(b + 0.1, b)  # identical differences: zero spread
    assert r["verdict"] == "higher" and r["wins"] == 5


def _metrics():
    rows = []
    for seed in range(5):
        for m, fam, v in (("kmeans", "conventional", 0.80), ("gmm", "conventional", 0.75),
                          ("dbscan", "conventional", 0.05), ("ae_kmeans", "autoencoder", 0.70),
                          ("cae_kmeans", "autoencoder", 0.78)):
            rows.append({"dataset": "f3", "method": m, "family": fam, "seed": seed, "f1": v + 0.01 * seed})
    return pd.DataFrame(rows)


def test_per_dataset_tests_and_family_rows():
    m = _metrics()
    t = per_dataset_tests(m, exclude=["dbscan"])["f3"]
    assert t["k"] == 4 and t["n_blocks"] == 5 and list(t["avg_ranks"])[0] == "kmeans"
    assert 0 <= t["kendall_w"] <= 1
    fams = dict(zip(m.method, m.family))
    e = effect_sizes(m, [["ae_kmeans", "kmeans"]], fams, exclude=["dbscan"]).set_index("kind")
    assert np.isclose(e.loc["matched pair", "mean_diff"], -0.10)
    assert np.isclose(e.loc["family median", "mean_diff"], 0.74 - 0.775)  # medians without DBSCAN
    assert np.isclose(e.loc["best of family (biased)", "mean_diff"], -0.02)


def test_bootstrap_oracle_matches_direct_computation():
    rng = np.random.default_rng(1)
    k, n = 6, 400
    lab = rng.integers(0, k, n)
    true = (lab == 2) | ((lab == 4) & (rng.random(n) < 0.5)) | (rng.random(n) < 0.05)
    counts = np.zeros((k, 2))
    np.add.at(counts, (lab, true.astype(int)), 1)
    direct = oracle_best_cluster(lab, true, k)["oracle_f1"]
    assert np.isclose(_oracle_from_counts(counts[None], _combos(k))[0], direct)


def test_bright_zone_finds_outside_patch():
    shape = (40, 40)
    mask = np.zeros(shape, bool)
    mask[10:30, 20:35] = True
    ii, jj = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
    idx = np.column_stack([ii.ravel(), jj.ravel(), np.zeros(1600, int)])
    dhi = np.where(mask.ravel(), 2.0, 0.0)
    patch = (ii.ravel() >= 12) & (ii.ravel() < 24) & (jj.ravel() < 8)  # bright, outside, not touching
    dhi[patch] = 2.5
    zone, bmap, thr, comps = bright_zone(dhi, idx, mask, 1, quantile=0.25, min_traces=10)
    assert zone.sum() == patch.sum() and len(comps) == 1 and not comps[0]["touches_outline"]
    assert not (zone & mask).any()


def test_environment_lock_pins_installed_packages(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy>=1.0\npandas>=2.0  # comment\nnot-a-real-pkg-xyz>=1\n")
    lines, issues = environment_lock(tmp_path)
    assert any(s.startswith("numpy==") for s in lines) and any(s.startswith("pandas==") for s in lines)
    assert any("not-a-real-pkg-xyz" in i for i in issues)


def test_well_block_bootstrap_separates_signal_from_noise():
    from hcclust.volve_wells import well_block_bootstrap
    rng = np.random.default_rng(0)
    well = np.repeat(np.arange(12), 50)
    true = rng.random(well.size) < 0.4
    perfect = true.astype(int)                      # cluster 1 = exactly the HC voxels
    noise = rng.integers(0, 4, well.size)            # unrelated to the labels
    bs = well_block_bootstrap(true, well, {"perfect": [(perfect, 2)], "noise": [(noise, 4), (noise[::-1], 4)]},
                              n_boot=400, seed=0)
    b = bs.set_index("method")
    assert np.isclose(b.loc["perfect", "oracle_f1"], 1.0) and b.loc["perfect", "diff_ci_low"] > 0
    assert b.loc["noise", "n_seeds"] == 2 and b.loc["noise", "diff_ci_low"] < 0.05
    p = true.mean()
    assert np.isclose(b.loc["__baseline__", "oracle_f1"], 2 * p / (1 + p))
    assert int(b.n_wells.iloc[0]) == 12 and int(b.n_voxels.iloc[0]) == well.size
    again = well_block_bootstrap(true, well, {"perfect": [(perfect, 2)]}, n_boot=400, seed=0)
    assert np.isclose(again.set_index("method").loc["__baseline__", "ci_low"], b.loc["__baseline__", "ci_low"])


def test_parent_wells_group_sidetracks():
    from hcclust.volve_wells import parent_well, parent_well_ids
    names = {"15/9-19 A": "15/9-19", "15/9-19BT2": "15/9-19", "15/9-F-1": "15/9-F-1", "15/9-F-1 C": "15/9-F-1",
             "15/9-F-11 T2": "15/9-F-11", "F-11B": "F-11", "F-15D": "F-15", "unnamed": "unnamed"}
    assert {n: parent_well(n) for n in names} == names
    ref = {"wells": [{"name": n} for n in ("F-1", "F-1A", "F-11A", "F-4", "F-11T2")]}
    ids = parent_well_ids(ref, np.array([0, 1, 1, 2, 3, 4]))
    assert ids[0] == ids[1] == ids[2] and ids[3] == ids[5] and len(set(ids.tolist())) == 3
