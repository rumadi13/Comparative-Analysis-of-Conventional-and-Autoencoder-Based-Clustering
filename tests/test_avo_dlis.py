"""AVO attributes (two-term Shuey) and the DLIS CPI reader (Volve extensions)."""
import os
import zipfile

import numpy as np
import pytest

from conftest import DATA_ROOT
from hcclust.avo import AVO_NAMES, STACK_CH, avo_attributes, mean_sin2, shuey_fit, threshold_oracle


def test_mean_sin2_matches_numeric_average():
    th = np.deg2rad(np.linspace(3.0, 17.67, 20001))
    assert np.isclose(mean_sin2(3.0, 17.67), np.mean(np.sin(th) ** 2), atol=1e-6)
    assert mean_sin2(3.0, 17.67) < mean_sin2(17.67, 32.34) < mean_sin2(32.34, 47.0)


def test_shuey_fit_recovers_intercept_and_gradient():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(4, 50)), rng.normal(size=(4, 50))
    s2 = np.array([mean_sin2(3, 17.67), mean_sin2(17.67, 32.34), mean_sin2(32.34, 47)])
    stacks = A[None] + B[None] * s2[:, None, None]
    a, b = shuey_fit(stacks, s2)
    assert np.allclose(a, A) and np.allclose(b, B)


def test_avo_attributes_shapes_nan_and_far_near():
    nt = 64
    t = np.arange(nt)
    w = np.exp(-((t - 32) / 3.0) ** 2)
    near, far = 1.0 * w, 2.0 * w  # amplitude grows with angle (class III-like)
    stacks = np.stack([near, 1.5 * w, far])[:, None, None, :].repeat(2, axis=1)
    stacks[:, 1, 0, 5] = np.nan
    s2 = np.array([0.03, 0.18, 0.40])
    out = avo_attributes(stacks, 0.004, s2, 0.02, norm=1.0)
    assert set(AVO_NAMES + STACK_CH) <= set(out)
    assert all(v.shape == (2, 1, nt) and v.dtype == np.float32 for v in out.values())
    assert np.isnan(out["avo_intercept"][1, 0, 5]) and np.isfinite(out["avo_intercept"][0, 0, 5])
    assert out["far_near_env"][0, 0, 32] > 0.9 and out["avo_gradient"][0, 0, 32] > 0
    assert np.allclose(out["stack_far"][0, 0], far)


def test_threshold_oracle_finds_separating_rule_both_signs():
    v = np.r_[np.zeros(50), np.ones(50)]
    true = v > 0.5
    assert threshold_oracle(v, true)["f1"] == pytest.approx(1.0)
    r = threshold_oracle(-v, true)
    assert r["f1"] == pytest.approx(1.0) and r["sign"] == "<="


_CPI_ZIP = os.path.join(DATA_ROOT, "volve dataset", "Well logs", "05.PETROPHYSICAL INTERPRETATION.zip")


@pytest.mark.skipif(not os.path.exists(_CPI_ZIP), reason="Volve petrophysics archive not available")
def test_read_dlis_cpi_real_file():
    pytest.importorskip("dlisio")
    from hcclust.data.volve_real import read_dlis_cpi
    with zipfile.ZipFile(_CPI_ZIP) as z:
        data = z.read("05.PETROPHYSICAL INTERPRETATION/15_9-F-15 C/WLC_PETRO_COMPUTED_OUTPUT_1.DLIS")
    df, info = read_dlis_cpi(data)
    assert {"PHIF", "SW", "VSH"} <= set(df.columns)
    assert info["DEPTH_UNIT"] == "0.1 in"
    assert 2780 < df.index.min() < 2800 and 3220 < df.index.max() < 3240  # 1098000 .. 1272420 x 0.1 in
    assert np.isclose(np.median(np.diff(df.index.to_numpy())), 0.1524, atol=1e-6)
    assert np.nanmax(df.SW.to_numpy()) <= 1.0 and np.isnan(df.PHIF.to_numpy()).any()
