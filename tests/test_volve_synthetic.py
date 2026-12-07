import os

import numpy as np
import pytest

from conftest import DATA_ROOT
from hcclust.attributes import ricker
from hcclust.data.volve_synthetic import synthetic_trace


def test_synthetic_trace_snr():
    rng = np.random.default_rng(0)
    ai = np.r_[np.full(200, 6e6), np.full(200, 7e6), np.full(200, 5.5e6)]
    w, _ = ricker(25, 0.004)
    clean, r = synthetic_trace(ai, w, None, rng)
    noisy, _ = synthetic_trace(ai, w, 10.0, rng)
    assert np.count_nonzero(r) == 2
    snr = 20 * np.log10(np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean((noisy - clean) ** 2)))
    assert abs(snr - 10.0) < 0.5


@pytest.mark.skipif(not os.path.isdir(os.path.join(DATA_ROOT, "../Volve/well_logs/LAS")),
                    reason="Volve LAS files (datasets.volve.synthetic.las_glob) not available")
def test_build_volve_synthetic():
    from hcclust.config import load_config
    from hcclust.data.volve_synthetic import build_volve_synthetic
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "quick.yaml"))
    amp, lab, t, meta = build_volve_synthetic(DATA_ROOT, cfg["datasets"]["volve"], 10.0)
    assert amp.shape == lab.shape and amp.shape[2] == t.size
    assert set(np.unique(lab)) <= {-1, 0, 1, 2} and (lab == 2).any()
    assert meta["pseudo_sonic"]["r2"] > 0.5
