import numpy as np

from hcclust.attributes import compute_attributes, inst_frequency, analytic, ricker, spectral_magnitude

DT = 0.004
CFG = {"list": ["amplitude", "envelope", "cos_phase", "inst_freq", "inst_bandwidth", "rms_amplitude",
                "sweetness", "rel_ai", "spec_low", "spec_high", "spec_ratio"],
       "smooth_s": 0.02, "rms_window_s": 0.028, "rel_ai_lowcut_s": 0.2, "spec_low_hz": 12,
       "spec_high_hz": 40, "spec_sigma_frac": 0.25}


def test_envelope_and_frequency_of_sinusoid():
    t = np.arange(500) * DT
    x = np.cos(2 * np.pi * 25 * t)
    z = analytic(x)
    mid = slice(100, 400)
    np.testing.assert_allclose(np.abs(z)[mid], 1.0, atol=0.02)
    f = inst_frequency(z, DT, 5)
    np.testing.assert_allclose(f[mid], 25.0, atol=0.3)


def test_spectral_magnitude_selectivity():
    t = np.arange(512) * DT
    lo = np.cos(2 * np.pi * 12 * t)
    a12 = spectral_magnitude(lo, DT, 12, 0.25)[100:400].mean()
    a40 = spectral_magnitude(lo, DT, 40, 0.25)[100:400].mean()
    assert a12 > 10 * a40


def test_compute_attributes_shapes_nan_and_scale_invariance():
    rng = np.random.default_rng(0)
    w, _ = ricker(30, DT)
    amp = np.stack([np.convolve(rng.normal(size=200), w, "same") for _ in range(6)]).reshape(2, 3, 200)
    amp[0, 0] = np.nan
    a1 = compute_attributes(amp, DT, CFG)
    a2 = compute_attributes(amp * 1000.0, DT, CFG)
    for n in CFG["list"]:
        assert a1[n].shape == amp.shape
        assert np.isnan(a1[n][0, 0]).all()
        np.testing.assert_allclose(np.nan_to_num(a1[n]), np.nan_to_num(a2[n]), rtol=1e-4, atol=1e-5)
    assert np.nanmin(a1["envelope"]) >= 0
    assert np.nanmax(np.abs(a1["cos_phase"])) <= 1.0 + 1e-6
