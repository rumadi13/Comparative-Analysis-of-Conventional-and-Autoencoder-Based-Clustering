"""Trace-wise seismic attributes (time axis = last axis).

All functions accept arrays of shape (..., n_t) and the sample interval ``dt`` in seconds.
Dead samples must be zero-filled by the caller (see :func:`compute_attributes`).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

# name -> (display name, symbol/definition, DHI relevance, reference)
ATTRIBUTE_INFO = {
    "amplitude": ("Amplitude", "x(t) / RMS(ROI)",
                  "Polarity and amplitude of reflections (bright/dim spots)", "Brown (2011)"),
    "envelope": ("Instantaneous amplitude", "A(t) = |x(t) + iH[x](t)|",
                 "Reflection strength; bright-spot DHI", "Taner et al. (1979)"),
    "cos_phase": ("Cosine of instantaneous phase", "cos φ(t)",
                  "Reflector continuity; flat spots and terminations", "Taner et al. (1979)"),
    "inst_freq": ("Instantaneous frequency", "f(t) = (1/2π) dφ/dt (A²-weighted)",
                  "Low-frequency shadows beneath gas", "Barnes (1993); Taner et al. (1979)"),
    "inst_bandwidth": ("Instantaneous bandwidth", "|d ln A/dt| / 2π",
                       "Absorption / attenuation", "Barnes (1993)"),
    "rms_amplitude": ("RMS amplitude", "√(mean x² over window)",
                      "Windowed amplitude anomaly", "Chopra & Marfurt (2007)"),
    "sweetness": ("Sweetness", "A(t) / √f(t)",
                  "Sand-prone, gas-charged intervals", "Hart (2008)"),
    "rel_ai": ("Relative acoustic impedance", "∫x dt (low-cut)",
               "Impedance contrast; lithology/fluid", "Latimer et al. (2000)"),
    "spec_low": ("Spectral magnitude (low)", "|x ⊛ g(f_low)|",
                 "Low-frequency energy anomalies", "Castagna et al. (2003)"),
    "spec_high": ("Spectral magnitude (high)", "|x ⊛ g(f_high)|",
                  "High-frequency energy loss below gas", "Castagna et al. (2003)"),
    "spec_ratio": ("Low/high spectral ratio", "ln(A_low / A_high)",
                   "Frequency-dependent attenuation (gas)", "Castagna et al. (2003)"),
}


def _smooth(x, n):
    n = max(1, int(n))
    return x if n <= 1 else uniform_filter1d(x, size=n, axis=-1, mode="nearest")


def analytic(x):
    return hilbert(x, axis=-1)


def inst_frequency(z, dt, smooth_n=5, eps=1e-12):
    """Envelope²-weighted instantaneous frequency from the central complex phase difference
    f[n] = arg(z[n+1] z*[n-1]) / (4π dt), which is exact for a pure tone (no finite-difference bias)."""
    f = np.empty(z.shape, dtype=np.float64)
    f[..., 1:-1] = np.angle(z[..., 2:] * np.conj(z[..., :-2])) / (4.0 * np.pi * dt)
    f[..., 0] = f[..., 1]
    f[..., -1] = f[..., -2]
    a2 = (z.real ** 2 + z.imag ** 2)
    num = _smooth(f * a2, smooth_n)
    den = _smooth(a2, smooth_n) + eps
    return np.clip(num / den, 0.0, 0.5 / dt)


def inst_bandwidth(env, dt, smooth_n=5, eps=1e-6):
    d = np.gradient(env, dt, axis=-1)
    return _smooth(np.abs(d) / (2.0 * np.pi * (env + eps * env.max() + eps)), smooth_n)


def rms_amplitude(x, n):
    return np.sqrt(np.maximum(_smooth(x * x, n), 0.0))


def relative_ai(x, dt, lowcut_n):
    r = np.cumsum(x, axis=-1) * dt
    return r - _smooth(r, lowcut_n)


def spectral_magnitude(x, dt, f0, sigma_frac=0.25):
    """Magnitude of a Gaussian (constant-Q, Morlet-like) band-pass analytic signal at f0."""
    n = x.shape[-1]
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    X = np.fft.fft(x, n=nfft, axis=-1)
    f = np.fft.fftfreq(nfft, dt)
    sig = max(sigma_frac * f0, 1e-3)
    g = np.exp(-0.5 * ((f - f0) / sig) ** 2) * (f > 0) * 2.0
    y = np.fft.ifft(X * g.astype(X.dtype), axis=-1)[..., :n]
    return np.abs(y).astype(np.float32)


def ricker(f_peak, dt, length_s=0.128):
    t = np.arange(-length_s / 2, length_s / 2 + dt / 2, dt)
    a = (np.pi * f_peak * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float64), t


def amplitude_rms(amp: np.ndarray) -> float:
    v = amp[~np.isnan(amp)]
    return float(np.sqrt(np.mean(v.astype(np.float64) ** 2))) if v.size else 1.0


def compute_attributes(amp: np.ndarray, dt: float, cfg: dict, names=None,
                       norm: float | None = None) -> dict:
    """Compute the configured attribute set for an amplitude array (..., n_t).

    NaN samples are treated as zero during filtering; NaNs are restored afterwards.
    Amplitude is normalised by ``norm`` (default: RMS of all valid samples) so that
    attributes are scale invariant across surveys; pass a global ``norm`` when the
    volume is processed in chunks.
    """
    names = list(names or cfg["list"])
    nan = np.isnan(amp)
    x = np.where(nan, 0.0, amp).astype(np.float64)
    rms_all = amplitude_rms(amp) if norm is None else norm
    x /= max(rms_all, 1e-12)
    sm = max(1, int(round(cfg.get("smooth_s", 0.02) / dt)))
    out = {}
    z = analytic(x)
    env = np.abs(z)
    need_f = any(n in names for n in ("inst_freq", "sweetness"))
    f = inst_frequency(z, dt, sm) if need_f else None
    for n in names:
        if n == "amplitude":
            v = x
        elif n == "envelope":
            v = env
        elif n == "cos_phase":
            v = np.cos(np.angle(z))
        elif n == "inst_freq":
            v = f
        elif n == "inst_bandwidth":
            v = inst_bandwidth(env, dt, sm)
        elif n == "rms_amplitude":
            v = rms_amplitude(x, max(1, int(round(cfg.get("rms_window_s", 0.028) / dt))))
        elif n == "sweetness":
            fmin = cfg.get("sweetness_fmin_hz", 5.0)
            v = env / np.sqrt(np.maximum(f, fmin))
        elif n == "rel_ai":
            v = relative_ai(x, dt, max(3, int(round(cfg.get("rel_ai_lowcut_s", 0.2) / dt))))
        elif n == "spec_low":
            v = spectral_magnitude(x, dt, cfg.get("spec_low_hz", 12.0), cfg.get("spec_sigma_frac", 0.25))
        elif n == "spec_high":
            v = spectral_magnitude(x, dt, cfg.get("spec_high_hz", 40.0), cfg.get("spec_sigma_frac", 0.25))
        elif n == "spec_ratio":
            lo = out.get("spec_low")
            hi = out.get("spec_high")
            if lo is None:
                lo = spectral_magnitude(x, dt, cfg.get("spec_low_hz", 12.0), cfg.get("spec_sigma_frac", 0.25))
            if hi is None:
                hi = spectral_magnitude(x, dt, cfg.get("spec_high_hz", 40.0), cfg.get("spec_sigma_frac", 0.25))
            e = float(cfg.get("spec_ratio_eps", 0.02))  # amplitudes are RMS-normalised
            v = np.log((lo + e) / (hi + e))
        else:
            raise KeyError(f"Unknown attribute '{n}'")
        v = np.asarray(v, dtype=np.float32)
        v[nan] = np.nan
        out[n] = v
    return out
