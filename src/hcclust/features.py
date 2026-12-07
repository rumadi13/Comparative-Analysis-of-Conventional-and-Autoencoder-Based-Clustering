"""Voxel sampling and feature extraction (point attribute vectors and waveform windows)."""
from __future__ import annotations

import numpy as np

LOG_EPS = 1e-2  # attributes are computed on RMS-normalised amplitude


def valid_center_mask(ds, h: int) -> np.ndarray:
    nt = ds.t.size
    k0, k1 = ds.analysis_k
    k0, k1 = max(k0, h), min(k1, nt - h)
    m = np.zeros(ds.shape, dtype=bool)
    m[:, :, k0:k1] = True
    fin = np.isfinite(ds.amp)
    m &= fin
    lo = np.zeros_like(m)
    hi = np.zeros_like(m)
    lo[:, :, h:] = fin[:, :, :-h] if h > 0 else fin
    hi[:, :, :nt - h] = fin[:, :, h:] if h > 0 else fin
    m &= lo & hi
    if ds.labels is not None:
        m &= ds.labels >= 0
    return m


def _filter_valid(idx, vmask):
    if idx.size == 0:
        return idx.reshape(0, 3).astype(np.int32)
    ok = vmask[idx[:, 0], idx[:, 1], idx[:, 2]]
    return idx[ok].astype(np.int32)


def build_sets(ds, vmask, fcfg: dict, display: dict, seed: int) -> dict:
    """Voxel index sets (n, 3) [i_il, j_xl, k_t] used for training, evaluation and maps."""
    rng = np.random.default_rng(seed)
    n_train, n_eval = int(fcfg["n_train"]), int(fcfg["n_eval"])
    sets = {}
    if ds.kind == "wells1d":
        real = ds.meta["trace_realization"]
        n_real = real.max() + 1
        train_tr = real < max(1, n_real // 2)
        pool_t = np.argwhere(vmask & train_tr[:, None, None])
        pool_e = np.argwhere(vmask & ~train_tr[:, None, None])
        if pool_e.size == 0:
            pool_e = pool_t
        sets["train"] = pool_t[rng.permutation(len(pool_t))[:n_train]].astype(np.int32)
        sets["eval"] = pool_e[rng.permutation(len(pool_e))[:n_eval]].astype(np.int32)
        r_disp = int(n_real // 2) if n_real > 1 else 0
        tr = np.nonzero(real == r_disp)[0]
        sets["panel"] = np.argwhere(vmask[tr]).astype(np.int32)
        sets["panel"][:, 0] = tr[sets["panel"][:, 0]]
        return sets

    flat = np.flatnonzero(vmask)
    pick = rng.choice(flat.size, size=min(flat.size, n_train + n_eval), replace=False)
    ijk = np.column_stack(np.unravel_index(flat[pick], vmask.shape)).astype(np.int32)
    sets["train"], sets["eval"] = ijk[:n_train], ijk[n_train:]
    ni, nx, nt = vmask.shape
    k0, k1 = ds.analysis_k
    ks = np.arange(k0, k1)
    for il in display.get("inlines", []):
        i = int(np.argmin(np.abs(ds.ils - il)))
        jj, kk = np.meshgrid(np.arange(nx), ks, indexing="ij")
        sets[f"inline_{int(ds.ils[i])}"] = _filter_valid(
            np.column_stack([np.full(jj.size, i), jj.ravel(), kk.ravel()]), vmask)
    for xl in display.get("crosslines", []):
        j = int(np.argmin(np.abs(ds.xls - xl)))
        ii, kk = np.meshgrid(np.arange(ni), ks, indexing="ij")
        sets[f"crossline_{int(ds.xls[j])}"] = _filter_valid(
            np.column_stack([ii.ravel(), np.full(ii.size, j), kk.ravel()]), vmask)
    for ts in display.get("time_slices", []):
        k = ds.k_of(ts)
        ii, jj = np.meshgrid(np.arange(ni), np.arange(nx), indexing="ij")
        sets[f"tslice_{int(round(ts * 1000))}"] = _filter_valid(
            np.column_stack([ii.ravel(), jj.ravel(), np.full(ii.size, k)]), vmask)
    hm = display.get("horizon_map")
    if hm and hm.get("name") in ds.horizons:  # map along an interpreted horizon (+ offset)
        g = ds.horizons[hm["name"]] + float(hm.get("offset_s", 0.0))
        ii, jj = np.nonzero(np.isfinite(g))
        kk = np.rint((g[ii, jj] - ds.t[0]) / ds.dt).astype(np.int64)
        ok = (kk >= 0) & (kk < nt)
        sets["horizon"] = _filter_valid(np.column_stack([ii[ok], jj[ok], kk[ok]]), vmask)
    ref = ds.reference or {}
    if ref.get("type") == "well_logs":  # labelled voxels along the well paths (order: well, MD)
        sets["wellpath"] = _filter_valid(ref["voxels"].astype(np.int64), vmask)
    if ref.get("type") == "polygon_window":
        hw = int(round(ref["half_window_s"] / ds.dt))
        kc = np.rint((ref["zref"] - ds.t[0]) / ds.dt).astype(int)
        for name, step, offs in (("band", ref["map_step"], np.arange(-hw, hw + 1)),
                                 ("surface", 1, np.array([0]))):
            ii, jj = np.meshgrid(np.arange(0, ni, step), np.arange(0, nx, step), indexing="ij")
            ii, jj = ii.ravel(), jj.ravel()
            I_ = np.repeat(ii, offs.size)
            J = np.repeat(jj, offs.size)
            K = (kc[ii, jj][:, None] + offs[None, :]).ravel()
            K = np.clip(K, 0, nt - 1)
            sets[name] = _filter_valid(np.column_stack([I_, J, K]), vmask)
    if ref.get("type") == "wells":
        rad = int(display.get("well_radius", 1))
        for w in ref["wells"]:
            i = int(np.rint(np.interp(w["il"], ds.ils, np.arange(ni))))
            j = int(np.rint(np.interp(w["xl"], ds.xls, np.arange(nx))))
            if not (0 <= i < ni and 0 <= j < nx) or not (ds.ils[0] <= w["il"] <= ds.ils[-1]):
                continue
            tw = w.get("t_window")
            kr = np.arange(ds.k_of(tw[0]), ds.k_of(tw[1]) + 1) if tw else ks
            pts = [(a, b, k) for a in range(max(0, i - rad), min(ni, i + rad + 1))
                   for b in range(max(0, j - rad), min(nx, j + rad + 1)) for k in kr]
            sets[f"well_{w['name']}"] = _filter_valid(np.asarray(pts, dtype=np.int64), vmask)
    return sets


class FeatureSpace:
    """Extracts and standardises point (attribute vector) and window (waveform) inputs."""

    def __init__(self, ds, attrs: dict, fcfg: dict, acfg: dict):
        self.ds, self.attrs = ds, attrs
        self.point_names = list(acfg["list"])
        self.log_names = set(acfg.get("log_transform", []))
        wc = fcfg["window"]
        self.channels = list(wc["channels"])
        self.h = int(round(wc["half_window_s"] / ds.dt))
        self.W = 2 * self.h + 1
        self.p_mean = self.p_std = self.w_mean = self.w_std = None

    def _tx(self, name, v):
        return np.log(np.maximum(v, 0) + LOG_EPS) if name in self.log_names else v

    def raw_points(self, idx):
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]
        return np.stack([self._tx(n, self.attrs[n][i, j, k]) for n in self.point_names],
                        axis=1).astype(np.float32)

    def raw_windows(self, idx):
        off = np.arange(-self.h, self.h + 1)
        i, j = idx[:, 0:1], idx[:, 1:2]
        k = idx[:, 2:3] + off[None, :]
        return np.stack([self._tx(c, self.attrs[c][i, j, k]) for c in self.channels],
                        axis=1).astype(np.float32)

    def fit(self, train_idx):
        p = self.raw_points(train_idx)
        self.p_mean, self.p_std = p.mean(0), p.std(0) + 1e-6
        w = self.raw_windows(train_idx)
        self.w_mean = w.mean(axis=(0, 2))[None, :, None]
        self.w_std = w.std(axis=(0, 2))[None, :, None] + 1e-6
        return self

    def points(self, idx):
        return ((self.raw_points(idx) - self.p_mean) / self.p_std).astype(np.float32)

    def windows(self, idx):
        return ((self.raw_windows(idx) - self.w_mean) / self.w_std).astype(np.float32)

    def inputs(self, kind: str, idx):
        return self.points(idx) if kind == "point" else self.windows(idx)

    def state(self):
        return {"point_names": self.point_names, "channels": self.channels, "h": self.h,
                "p_mean": self.p_mean, "p_std": self.p_std, "w_mean": self.w_mean,
                "w_std": self.w_std, "log_names": sorted(self.log_names)}
