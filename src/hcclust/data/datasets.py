"""Builds analysis-ready datasets (ROI amplitude volume + references) with local caching."""
from __future__ import annotations

import copy
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.interpolate import griddata

from ..config import section_hash
from ..utils import atomic_write
from ..io.archive import resolve
from ..io.cbvs import read_cbvs_info, read_cbvs_roi
from ..io.segy import SegyFile
from ..io.survey import Survey, read_od_survey, survey_from_headers
from ..io.wells import horizon_to_grid, read_od_pickset, read_xyz_horizon
from .volve_real import CLASS_NAMES, add_spectral_noise, build_volve_reference, read_horizons_zip
from .volve_synthetic import build_volve_synthetic


@dataclass
class Dataset:
    key: str
    label: str
    kind: str                      # "3d" | "wells1d"
    amp: np.ndarray                # (n_il, n_xl, n_t) float32 (NaN = dead/undefined)
    ils: np.ndarray
    xls: np.ndarray
    t: np.ndarray                  # seconds
    dt: float
    analysis_k: tuple              # (k0, k1) analysis window (exclusive end) on t
    labels: np.ndarray | None = None   # (n_il, n_xl, n_t) int8 classes (-1 unknown)
    survey: Survey | None = None
    reference: dict = field(default_factory=dict)
    horizons: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.amp.shape

    def k_of(self, t_s: float) -> int:
        return int(np.clip(np.rint((t_s - self.t[0]) / self.dt), 0, self.t.size - 1))


# ---------------------------------------------------------------------------- 3D loading
def _retry_io(fn, what, attempts=6, wait_s=5.0):
    """Retry a read that may fail transiently on a streamed network drive (e.g. Google Drive: OSError errno 22)."""
    import time
    for i in range(attempts):
        try:
            return fn()
        except OSError as e:
            if i == attempts - 1:
                raise
            time.sleep(wait_s * (i + 1))
            print(f"[retry {i + 1}/{attempts - 1}] {what}: {e}", flush=True)


def _load_3d_roi(path, fmt, roi, pad_t, il_byte=189, xl_byte=193, progress=None):
    t0, t1 = roi["t"][0] - pad_t, roi["t"][1] + pad_t
    if fmt == "segy":
        sf = _retry_io(lambda: SegyFile(path, il_byte=il_byte, xl_byte=xl_byte), f"opening {Path(path).name}")
        cube, ils, xls, tms = _retry_io(
            lambda: SegyFile(path, il_byte=il_byte, xl_byte=xl_byte).read_roi(
                roi["il"], roi["xl"], (t0 * 1000.0, t1 * 1000.0), roi.get("il_step", 1), roi.get("xl_step", 1),
                progress=progress), f"reading {Path(path).name}")
        t = tms / 1000.0
        meta = {"format": f"SEG-Y (format code {sf.format})", "ntraces_file": int(sf.ntraces),
                "samples_file": int(sf.ns), "dt_file_ms": sf.dt_us / 1000.0}
    elif fmt == "cbvs":
        info = read_cbvs_info(path)
        cube, ils, xls, t = read_cbvs_roi(path, roi["il"], roi["xl"], (t0, t1),
                                          il_step=roi.get("il_step", 1),
                                          xl_step=roi.get("xl_step", 1), info=info,
                                          progress=progress)
        meta = {"format": f"OpendTect CBVS ({info.sample_dtype.name})",
                "ntraces_file": int(info.ntraces), "samples_file": int(info.nsamples),
                "dt_file_ms": info.components[0].dz * 1000.0}
    else:
        raise ValueError(fmt)
    # dead traces (all zero) -> NaN
    dead = np.all(np.nan_to_num(cube) == 0.0, axis=-1)
    cube[dead] = np.nan
    meta["dead_trace_fraction"] = float(np.mean(dead | np.isnan(cube[..., 0])))
    return cube, ils, xls, np.round(t, 6), meta


def _analysis_k(t, roi_t, dt):
    k0 = int(np.argmin(np.abs(t - roi_t[0])))
    k1 = int(np.argmin(np.abs(t - roi_t[1]))) + 1
    return k0, k1


def _polygon_reference(rcfg, res, survey, ils, xls):
    pts = read_od_pickset(res(rcfg["polygon"]))
    pil, pxl = survey.xy_to_binid(pts[:, 0], pts[:, 1])
    gi, gx = np.meshgrid(ils, xls, indexing="ij")
    poly = MplPath(np.column_stack([pil, pxl]))
    mask = poly.contains_points(np.column_stack([gi.ravel(), gx.ravel()])).reshape(gi.shape)
    z = pts[:, 2]
    zl = griddata((pil, pxl), z, (gi, gx), method="linear")
    zn = griddata((pil, pxl), z, (gi, gx), method="nearest")
    zref = np.where(np.isnan(zl), zn, zl).astype(np.float32)
    return {"type": "polygon_window", "mask2d": mask, "zref": zref,
            "half_window_s": float(rcfg.get("half_window_s", 0.024)),
            "min_voxels": int(rcfg.get("min_voxels", 2)),
            "map_step": int(rcfg.get("map_step", 2)),
            "polygon_ilxl": np.column_stack([pil, pxl]),
            "polygon_z": z, "name": rcfg.get("name", "reference anomaly"),
            "source": rcfg["polygon"]}


def _wells_reference(wcfg, survey, ils, xls):
    wells = []
    for w in wcfg:
        if "il" in w and "xl" in w:
            il, xl = float(w["il"]), float(w["xl"])
        else:
            il, xl = survey.xy_to_binid(w["x"], w["y"])
        wells.append({"name": w["name"], "il": float(il), "xl": float(xl),
                      "expected": w.get("expected", "unknown"), "note": w.get("note", ""),
                      "t_window": w.get("t_window")})
    return {"type": "wells", "wells": wells}


def _build_3d(key, dcfg, root, cfg, progress, logger):
    cache_dir = cfg["project"]["cache_dir"]

    def res(rel):  # file under root, or member of an enclosing zip (extracted once to the cache)
        return resolve(root, rel, cache_dir)
    path = res(dcfg["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{key}] {dcfg['path']} not found under {root} (nor in a zip archive)")
    if dcfg.get("survey"):
        survey = read_od_survey(res(dcfg["survey"]))
    else:
        sf = SegyFile(path)
        c = sf.coordinates_sample()
        survey = survey_from_headers(c[:, 0], c[:, 1], c[:, 2], c[:, 3], name=key)
    roi = dcfg["roi"]
    logger.info(f"[{key}] reading ROI il={roi['il']} xl={roi['xl']} t={roi['t']} from {path}")
    amp, ils, xls, t, meta = _load_3d_roi(path, dcfg["format"], roi, dcfg.get("pad_t", 0.1),
                                          progress=progress)
    dt = float(np.median(np.diff(t)))
    ds = Dataset(key=key, label=dcfg.get("label", key), kind="3d", amp=amp, ils=ils, xls=xls,
                 t=t, dt=dt, analysis_k=_analysis_k(t, roi["t"], dt), survey=survey)
    ds.meta.update(meta)
    ds.meta.update({"source_path": dcfg["path"], "survey_name": survey.name, "crs": survey.crs,
                    "bin_size_m": survey.bin_size, "roi": roi,
                    "survey_inl_range": survey.inl_range, "survey_crl_range": survey.crl_range,
                    "survey_notes": survey.notes[:2000]})
    ref = dcfg.get("reference") or {}
    if ref.get("type") == "polygon_window":
        ds.reference = _polygon_reference(ref, res, survey, ils, xls)
    elif ref.get("type") == "wells":
        ds.reference = _wells_reference(ref["wells"], survey, ils, xls)
    for hname, hpath in (dcfg.get("horizons") or {}).items():
        try:
            df = read_xyz_horizon(res(hpath), survey, ils, xls)
            g = horizon_to_grid(df, ils, xls)
            ds.horizons[hname] = g / 1000.0 if np.nanmedian(g) > 20 else g
        except Exception as e:  # pragma: no cover
            logger.warning(f"[{key}] horizon {hname} not loaded: {e}")
    return ds


def volve_root(dcfg, data_root):
    """Volve has its own data folder (``datasets.volve.root``); relative paths join data_root."""
    r = dcfg.get("root") or "Volve"
    return r if os.path.isabs(r) else os.path.join(data_root, r)


def _build_volve_segy(key, dcfg, vroot, progress, logger):
    """Real Volve 3D: mean of the PSDM angle stacks (PP time) + CPI labels along well paths."""
    seg = dcfg["segy"]
    roi, pad = seg["roi"], seg.get("pad_t", 0.1)
    paths = [os.path.join(vroot, p) for p in seg["paths"]]
    cubes, metas = [], []
    for p in paths:
        logger.info(f"[{key}] reading ROI il={roi['il']} xl={roi['xl']} t={roi['t']} from {p}")
        cube, ils, xls, t, meta = _load_3d_roi(p, "segy", roi, pad, seg.get("il_byte", 189),
                                               seg.get("xl_byte", 193), progress=progress)
        if cubes and cube.shape != cubes[0].shape:
            raise ValueError(f"Volve stacks differ in geometry: {cube.shape} vs {cubes[0].shape}")
        cubes.append(cube)
        metas.append(meta)
    if seg.get("combine", "mean") != "mean":
        raise ValueError("datasets.volve.segy.combine: only 'mean' is supported")
    amp = np.mean(np.stack(cubes), axis=0).astype(np.float32)
    del cubes
    sf = SegyFile(paths[0], il_byte=seg.get("il_byte", 189), xl_byte=seg.get("xl_byte", 193))
    c = sf.coordinates_sample()
    survey = survey_from_headers(c[:, 0], c[:, 1], c[:, 2], c[:, 3], name="Volve ST0202")
    survey.crs = seg.get("crs", "ED50 / UTM zone 31N")
    survey.notes = sf.text
    dt = float(np.median(np.diff(t)))
    ds = Dataset(key=key, label=dcfg.get("label", "Volve"), kind="3d", amp=amp, ils=ils, xls=xls,
                 t=t, dt=dt, analysis_k=_analysis_k(t, roi["t"], dt), survey=survey)
    ds.meta.update(metas[0])
    stack_names = [os.path.basename(p) for p in paths]
    ds.meta.update({"format": f"SEG-Y (format code {sf.format}), mean of {len(paths)} PSDM angle stacks (PP time)",
                    "source_path": [os.path.relpath(p, vroot) for p in paths], "stacks": stack_names,
                    "data_root": vroot, "survey_name": survey.name, "crs": survey.crs,
                    "bin_size_m": survey.bin_size, "roi": roi,
                    "survey_inl_range": survey.inl_range, "survey_crl_range": survey.crl_range,
                    "survey_notes": survey.notes[:2000], "volve_mode": "segy",
                    "dead_trace_fraction": float(np.mean(~np.isfinite(amp[..., 0])))})
    ds.reference = build_volve_reference(vroot, dcfg, survey, ils, xls, t, ds.analysis_k, logger)
    ds.meta["class_names"] = CLASS_NAMES
    if dcfg.get("horizons"):
        try:
            ds.horizons = read_horizons_zip(os.path.join(vroot, dcfg["horizons_zip"]), dcfg["horizons"],
                                            survey, ils, xls)
        except Exception as e:  # pragma: no cover
            logger.warning(f"[{key}] horizons not loaded: {e}")
    return ds


def _build_volve_synthetic(key, dcfg, root, logger, snr_db, seed):
    logger.info(f"[{key}] Volve mode=synthetic -> well-log-constrained synthetic seismic (SNR={snr_db} dB)")
    scfg = dcfg["synthetic"]
    amp, lab, t, meta = build_volve_synthetic(root, dcfg, snr_db, seed=seed)
    dt = float(scfg["dt"])
    ds = Dataset(key=key, label=dcfg.get("label", "Volve"), kind="wells1d", amp=amp,
                 ils=np.arange(amp.shape[0]), xls=np.arange(1), t=t, dt=dt,
                 analysis_k=(0, t.size), labels=lab)
    ds.meta.update(meta)
    ds.meta["volve_mode"] = "synthetic"
    ds.reference = {"type": "labels", "classes": meta["class_names"], "hc_class": 2}
    return ds


def _with_added_noise(clean: Dataset, snr_db: float, seed: int) -> Dataset:
    """Copy of a 3D dataset with spectrally shaped random noise at ``snr_db`` (same noise
    realisation for every SNR level, only its amplitude changes)."""
    ds = copy.copy(clean)
    ds.amp = add_spectral_noise(clean.amp, float(snr_db), np.random.default_rng(seed), clean.analysis_k)
    ds.meta = dict(clean.meta, added_noise_snr_db=float(snr_db), noise_seed=int(seed))
    return ds


def _volve_reuse_seismic(cdir: Path, target: Path, dcfg: dict, vroot: str, logger, key: str) -> bool:
    """When only the well reference changed (e.g. ``wells.trajectory``), take the seismic ROI from a cached
    dataset with the same SEG-Y files, ROI and padding, rebuild the well reference and save it as ``target``
    (avoids re-reading the angle stacks from the network drive). Returns True if a donor was used."""
    seg = dcfg.get("segy", {})
    want = [os.path.relpath(os.path.join(vroot, p), vroot) for p in seg.get("paths", [])]
    for f in sorted(cdir.glob("dataset_*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(f, "rb") as fh:
                ds = pickle.load(fh)
        except Exception:
            continue
        m = getattr(ds, "meta", {}) or {}
        pad = float(seg.get("pad_t", 0.1))
        if (m.get("volve_mode") != "segy" or m.get("roi") != seg.get("roi") or list(m.get("source_path", [])) != want
                or abs(float(ds.t[0]) - (seg["roi"]["t"][0] - pad)) > ds.dt + 1e-6):
            continue
        logger.info(f"[{key}] seismic ROI reused from {f.name}; rebuilding the well reference "
                    f"(trajectory: {dcfg.get('wells', {}).get('trajectory', 'picks')})")
        ds.reference = _retry_io(lambda: build_volve_reference(vroot, dcfg, ds.survey, ds.ils, ds.xls, ds.t,
                                                               ds.analysis_k, logger), "Volve well reference")
        with atomic_write(target) as fh:
            pickle.dump(ds, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return True
    return False


def _load_or_build(cache, builder, use_cache, logger, key):
    if use_cache and cache.exists():
        try:
            with open(cache, "rb") as fh:
                ds = pickle.load(fh)
            logger.info(f"[{key}] dataset loaded from cache {cache}")
            return ds
        except Exception as e:  # truncated by an interrupted run
            logger.warning(f"[{key}] dataset cache unreadable ({e}); rebuilding")
    ds = builder()
    with atomic_write(cache) as fh:
        pickle.dump(ds, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return ds


def build_dataset(key, cfg, logger, progress=None, snr_db="default", use_cache=True,
                  seed=0) -> Dataset:
    """Analysis-ready dataset. For 3D data ``snr_db`` is the SNR of *added* spectrally shaped
    noise (None/"default" = original data); for Volve in synthetic mode it is the SNR of the
    synthetic traces."""
    dcfg = cfg["datasets"][key]
    root = cfg["project"]["data_root"]
    cdir = Path(cfg["project"]["cache_dir"]) / key
    if key == "volve" or dcfg.get("builder") == "volve":
        if dcfg.get("mode", "segy") == "synthetic":
            if snr_db == "default":
                snr_db = dcfg["synthetic"].get("snr_db")
            h = section_hash(dcfg, snr_db, seed, "v3")
            return _load_or_build(cdir / f"dataset_{h}.pkl",
                                  lambda: _build_volve_synthetic(key, dcfg, root, logger, snr_db, seed),
                                  use_cache, logger, key)
        vroot = volve_root(dcfg, root)
        h = section_hash({k: v for k, v in dcfg.items() if k not in ("display", "enabled")}, vroot, "v4")
        if use_cache and not (cdir / f"dataset_{h}.pkl").exists():
            _volve_reuse_seismic(cdir, cdir / f"dataset_{h}.pkl", dcfg, vroot, logger, key)
        clean = _load_or_build(cdir / f"dataset_{h}.pkl",
                               lambda: _build_volve_segy(key, dcfg, vroot, progress, logger),
                               use_cache, logger, key)
        if snr_db in ("default", None):
            return clean
        logger.info(f"[{key}] adding spectrally shaped random noise at SNR = {snr_db} dB (seed {seed})")
        return _with_added_noise(clean, snr_db, seed)
    h = section_hash(dcfg, "v3")
    clean = _load_or_build(cdir / f"dataset_{h}.pkl",
                           lambda: _build_3d(key, dcfg, root, cfg, progress, logger), use_cache, logger, key)
    if snr_db in ("default", None):
        return clean
    logger.info(f"[{key}] adding spectrally shaped random noise at SNR = {snr_db} dB (seed {seed})")
    return _with_added_noise(clean, snr_db, seed)
