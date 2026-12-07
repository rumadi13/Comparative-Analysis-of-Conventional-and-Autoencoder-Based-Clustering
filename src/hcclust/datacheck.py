"""``hcclust inspect``: report what data are available and how they will be used."""
from __future__ import annotations

import glob
import os

from .data.datasets import volve_root
from .io.archive import first_existing, locate
from .io.cbvs import read_cbvs_info
from .io.segy import SegyFile


def inspect_data(cfg, logger):
    root = cfg["project"]["data_root"]
    logger.info(f"data_root = {root}  (exists={os.path.isdir(root)})")
    for key, d in cfg["datasets"].items():
        if key == "volve" or d.get("builder") == "volve":
            mode = d.get("mode", "segy")
            if mode == "synthetic":
                las = glob.glob(os.path.join(root, d["synthetic"]["las_glob"]))
                logger.info(f"[volve] mode: synthetic  LAS: {len(las)}")
                continue
            vroot = volve_root(d, root)
            logger.info(f"[volve] mode: segy  root = {vroot}  (exists={os.path.isdir(vroot)})")
            for p in d["segy"]["paths"]:
                fp = os.path.join(vroot, p)
                if not os.path.exists(fp):
                    logger.warning(f"[volve] MISSING {fp}")
                    continue
                sf = SegyFile(fp, il_byte=d["segy"].get("il_byte", 189), xl_byte=d["segy"].get("xl_byte", 193))
                logger.info(f"[volve] SEG-Y {os.path.basename(fp)}: {sf.ntraces} traces, {sf.ns} samples, "
                            f"dt={sf.dt_us/1000} ms, format={sf.format}, lines={sf.line_ranges()}")
            fp = os.path.join(vroot, d["wells"]["cpi_zip"])
            logger.info(f"[volve] cpi_zip: {fp} (exists={os.path.exists(fp)})")
            fp = first_existing(vroot, d["wells"]["picks"])
            logger.info(f"[volve] picks: {fp} (exists={os.path.exists(fp)})")
            if os.path.exists(fp) and not os.path.normpath(fp).startswith(os.path.normpath(vroot)):
                logger.info("[volve] note: the well picks are read from outside the Volve folder; copy "
                            "Volve_well_picks.csv into it to keep all Volve inputs in one place")
            fp = os.path.join(vroot, d.get("horizons_zip", ""))
            logger.info(f"[volve] horizons: {fp} (exists={os.path.exists(fp)})")
            continue
        path = os.path.join(root, d["path"])
        if not os.path.exists(path):
            hit = locate(root, d["path"])
            if hit is None:
                logger.warning(f"[{key}] MISSING {path}")
                continue
            local = os.path.join(cfg["project"]["cache_dir"], "archives", *hit[1].split("/"))
            logger.info(f"[{key}] {d['path']} is inside {hit[0]} ({hit[2] / 1e6:.0f} MB); extracted once to "
                        f"{local} on first use (extracted now: {os.path.exists(local)})")
            if not os.path.exists(local):
                continue
            path = local
        if d["format"] == "segy":
            sf = SegyFile(path)
            logger.info(f"[{key}] SEG-Y {sf.ntraces} traces, {sf.ns} samples, dt={sf.dt_us/1000} ms, "
                        f"format={sf.format}, sorted={sf.is_sorted()}")
        else:
            info = read_cbvs_info(path)
            logger.info(f"[{key}] CBVS {info.ntraces} traces, {info.nsamples} samples, "
                        f"dz={info.components[0].dz}, inl={info.inl_range}, crl={info.crl_range}, "
                        f"dtype={info.sample_dtype}")
