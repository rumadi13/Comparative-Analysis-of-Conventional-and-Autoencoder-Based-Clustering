"""Reproducibility manifest: exact package versions and the data files actually used.

* ``metadata/environment_lock.txt``: Python version, platform and the installed version of every package in
  ``requirements.txt`` (pinned, ``pip install -r`` compatible), plus a check against the minimum versions.
* ``metadata/data_manifest.csv`` / ``.json``: every input file named in the configuration, relative to the data
  root, with size and modification time; files read from inside a zip archive are listed with the archive, the
  member name, its size and the CRC-32 stored in the archive. SHA-256 is computed for files up to
  ``manifest.hash_max_mb`` (default 200 MB). The manifest date is the access date for the data statement.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import sys
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from .io.archive import _locate, _zip, first_existing

DIST = {"scikit-learn": "scikit-learn", "PyYAML": "PyYAML", "torch": "torch"}


def _sha256(path, max_mb, attempts=4):
    """SHA-256 of a file up to ``max_mb``; network-drive read errors are retried, then reported."""
    if os.path.getsize(path) > max_mb * 1e6:
        return ""
    for a in range(attempts):
        try:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
        except OSError:
            time.sleep(3 * (a + 1))
    return "(read error)"


def environment_lock(repo: Path) -> tuple[list, list]:
    req = repo / "requirements.txt"
    lines = [f"# generated {_dt.datetime.now():%Y-%m-%d %H:%M} by hcclust manifest",
             f"# python {platform.python_version()} ({sys.implementation.name}), {platform.platform()}"]
    issues = []
    if not req.exists():
        return lines, issues
    for raw in req.read_text(encoding="utf-8").splitlines():
        s = raw.split("#")[0].strip()
        if not s:
            continue
        m = re.match(r"([A-Za-z0-9_.\-]+)\s*(>=|==)?\s*([0-9.]+)?", s)
        if not m:
            continue
        name, op, ver = m.group(1), m.group(2), m.group(3)
        try:
            inst = metadata.version(DIST.get(name, name))
        except metadata.PackageNotFoundError:
            issues.append(f"{name}: not installed")
            lines.append(f"# {name}: not installed")
            continue
        lines.append(f"{name}=={inst}")
        if op == ">=" and ver:
            a = tuple(int(x) for x in re.findall(r"\d+", inst)[:3])
            b = tuple(int(x) for x in re.findall(r"\d+", ver)[:3])
            if a < b:
                issues.append(f"{name} {inst} < required {ver}")
    return lines, issues


def _inputs(cfg) -> list:
    """(dataset, role, path relative to the data root) of every input named in the configuration."""
    out = []
    for key, d in cfg["datasets"].items():
        if not d.get("enabled", True):
            continue
        if key == "volve" and d.get("builder") == "volve":
            root = d.get("root", "volve dataset")
            if d.get("mode", "segy") == "segy":
                for p in d.get("segy", {}).get("paths", []):
                    out.append((key, "seismic", f"{root}/{p}"))
            w = d.get("wells", {})
            if w.get("cpi_zip"):
                out.append((key, "well logs (CPI)", f"{root}/{w['cpi_zip']}"))
            if w.get("trajectory", "picks") == "surveys" and w.get("surveys_zip"):
                out.append((key, "well surveys (definitive)", f"{root}/{w['surveys_zip']}"))
            cs = cfg.get("volve_wells", {}).get("checkshots_zip", "Well logs/08.VSP_VELOCITY.zip")
            if cs and os.path.isfile(os.path.join(cfg["project"]["data_root"], root, cs)):
                out.append((key, "checkshots / VSP (time-depth check)", f"{root}/{cs}"))
            picks = w.get("picks", [])
            if picks:
                base = os.path.join(cfg["project"]["data_root"], root)
                hit = first_existing(base, picks)
                out.append((key, "well picks", os.path.relpath(hit, cfg["project"]["data_root"]).replace("\\", "/")))
            if d.get("horizons_zip"):
                out.append((key, "horizons", f"{root}/{d['horizons_zip']}"))
            continue
        if d.get("path"):
            out.append((key, "seismic", d["path"]))
        if d.get("survey"):
            out.append((key, "survey definition", d["survey"]))
        ref = d.get("reference", {})
        if ref.get("polygon"):
            out.append((key, "reference outline", ref["polygon"]))
        for hn, hp in (d.get("horizons") or {}).items():
            out.append((key, f"horizon {hn}", hp))
    return out


def data_manifest(cfg, max_mb=200) -> pd.DataFrame:
    root = cfg["project"]["data_root"]
    rows = []
    for key, role, rel in _inputs(cfg):
        p = os.path.join(root, rel)
        r = {"dataset": key, "role": role, "path": rel.replace("\\", "/")}
        if os.path.isfile(p):
            st = os.stat(p)
            r.update({"container": "", "size_bytes": st.st_size,
                      "modified": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                      "sha256": _sha256(p, max_mb)})
        elif os.path.isdir(p):
            r.update({"container": "", "size_bytes": None, "modified": "", "sha256": "(directory)"})
        else:
            hit = _locate(root, rel)
            if hit is None:
                r.update({"container": "", "size_bytes": None, "modified": "", "sha256": "(missing)"})
            else:
                zp, member, _ = hit
                info = _zip(zp).getinfo(member)
                st = os.stat(zp)
                r.update({"container": os.path.relpath(zp, root).replace("\\", "/"), "member": member,
                          "size_bytes": info.file_size, "crc32": f"{info.CRC:08x}",
                          "container_size_bytes": st.st_size,
                          "modified": _dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                          "sha256": ""})
        rows.append(r)
    return pd.DataFrame(rows)


def write_manifest(pipe, datasets=None):
    repo = Path(__file__).resolve().parents[2]
    meta = pipe.out / "metadata"
    lines, issues = environment_lock(repo)
    (meta / "environment_lock.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    mcfg = pipe.cfg.get("manifest", {})
    df = data_manifest(pipe.cfg, float(mcfg.get("hash_max_mb", 200)))
    df.to_csv(meta / "data_manifest.csv", index=False)
    info = {"generated": _dt.datetime.now().isoformat(timespec="seconds"), "paths_relative_to": "project.data_root",
            "files": df.to_dict(orient="records"), "environment_issues": issues}
    with open(meta / "data_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, default=str)
    pipe.log.info(f"manifest: {len(df)} input files, {len(lines) - 2} pinned packages"
                  + (f"; environment issues: {issues}" if issues else ""))
    return df
