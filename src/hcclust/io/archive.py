"""Transparent access to data files that are stored inside zip archives.

The data folder may hold a project as a zip (e.g. ``F3_Demo_2023.zip`` containing
``F3_Demo_2023/Rawdata/Seismic_data.sgy``). A configured path ``<root>/<A>/<rest>`` that does
not exist on disk is looked up as a member of ``<root>/<A>.zip`` (member ``<A>/<rest>`` or
``<rest>``). The member is extracted once into ``<cache_dir>/archives/<A>/<rest>`` (compressed
bytes copied with resume-on-error, then decompressed locally and CRC-checked) and the local copy is returned, so the random-access SEG-Y/CBVS readers run on
local disk instead of seeking inside a compressed member on a network drive. Nothing is written
to the data folder.
"""
from __future__ import annotations

import fnmatch
import glob
import logging
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path

_ZIPS: dict = {}
log = logging.getLogger("hcclust")


def _parts(relpath: str) -> list:
    return [p for p in str(relpath).replace("\\", "/").split("/") if p not in ("", ".")]


def _zip(path: str) -> zipfile.ZipFile:
    if path not in _ZIPS:
        _ZIPS[path] = zipfile.ZipFile(path)
    return _ZIPS[path]


def _locate(root: str, relpath: str):
    """(zip path, member name, prefix parts) for ``relpath`` under ``root``, or None."""
    parts = _parts(relpath)
    for n in range(len(parts) - 1, 0, -1):  # deepest directory first
        zp = os.path.join(root, *parts[:n]) + ".zip"
        if os.path.isfile(zp):
            names = set(_zip(zp).namelist())
            for member in ("/".join(parts[n - 1:]), "/".join(parts[n:])):
                if member in names:
                    return zp, member, parts[:n - 1]
    return None


def _copy_raw(zp: str, info: zipfile.ZipInfo, dst: Path, chunk: int = 4 << 20, retries: int = 10):
    """Copy the compressed bytes of ``info`` to ``dst``; resumes at the last offset after a read
    error (network drives such as Google Drive for desktop occasionally fail long streamed reads)."""
    with open(zp, "rb") as f:
        f.seek(info.header_offset)
        h = f.read(30)
    sig, *_, n_name, n_extra = struct.unpack("<4s5H3I2H", h)
    if sig != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"bad local header for {info.filename}")
    start, total = info.header_offset + 30 + n_name + n_extra, info.compress_size
    done = dst.stat().st_size if dst.exists() else 0
    if done > total:
        dst.unlink()
        done = 0
    failures = 0
    while done < total:
        try:
            with open(zp, "rb") as f, open(dst, "ab") as out:
                f.seek(start + done)
                while done < total:
                    b = f.read(min(chunk, total - done))
                    if not b:
                        raise OSError("unexpected end of archive")
                    out.write(b)
                    done += len(b)
        except OSError as e:
            failures += 1
            if failures > retries:
                raise
            log.warning(f"read error after {done / 1e6:.0f} of {total / 1e6:.0f} MB ({e}); "
                        f"retry {failures}/{retries}")
            time.sleep(min(30, 2 * failures))
            done = dst.stat().st_size


def _extract(zp: str, member: str, prefix: list, cache_dir: str) -> str:
    z = _zip(zp)
    info = z.getinfo(member)
    stem = Path(zp).stem
    rel = member if member.split("/")[0] == stem else f"{stem}/{member}"
    out = Path(cache_dir, "archives", *prefix, *rel.split("/"))
    if out.is_file() and out.stat().st_size == info.file_size:
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_name(out.name + ".zipdata")
    tmp = out.with_name(out.name + ".part")
    log.info(f"extracting {member} ({info.file_size / 1e6:.1f} MB) from {zp} -> {out}")
    _copy_raw(zp, info, raw)  # 1) compressed bytes to local disk (resumable)
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise NotImplementedError(f"zip compression {info.compress_type} for {member}")
    crc, size = 0, 0
    dec = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
    with open(raw, "rb") as src, open(tmp, "wb") as dst:  # 2) decompress locally, check CRC
        while True:
            b = src.read(16 << 20)
            if not b:
                break
            d = dec.decompress(b) if dec else b
            crc, size = zlib.crc32(d, crc), size + len(d)
            dst.write(d)
        if dec:
            d = dec.flush()
            crc, size = zlib.crc32(d, crc), size + len(d)
            dst.write(d)
    if size != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
        tmp.unlink(missing_ok=True)
        raw.unlink(missing_ok=True)
        raise zipfile.BadZipFile(f"CRC/size mismatch extracting {member} from {zp}")
    os.replace(tmp, out)
    raw.unlink(missing_ok=True)
    return str(out)


def resolve(root: str, relpath: str, cache_dir: str | os.PathLike = "cache") -> str:
    """Local path of ``relpath``: the file under ``root`` if it exists, else the extracted zip member."""
    p = relpath if os.path.isabs(relpath) else os.path.join(root, relpath)
    if os.path.exists(p):
        return p
    hit = _locate(root, relpath)
    if hit is None:
        return p  # caller reports the missing file
    return _extract(*hit, str(cache_dir))


def resolve_glob(root: str, pattern: str, cache_dir: str | os.PathLike = "cache") -> list:
    """Like ``glob`` under ``root``; falls back to matching members of the enclosing zip archive."""
    hits = sorted(glob.glob(os.path.join(root, pattern)))
    if hits:
        return hits
    parts = _parts(pattern)
    fixed = [p for p in parts if not any(c in p for c in "*?[")]
    for n in range(len(fixed), 0, -1):
        if parts[:n] != fixed[:n]:
            continue
        zp = os.path.join(root, *parts[:n]) + ".zip"
        if not os.path.isfile(zp):
            continue
        names = _zip(zp).namelist()
        for pat in ("/".join(parts[n - 1:]), "/".join(parts[n:])):
            found = sorted(m for m in names if fnmatch.fnmatch(m, pat) and not m.endswith("/"))
            if found:
                return [_extract(zp, m, parts[:n - 1], str(cache_dir)) for m in found]
    # data folder unavailable (e.g. network drive not mounted yet): copies extracted earlier
    return sorted(glob.glob(os.path.join(str(cache_dir), "archives", *parts)))


def locate(root: str, relpath: str):
    """(zip path, member, uncompressed size) if ``relpath`` is only available inside a zip, else None."""
    if os.path.exists(os.path.join(root, relpath)):
        return None
    hit = _locate(root, relpath)
    if hit is None:
        return None
    return hit[0], hit[1], _zip(hit[0]).getinfo(hit[1]).file_size


def first_existing(base: str, candidates) -> str:
    """First of ``candidates`` (absolute or relative to ``base``) that exists; else the first one."""
    cands = [candidates] if isinstance(candidates, (str, os.PathLike)) else list(candidates)
    paths = [os.path.normpath(c if os.path.isabs(c) else os.path.join(base, c)) for c in cands]
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]
