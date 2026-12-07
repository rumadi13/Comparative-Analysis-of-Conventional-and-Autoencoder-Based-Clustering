"""Pure-Python reader for OpendTect CBVS (Common Binary Volume Storage) post-stack cubes.

The Penobscot survey is distributed only as an OpendTect project, so its seismic is stored
in CBVS rather than SEG-Y. This module reads such cubes without OpendTect.

Layout (verified empirically against the F3 SEG-Y export, see ``tests/test_cbvs.py``)::

    [0:3]    b"dGB"                      magic
    [3]      1 = little endian
    [4]      format version (2)
    [5]      explicit-aux-info flags
    [8:12]   int32 total header size (bytes)
    [20:24]  int32 number of components, then per component:
             int32 len, name, int32 datatype, 4 bytes data-characteristics,
             float32 z0, float32 dz, int32 nsamples, float32 a, float32 b (lin. scaler)
    then     int32 x8 geometry: fullyrect, ?, inl0, crl0, inl1, crl1, dinl, dcrl
    traces   [aux bytes][comp0 samples][comp1 samples]...   (in trailer order)
    trailer  int32 n_inl, then per inline: inl, nseg, nseg x (crl_start, crl_stop, crl_step)
    [-8:-4]  int32 trailer size
    [-4:]    b"\\x01BGd"
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CBVSComponent:
    name: str
    datatype: int
    datachar: bytes
    z0: float
    dz: float
    nsamples: int
    scale_a: float
    scale_b: float


@dataclass
class CBVSInfo:
    path: str
    endian: str
    header_size: int
    components: list
    inl_range: tuple
    crl_range: tuple
    segments: dict = field(default_factory=dict)  # inl -> [(start, stop, step), ...]
    ntraces: int = 0
    trailer_size: int = 0
    bytes_per_sample: int = 2
    sample_dtype: np.dtype = np.dtype("<i2")
    aux_bytes: int = 0
    trace_bytes: int = 0
    # trace number of the first trace of each inline (same order as `segments`)
    first_trace: dict = field(default_factory=dict)

    @property
    def nsamples(self) -> int:
        return self.components[0].nsamples

    @property
    def z_axis(self) -> np.ndarray:
        c = self.components[0]
        return c.z0 + c.dz * np.arange(c.nsamples)


# Data-characteristics byte -> (numpy kind, bytes/sample), verified against file sizes of the
# F3 and Penobscot OpendTect projects (0x19: 16-bit seismic, 0x12: 32-bit float attribute cubes).
_KNOWN_DATACHAR = {0x19: ("i2", 2), 0x12: ("f4", 4)}


def _choose_sample_format(per_trace: int, nsamp_total: int, datachar: bytes, endian: str):
    known = _KNOWN_DATACHAR.get(datachar[0])
    if known is not None:
        aux = per_trace - known[1] * nsamp_total
        if 0 <= aux <= 64:
            return known[1], np.dtype(endian + known[0]), aux
    for bps in (8, 4, 2, 1):
        aux = per_trace - bps * nsamp_total
        if 0 <= aux <= 64:
            is_int = bool(datachar[0] & 1)
            if bps == 1:
                dt = np.dtype("i1")
            elif bps == 2:
                dt = np.dtype(endian + "i2")
            elif bps == 4:
                dt = np.dtype(endian + ("i4" if is_int else "f4"))
            else:
                dt = np.dtype(endian + ("i8" if is_int else "f8"))
            return bps, dt, aux
    raise ValueError(f"Cannot infer CBVS sample format (per-trace bytes={per_trace}, "
                     f"samples={nsamp_total})")


def read_cbvs_info(path: str) -> CBVSInfo:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(8192)
        if head[:3] != b"dGB":
            raise ValueError(f"{path} is not a CBVS file (bad magic)")
        e = "<" if head[3] == 1 else ">"
        hdr_size = struct.unpack(e + "i", head[8:12])[0]
        ncomp = struct.unpack(e + "i", head[20:24])[0]
        p = 24
        comps = []
        for _ in range(ncomp):
            n = struct.unpack(e + "i", head[p:p + 4])[0]
            name = head[p + 4:p + 4 + n].decode("latin-1")
            p += 4 + n
            dtype_code = struct.unpack(e + "i", head[p:p + 4])[0]
            dc = head[p + 4:p + 8]
            p += 8
            z0, dz = struct.unpack(e + "ff", head[p:p + 8])
            ns = struct.unpack(e + "i", head[p + 8:p + 12])[0]
            a, b = struct.unpack(e + "ff", head[p + 12:p + 20])
            p += 20
            comps.append(CBVSComponent(name, dtype_code, dc, float(z0), float(dz), int(ns),
                                       float(a), float(b)))
        geo = struct.unpack(e + "8i", head[p:p + 32])
        _fullyrect, _unused, i0, c0, i1, c1, di, dcr = geo

        fh.seek(size - 8)
        tail = fh.read(8)
        segments: dict = {}
        if tail[5:8] == b"BGd":
            tsz = struct.unpack(e + "i", tail[:4])[0]
            fh.seek(size - 8 - tsz)
            ints = np.frombuffer(fh.read(tsz), dtype=e + "i4")
            n_inl = int(ints[0])
            k = 1
            for _ in range(n_inl):
                inl, nseg = int(ints[k]), int(ints[k + 1])
                k += 2
                segs = [tuple(int(v) for v in ints[k + 3 * j:k + 3 * j + 3]) for j in range(nseg)]
                k += 3 * nseg
                segments[inl] = segs
            trailer = tsz + 8
        else:  # fully rectangular without trailer
            trailer = 0
            tsz = 0
            for inl in range(i0, i1 + 1, di):
                segments[inl] = [(c0, c1, dcr)]

    ntr = 0
    first_trace = {}
    for inl, segs in segments.items():
        first_trace[inl] = ntr
        for (s, t, st) in segs:
            ntr += (t - s) // st + 1
    data_bytes = size - trailer - hdr_size
    if data_bytes % ntr:
        raise ValueError(f"CBVS size mismatch: {data_bytes} bytes not divisible by {ntr} traces")
    per_trace = data_bytes // ntr
    nsamp_total = sum(c.nsamples for c in comps)
    bps, sdt, aux = _choose_sample_format(per_trace, nsamp_total, comps[0].datachar, e)
    return CBVSInfo(path=path, endian=e, header_size=hdr_size, components=comps,
                    inl_range=(i0, i1, di), crl_range=(c0, c1, dcr), segments=segments,
                    ntraces=ntr, trailer_size=tsz, bytes_per_sample=bps, sample_dtype=sdt,
                    aux_bytes=aux, trace_bytes=per_trace, first_trace=first_trace)


def _inline_crl_positions(segs):
    """Return array of crosslines (in storage order) for one inline."""
    out = [np.arange(s, t + 1, st) for (s, t, st) in segs]
    return np.concatenate(out) if out else np.zeros(0, int)


def read_cbvs_roi(path: str, il_range, xl_range, z_range=None, component: int = 0,
                  il_step: int = 1, xl_step: int = 1, info: CBVSInfo | None = None,
                  fill_value: float = np.nan, progress=None):
    """Read a sub-volume from a CBVS cube.

    Parameters
    ----------
    il_range, xl_range : (first, last) inclusive line numbers.
    z_range : (zmin, zmax) in seconds (CBVS native unit) or None for all samples.

    Returns
    -------
    cube : float32 array (n_il, n_xl, n_z), dead/missing traces filled with ``fill_value``
    ils, xls, z : axes (z in seconds)
    """
    info = info or read_cbvs_info(path)
    comp = info.components[component]
    z_all = comp.z0 + comp.dz * np.arange(comp.nsamples)
    if z_range is None:
        k0, k1 = 0, comp.nsamples
    else:
        k0 = int(max(0, np.ceil((z_range[0] - comp.z0) / comp.dz - 1e-3)))
        k1 = int(min(comp.nsamples, np.floor((z_range[1] - comp.z0) / comp.dz + 1e-3) + 1))
    comp_off = info.aux_bytes + info.bytes_per_sample * sum(
        c.nsamples for c in info.components[:component])

    ils = np.arange(il_range[0], il_range[1] + 1, il_step)
    xls = np.arange(xl_range[0], xl_range[1] + 1, xl_step)
    cube = np.full((ils.size, xls.size, k1 - k0), fill_value, dtype=np.float32)
    xl_lookup = {int(x): j for j, x in enumerate(xls)}
    tb = info.trace_bytes
    rec = np.dtype([("pre", f"V{comp_off}"),
                    ("s", info.sample_dtype, (comp.nsamples,)),
                    ("post", f"V{tb - comp_off - info.bytes_per_sample * comp.nsamples}")]) \
        if tb - comp_off - info.bytes_per_sample * comp.nsamples > 0 else \
        np.dtype([("pre", f"V{comp_off}"), ("s", info.sample_dtype, (comp.nsamples,))])
    assert rec.itemsize == tb, (rec.itemsize, tb)

    with open(path, "rb", buffering=0) as fh:
        iterator = enumerate(ils)
        if progress is not None:
            iterator = progress(list(iterator), desc=f"CBVS {os.path.basename(path)}")
        for i, inl in iterator:
            segs = info.segments.get(int(inl))
            if not segs:
                continue
            crls = _inline_crl_positions(segs)
            sel = np.nonzero((crls >= xls[0]) & (crls <= xls[-1]))[0]
            if sel.size == 0:
                continue
            a, b = int(sel[0]), int(sel[-1]) + 1
            fh.seek(info.header_size + (info.first_trace[int(inl)] + a) * tb)
            buf = fh.read((b - a) * tb)
            traces = np.frombuffer(buf, dtype=rec)["s"][:, k0:k1].astype(np.float32)
            for j_local, crl in enumerate(crls[a:b]):
                j = xl_lookup.get(int(crl))
                if j is not None:
                    cube[i, j] = traces[j_local]
    if comp.scale_a != 0.0 or comp.scale_b != 1.0:
        cube = (cube - comp.scale_a) / comp.scale_b
    return cube, ils, xls, z_all[k0:k1]
