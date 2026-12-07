"""Readers: CBVS (synthetic file + real-data cross-check), SEG-Y, IBM floats, survey transforms."""
import struct

import numpy as np
import pytest

from conftest import data_file
from hcclust.io.cbvs import read_cbvs_info, read_cbvs_roi
from hcclust.io.segy import SegyFile, ibm2ieee
from hcclust.io.survey import Survey


def _write_cbvs(path, segments, ns=10, z0=0.0, dz=0.004, aux=20, seed=0):
    """Write a minimal CBVS file following the layout documented in hcclust.io.cbvs."""
    rng = np.random.default_rng(seed)
    name = b"Component 1"
    comp = struct.pack("<i", len(name)) + name + struct.pack("<i", 0) + bytes([0x19, 1, 0, 0]) + \
        struct.pack("<ffiff", z0, dz, ns, 0.0, 1.0)
    inls = sorted(segments)
    crls = [c for s in segments.values() for seg in s for c in (seg[0], seg[1])]
    geo = struct.pack("<8i", 0, 1, inls[0], min(crls), inls[-1], max(crls), 1, 1)
    body = struct.pack("<i", 1) + comp + geo + struct.pack("<ii", 0, 1) + b" "
    hdr_size = 20 + len(body)
    head = b"dGB" + bytes([1, 2, 61, 2, 0]) + struct.pack("<iii", hdr_size, 0, 0) + body
    traces, truth = [], {}
    for inl in inls:
        for (a, b, st) in segments[inl]:
            for c in range(a, b + 1, st):
                s = rng.integers(-3000, 3000, ns).astype("<i2")
                truth[(inl, c)] = s.astype(np.float32)
                traces.append(b"\x00" * aux + s.tobytes())
    tr = [len(inls)]
    for inl in inls:
        tr += [inl, len(segments[inl])]
        for seg in segments[inl]:
            tr += list(seg)
    trailer = np.asarray(tr, "<i4").tobytes()
    with open(path, "wb") as fh:
        fh.write(head)
        fh.write(b"".join(traces))
        fh.write(trailer)
        fh.write(struct.pack("<i", len(trailer)) + b"\x01BGd")
    return truth


def test_cbvs_synthetic_roundtrip(tmp_path):
    segs = {10: [(100, 104, 1)], 11: [(100, 101, 1), (103, 104, 1)], 12: [(101, 104, 1)]}
    p = tmp_path / "t.cbvs"
    truth = _write_cbvs(p, segs)
    info = read_cbvs_info(str(p))
    assert info.ntraces == len(truth)
    assert info.aux_bytes == 20 and info.bytes_per_sample == 2
    cube, ils, xls, z = read_cbvs_roi(str(p), (10, 12), (100, 104), info=info)
    assert cube.shape == (3, 5, 10)
    for (inl, c), s in truth.items():
        np.testing.assert_array_equal(cube[inl - 10, c - 100], s)
    assert np.isnan(cube[1, 2]).all()      # gap (11, 102)
    assert np.isnan(cube[2, 0]).all()      # (12, 100) missing
    sub, *_ , zz = read_cbvs_roi(str(p), (10, 12), (100, 104), z_range=(0.008, 0.02), info=info)
    assert sub.shape[-1] == 4 and np.isclose(zz[0], 0.008)


def test_ibm_conversion():
    # 0x42640000 = 100.0, 0xC2640000 = -100.0, 0x41100000 = 1.0
    raw = np.array([0x42640000, 0xC2640000, 0x41100000], dtype=np.uint32)
    np.testing.assert_allclose(ibm2ieee(raw), [100.0, -100.0, 1.0])


def test_segy_roundtrip(tmp_path):
    segyio = pytest.importorskip("segyio")
    p = str(tmp_path / "t.sgy")
    ils, xls, ns = [1, 2, 3], [10, 11, 12, 13], 20
    spec = segyio.spec()
    spec.ilines, spec.xlines, spec.samples = ils, xls, np.arange(ns) * 4.0
    spec.sorting, spec.format = 2, 5
    data = np.random.default_rng(1).normal(size=(len(ils), len(xls), ns)).astype(np.float32)
    with segyio.create(p, spec) as f:
        k = 0
        for i, il in enumerate(ils):
            for j, xl in enumerate(xls):
                f.header[k] = {segyio.su.iline: il, segyio.su.xline: xl, segyio.su.cdpx: 100 * il,
                               segyio.su.cdpy: 10 * xl}
                f.trace[k] = data[i, j]
                k += 1
        f.bin.update(tsort=segyio.TraceSortingFormat.INLINE_SORTING)
    sf = SegyFile(p)
    assert sf.ntraces == 12 and sf.ns == ns and sf.is_sorted()
    cube, a, b, t = sf.read_roi((1, 3), (11, 13), (8, 40))
    np.testing.assert_allclose(cube, data[:, 1:, 2:11], rtol=1e-6)
    assert np.isclose(t[0], 8.0)


def test_survey_inverse():
    sv = Survey("x", (1, 10, 1), (1, 10, 1), (0, 1, 0.004), "T", 1000, 2.0, 25.0, 5000, 25.0, -2.0)
    x, y = sv.binid_to_xy(123.0, 456.0)
    i, c = sv.xy_to_binid(x, y)
    assert np.isclose(i, 123.0) and np.isclose(c, 456.0)


def test_cbvs_matches_segy_on_f3():
    """The CBVS reader reproduces OpendTect's own SEG-Y export of the same cube exactly."""
    f3_segy = data_file("F3_Demo_2023/Rawdata/Seismic_data.sgy")
    f3_cbvs = data_file("F3_Demo_2023/Seismics/1_Original_Seismics.cbvs")
    if not (f3_segy and f3_cbvs):
        pytest.skip("F3 data not available")
    seg, *_ = SegyFile(f3_segy).read_roi((100, 110), (950, 980), (300, 400))
    cb, *_ = read_cbvs_roi(f3_cbvs, (100, 110), (950, 980), (0.3, 0.4))
    assert seg.shape == cb.shape
    assert np.nanmax(np.abs(seg - cb)) == 0.0
