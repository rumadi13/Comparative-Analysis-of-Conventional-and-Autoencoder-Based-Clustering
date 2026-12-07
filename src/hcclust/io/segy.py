"""Fast SEG-Y reader for post-stack cubes with irregular (non-rectangular) geometry.

Designed for network / virtual drives (e.g. Google Drive for desktop) where every read
call is expensive: instead of scanning all trace headers it binary-searches the trace
sequence (assumed sorted by inline, then crossline) and reads contiguous blocks.
Supports sample formats 1 (IBM float), 2 (int32), 3 (int16), 5 (IEEE float), 8 (int8).
A full (chunked) header scan is used as a fallback for unsorted files.
"""
from __future__ import annotations

import os
import struct
import time

import numpy as np

_FORMATS = {1: ("ibm", 4), 2: (">i4", 4), 3: (">i2", 2), 5: (">f4", 4), 8: ("i1", 1)}


def ibm2ieee(raw: np.ndarray) -> np.ndarray:
    """Convert big-endian IBM System/360 floats (as uint32) to float32."""
    raw = raw.astype(np.uint32)
    sign = np.where(raw >> 31, -1.0, 1.0)
    expo = ((raw >> 24) & 0x7F).astype(np.int32) - 64
    mant = (raw & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    return (sign * mant * np.power(16.0, expo)).astype(np.float32)


class SegyFile:
    def __init__(self, path: str, il_byte: int = 189, xl_byte: int = 193, x_byte: int = 181,
                 y_byte: int = 185):
        self.path = path
        self.size = os.path.getsize(path)
        self.il_off, self.xl_off = il_byte - 1, xl_byte - 1
        self.x_off, self.y_off = x_byte - 1, y_byte - 1
        with open(path, "rb") as fh:
            head = fh.read(3600 + 240)
        raw_text = head[:3200]
        try:
            txt = raw_text.decode("cp037")
            if sum(c.isprintable() for c in txt) < 0.9 * len(txt):
                raise ValueError
            if not txt.lstrip().startswith("C"):
                txt = raw_text.decode("latin-1")
        except Exception:
            txt = raw_text.decode("latin-1")
        self.text = "\n".join(txt[i:i + 80] for i in range(0, 3200, 80))
        self.dt_us = struct.unpack(">H", head[3216:3218])[0]
        self.ns = struct.unpack(">H", head[3220:3222])[0]
        self.format = struct.unpack(">H", head[3224:3226])[0]
        n_ext = struct.unpack(">h", head[3504:3506])[0]
        self.data_start = 3600 + 3200 * max(0, n_ext)
        th = head[3600:3840] if self.data_start == 3600 else None
        if th is not None:
            ns_tr = struct.unpack(">H", th[114:116])[0]
            if ns_tr and ns_tr != self.ns:
                self.ns = ns_tr
            self.delay_ms = struct.unpack(">h", th[108:110])[0]
            dt_tr = struct.unpack(">H", th[116:118])[0]
            if dt_tr and not self.dt_us:
                self.dt_us = dt_tr
        else:
            self.delay_ms = 0
        if self.format not in _FORMATS:
            raise ValueError(f"Unsupported SEG-Y sample format {self.format}")
        self.sdt, self.bps = _FORMATS[self.format]
        self.trace_bytes = 240 + self.ns * self.bps
        self.ntraces = (self.size - self.data_start) // self.trace_bytes
        self.samples_ms = self.delay_ms + (self.dt_us / 1000.0) * np.arange(self.ns)
        self._key_cache: dict = {}

    # ------------------------------------------------------------------ low level
    @staticmethod
    def _pread(fh, offset: int, n: int, attempts: int = 8) -> bytes:
        """seek + read with retries: streamed network drives (Google Drive) occasionally fail a read with
        OSError (errno 22) and succeed when it is repeated."""
        for i in range(attempts):
            try:
                fh.seek(offset)
                return fh.read(n)
            except OSError:
                if i == attempts - 1:
                    raise
                time.sleep(2.0 * (i + 1))

    def _read_headers(self, fh, k: int) -> bytes:
        return self._pread(fh, self.data_start + k * self.trace_bytes, 240)

    def _key(self, fh, k: int) -> int:
        if k in self._key_cache:
            return self._key_cache[k]
        h = self._read_headers(fh, k)
        il = struct.unpack(">i", h[self.il_off:self.il_off + 4])[0]
        xl = struct.unpack(">i", h[self.xl_off:self.xl_off + 4])[0]
        key = il * 1_000_000 + xl
        self._key_cache[k] = key
        return key

    def _lower_bound(self, fh, key: int, lo: int = 0, hi: int | None = None) -> int:
        hi = self.ntraces if hi is None else hi
        while lo < hi:
            mid = (lo + hi) // 2
            if self._key(fh, mid) < key:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _parse_block(self, buf: bytes):
        n = len(buf) // self.trace_bytes
        arr = np.frombuffer(buf[: n * self.trace_bytes], dtype=np.uint8).reshape(n, self.trace_bytes)
        hdr = arr[:, :240]

        def field(off):
            return hdr[:, off:off + 4].copy().view(">i4").ravel().astype(np.int64)

        il, xl = field(self.il_off), field(self.xl_off)
        samp = arr[:, 240:].copy()
        if self.sdt == "ibm":
            data = ibm2ieee(samp.view(">u4").reshape(n, self.ns))
        else:
            data = samp.view(self.sdt).reshape(n, self.ns).astype(np.float32)
        return il, xl, data, hdr

    def is_sorted(self, n_probe: int = 64) -> bool:
        with open(self.path, "rb") as fh:
            ks = np.linspace(0, self.ntraces - 1, n_probe).astype(int)
            keys = [self._key(fh, int(k)) for k in ks]
        return bool(np.all(np.diff(keys) >= 0))

    # ------------------------------------------------------------------ geometry
    def coordinates_sample(self, n: int = 2000):
        """(il, xl, x, y) for ~n traces spread over the file (for affine geometry fit)."""
        out = []
        with open(self.path, "rb") as fh:
            for k in np.linspace(0, self.ntraces - 1, n).astype(int):
                h = self._read_headers(fh, int(k))
                il = struct.unpack(">i", h[self.il_off:self.il_off + 4])[0]
                xl = struct.unpack(">i", h[self.xl_off:self.xl_off + 4])[0]
                sc = struct.unpack(">h", h[70:72])[0]
                x = struct.unpack(">i", h[self.x_off:self.x_off + 4])[0]
                y = struct.unpack(">i", h[self.y_off:self.y_off + 4])[0]
                s = 1.0 if sc == 0 else (-1.0 / sc if sc < 0 else float(sc))
                out.append((il, xl, x * s, y * s))
        return np.asarray(out, dtype=float)

    def line_ranges(self):
        with open(self.path, "rb") as fh:
            k0, k1 = self._key(fh, 0), self._key(fh, self.ntraces - 1)
        return (k0 // 1_000_000, k1 // 1_000_000)

    # ------------------------------------------------------------------ ROI
    def read_roi(self, il_range, xl_range, z_range_ms=None, il_step: int = 1, xl_step: int = 1,
                 fill_value: float = np.nan, progress=None):
        t = self.samples_ms
        if z_range_ms is None:
            k0, k1 = 0, t.size
        else:
            dt = float(t[1] - t[0])
            k0 = int(max(0, np.ceil((z_range_ms[0] - t[0]) / dt - 1e-3)))
            k1 = int(min(t.size, np.floor((z_range_ms[1] - t[0]) / dt + 1e-3) + 1))
        ils = np.arange(il_range[0], il_range[1] + 1, il_step)
        xls = np.arange(xl_range[0], xl_range[1] + 1, xl_step)
        cube = np.full((ils.size, xls.size, k1 - k0), fill_value, dtype=np.float32)
        xl_pos = {int(v): j for j, v in enumerate(xls)}
        sorted_ok = self.is_sorted()
        with open(self.path, "rb", buffering=0) as fh:
            if not sorted_ok:
                return self._read_roi_fullscan(fh, ils, xls, k0, k1, cube, xl_pos, progress)
            it = list(enumerate(ils))
            if progress is not None:
                it = progress(it, desc=f"SEG-Y {os.path.basename(self.path)}")
            lo = 0
            for i, inl in it:
                a = self._lower_bound(fh, int(inl) * 1_000_000 + int(xls[0]), lo)
                b = self._lower_bound(fh, int(inl) * 1_000_000 + int(xls[-1]) + 1, a)
                lo = a
                if b <= a:
                    continue
                il_, xl_, data, _ = self._parse_block(
                    self._pread(fh, self.data_start + a * self.trace_bytes, (b - a) * self.trace_bytes))
                for r in range(il_.size):
                    j = xl_pos.get(int(xl_[r]))
                    if j is not None and il_[r] == inl:
                        cube[i, j] = data[r, k0:k1]
        return cube, ils, xls, t[k0:k1]

    def _read_roi_fullscan(self, fh, ils, xls, k0, k1, cube, xl_pos, progress):
        il_pos = {int(v): i for i, v in enumerate(ils)}
        chunk = max(1, (64 << 20) // self.trace_bytes)
        starts = range(0, self.ntraces, chunk)
        if progress is not None:
            starts = progress(list(starts), desc="SEG-Y full scan")
        for s in starts:
            il_, xl_, data, _ = self._parse_block(
                self._pread(fh, self.data_start + s * self.trace_bytes, min(chunk, self.ntraces - s) * self.trace_bytes))
            for r in range(il_.size):
                i = il_pos.get(int(il_[r]))
                j = xl_pos.get(int(xl_[r]))
                if i is not None and j is not None:
                    cube[i, j] = data[r, k0:k1]
        return cube, ils, xls, self.samples_ms[k0:k1]


def read_segy_roi(path: str, il_range, xl_range, z_range_ms=None, il_step: int = 1,
                  xl_step: int = 1, il_byte: int = 189, xl_byte: int = 193, progress=None):
    """Convenience wrapper: returns cube (n_il, n_xl, n_t), ils, xls, t_ms."""
    sf = SegyFile(path, il_byte=il_byte, xl_byte=xl_byte)
    return sf.read_roi(il_range, xl_range, z_range_ms, il_step, xl_step, progress=progress)
