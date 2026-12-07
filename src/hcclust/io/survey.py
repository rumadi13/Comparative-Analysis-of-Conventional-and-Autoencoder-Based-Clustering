"""Survey geometry: OpendTect ``.survey`` parsing and inline/crossline <-> XY transforms."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Survey:
    name: str
    inl_range: tuple   # (start, stop, step)
    crl_range: tuple
    z_range: tuple     # (start, stop, step) in native units
    z_unit: str        # "T" (seconds) or "D"
    # X = ax + bx*inl + cx*crl ; Y = ay + by*inl + cy*crl
    ax: float
    bx: float
    cx: float
    ay: float
    by: float
    cy: float
    crs: str = ""
    notes: str = ""

    def binid_to_xy(self, inl, crl):
        inl = np.asarray(inl, dtype=float)
        crl = np.asarray(crl, dtype=float)
        return (self.ax + self.bx * inl + self.cx * crl,
                self.ay + self.by * inl + self.cy * crl)

    def xy_to_binid(self, x, y):
        x = np.asarray(x, dtype=float) - self.ax
        y = np.asarray(y, dtype=float) - self.ay
        det = self.bx * self.cy - self.cx * self.by
        inl = (x * self.cy - self.cx * y) / det
        crl = (self.bx * y - self.by * x) / det
        return inl, crl

    @property
    def bin_size(self):
        return (float(np.hypot(self.bx, self.by)), float(np.hypot(self.cx, self.cy)))


def _triplet(value: str):
    return tuple(float(v) for v in value.split("`")[:3])


def read_od_survey(path: str) -> Survey:
    """Parse an OpendTect ``.survey`` file."""
    kv = {}
    notes = []
    blocks = 0
    with open(path, "r", encoding="latin-1") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip() == "!":
                blocks += 1
                continue
            if blocks == 1 and ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
            elif blocks >= 2:
                notes.append(line)
    inl = _triplet(kv["In-line range"])
    crl = _triplet(kv["Cross-line range"])
    zparts = kv["Z range"].split("`")
    z = tuple(float(v) for v in zparts[:3])
    zu = zparts[3] if len(zparts) > 3 else "T"
    ax, bx, cx = _triplet(kv["Coord-X-BinID"])
    ay, by, cy = _triplet(kv["Coord-Y-BinID"])
    crs = kv.get("Coordinate System.Projection.Name", "")
    return Survey(name=kv.get("Name", ""), inl_range=tuple(int(v) for v in inl),
                  crl_range=tuple(int(v) for v in crl), z_range=z, z_unit=zu,
                  ax=ax, bx=bx, cx=cx, ay=ay, by=by, cy=cy, crs=crs,
                  notes="\n".join(notes).strip())


def survey_from_headers(il, xl, x, y, name="segy") -> Survey:
    """Least-squares affine geometry from trace headers (for generic SEG-Y)."""
    il = np.asarray(il, float)
    xl = np.asarray(xl, float)
    A = np.column_stack([np.ones_like(il), il, xl])
    cx_, *_ = np.linalg.lstsq(A, np.asarray(x, float), rcond=None)
    cy_, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
    return Survey(name=name, inl_range=(int(il.min()), int(il.max()), 1),
                  crl_range=(int(xl.min()), int(xl.max()), 1), z_range=(0, 0, 0), z_unit="T",
                  ax=cx_[0], bx=cx_[1], cx=cx_[2], ay=cy_[0], by=cy_[1], cy=cy_[2])
