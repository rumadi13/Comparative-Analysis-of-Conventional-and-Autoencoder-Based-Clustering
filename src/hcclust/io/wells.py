"""Well data readers: LAS 2.0 logs, OpendTect picksets, ASCII horizons, Volve well picks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def read_las(path: str | None = None, text: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Minimal LAS 2.0 (unwrapped) reader. Uses ``lasio`` when installed.

    Reads from ``path`` or, if given, from the LAS ``text`` (e.g. a member of a zip
    archive). Returns (DataFrame indexed by depth, well-info dict). Duplicate mnemonics
    get a ``_2``, ``_3`` ... suffix. NULL values become NaN.
    """
    try:  # pragma: no cover - optional dependency
        import lasio
        las = lasio.read(text if text is not None else path, ignore_header_errors=True)
        df = las.df()
        info = {it.mnemonic: it.value for it in las.well}
        return df, info
    except ImportError:
        pass

    if text is None:
        with open(path, "r", encoding="latin-1") as fh:
            text = fh.read()
    section = None
    curves, info = [], {}
    rows = []
    null = -999.25
    wrap = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("~"):
            section = line[1].upper()
            continue
        if section == "V" and line.upper().startswith("WRAP"):
            wrap = bool(re.search(r"\.\s*YES", line.upper()))
        elif section == "W":
            m = re.match(r"([^.\s]+)\s*\.([^\s]*)\s+(.*?):(.*)", line)
            if m:
                key = m.group(1).strip().upper()
                info[key] = m.group(3).strip()
                if key == "NULL":
                    try:
                        null = float(m.group(3).strip())
                    except ValueError:
                        pass
        elif section == "C":
            m = re.match(r"([^.\s]+)\s*\.", line)
            if m:
                curves.append(m.group(1).strip().upper())
        elif section == "A":
            parts = line.split()
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue
    names, seen = [], {}
    for c in curves:
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    ncol = len(names)
    if wrap:  # one depth step spread over several lines: read as a flat value stream
        flat = np.array([v for r in rows for v in r], dtype=float)
        data = flat[: flat.size // ncol * ncol].reshape(-1, ncol)
    else:
        data = np.array([r[:ncol] for r in rows if len(r) >= ncol], dtype=float).reshape(-1, ncol)
    data[np.isclose(data, null)] = np.nan
    data[data <= -998.0] = np.nan
    df = pd.DataFrame(data, columns=names).set_index(names[0])
    return df, info


def read_od_pickset(path: str) -> np.ndarray:
    """Read numeric rows (x, y, z, ...) from an OpendTect PickSet (.pck) file."""
    pts = []
    with open(path, "r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                vals = [float(v) for v in parts[:3]]
            except ValueError:
                continue
            pts.append(vals)
    return np.asarray(pts, dtype=float)


def read_xyz_horizon(path: str, survey, il_axis=None, xl_axis=None) -> pd.DataFrame:
    """Read an ASCII X Y Z horizon and attach (inline, crossline) using ``survey``."""
    arr = pd.read_csv(path, sep=r"\s+", header=None, names=["x", "y", "z"],
                      engine="python").to_numpy(float)
    inl, crl = survey.xy_to_binid(arr[:, 0], arr[:, 1])
    df = pd.DataFrame({"x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2],
                       "il": np.rint(inl).astype(int), "xl": np.rint(crl).astype(int)})
    if il_axis is not None:
        df = df[(df.il >= il_axis[0]) & (df.il <= il_axis[-1])]
    if xl_axis is not None:
        df = df[(df.xl >= xl_axis[0]) & (df.xl <= xl_axis[-1])]
    return df.reset_index(drop=True)


def horizon_to_grid(df: pd.DataFrame, ils: np.ndarray, xls: np.ndarray) -> np.ndarray:
    """Grid a (il, xl, z) table onto ROI axes (NaN where undefined)."""
    grid = np.full((ils.size, xls.size), np.nan, dtype=np.float32)
    il_pos = {int(v): i for i, v in enumerate(ils)}
    xl_pos = {int(v): j for j, v in enumerate(xls)}
    for il, xl, z in zip(df.il.to_numpy(), df.xl.to_numpy(), df.z.to_numpy()):
        i = il_pos.get(int(il))
        j = xl_pos.get(int(xl))
        if i is not None and j is not None:
            grid[i, j] = z
    return grid


def read_petrel_horizon(text: str) -> np.ndarray:
    """Parse a Petrel/Statoil ASCII horizon export (``line,trace,x,y,z`` rows after a
    ``#``-comment header and a few free-text metadata lines). Returns (n, 5) float array."""
    rows = []
    for line in text.splitlines():
        if not line or line[0] == "#" or line.count(",") != 4:
            continue
        try:
            rows.append([float(v) for v in line.split(",")])
        except ValueError:
            continue
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def well_key(name: str) -> str:
    """Normalise Volve well names ('NO 15/9-F-1 C', '15_9-F-1 C', 'NO_15/9-19_A') -> '15/9-F-1C'."""
    s = str(name).strip()
    s = re.sub(r"^NO[\s_]+", "", s)
    s = re.sub(r"^15_9", "15/9", s)
    return s.replace(" ", "").replace("_", "").upper()


_SURVEY_COLS = ["MD", "INC", "AZI", "TVD_RKB", "DX", "DY", "EASTING", "NORTHING", "DLS"]


def parse_volve_survey(text: str) -> pd.DataFrame:
    """One Volve directional-survey listing (EDT export ``*_ACTUAL`` / ``*_Standard_Survey_NPD.txt``):
    header (KB-MSL, wellbore name, datum) and the SURVEY LIST (MD, Inc, Azim, TVD m RKB, offsets, UTM E/N, DLS).
    Returns stations sorted by MD with ``TVDSS`` (m below mean sea level, positive down); header in ``attrs``."""
    hdr, rows, in_list = {}, [], False
    for line in text.splitlines():
        s = line.strip()
        if not in_list:
            if s.startswith("SURVEY LIST"):
                in_list = True
            elif ":" in s:
                k, v = s.split(":", 1)
                hdr[k.strip().upper()] = v.strip()
            continue
        parts = s.split()
        if len(parts) >= 8:
            try:
                rows.append([float(p) for p in parts[:9]] + [np.nan] * (9 - len(parts[:9])))
            except ValueError:
                continue  # unit / column-name lines
    df = pd.DataFrame(rows, columns=_SURVEY_COLS).sort_values("MD").drop_duplicates("MD")
    m = re.search(r"([-\d.]+)", hdr.get("KB-MSL", ""))
    kb = float(m.group(1)) if m else np.nan
    df["TVDSS"] = df["TVD_RKB"] - kb
    df.attrs.update({"kb_msl_m": kb, "wellbore": hdr.get("WELLBORE NAME", ""), "datum": hdr.get("DATUM NAME", ""),
                     "geo_datum": hdr.get("GEO DATUM", ""), "map_zone": hdr.get("MAP-ZONE", ""),
                     "north_reference": hdr.get("NORTH REFERENCE", ""), "survey_date": hdr.get("SURVEY DATE", "")})
    return df.reset_index(drop=True)


def read_volve_surveys(zip_path: str) -> dict:
    """{well key: survey DataFrame} of the definitive (as-drilled) surveys in the Volve ``WellWellbore`` zip
    (Well_technical_data): ``*_ACTUAL`` and ``*_Standard_Survey_NPD.txt``; plans and prototypes are ignored.
    The key is taken from the wellbore folder (``15_9-F-11 B`` -> ``15/9-F-11B``)."""
    import zipfile
    out = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            base = name.rsplit("/", 1)[-1]
            if not (base.endswith("_ACTUAL") or base.endswith("_Standard_Survey_NPD.txt")):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            key = well_key(parts[-2])
            df = parse_volve_survey(zf.read(name).decode("latin-1"))
            if len(df) >= 2:
                df.attrs["source"] = name
                out[key] = df
    return out


_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def parse_checkshot_table(text: str) -> pd.DataFrame:
    """Volve time-depth table (``TZV_TIME_CHECKSHOT_*.ASC``): rows of MD, TVD below MSL (m) and TWT from MSL
    (ms) under a free-text header -> DataFrame MD, TVDSS (positive down), TWT."""
    rows = [p for p in (ln.split() for ln in text.splitlines()) if len(p) == 3 and all(_NUM.match(x) for x in p)]
    df = pd.DataFrame([[float(x) for x in p] for p in rows], columns=["MD", "TVDSS", "TWT"])
    df.attrs["md_datum"] = "MSL" if re.search(r"MD\s*MSL", text, re.I) else "RKB"  # 15/9-F-15 A: 'MDMSL(m)'
    return df


def parse_vsp_listing(text: str) -> pd.DataFrame:
    """Statoil VSP survey listing (``STATOIL_VSURV_*``; columns RECNO MD/RKB TVD/RKB TVD/MSL S-R T TV TH-S TC ...,
    Fortran D exponents, times one-way in s): TWT = 2 x TC, the vertical time corrected to MSL."""
    rows = []
    for ln in text.splitlines():
        p = ln.split()
        if len(p) >= 9 and p[0].isdigit():
            try:
                v = [float(x.replace("D", "E")) for x in p[1:9]]
            except ValueError:
                continue
            rows.append((v[0], v[2], 2000.0 * v[7]))
    df = pd.DataFrame(rows, columns=["MD", "TVDSS", "TWT"])
    df.attrs["md_datum"] = "RKB"
    return df


def _monotonic_time_depth(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by TVDSS and keep strictly increasing depth and time (repeated or reversed levels dropped)."""
    df = df.dropna().sort_values(["TVDSS", "MD"]).reset_index(drop=True)
    keep, zmax, tmax = [], -np.inf, -np.inf
    for z, t in zip(df.TVDSS.to_numpy(float), df.TWT.to_numpy(float)):
        ok = z > zmax and t > tmax
        keep.append(ok)
        if ok:
            zmax, tmax = z, t
    out = df[np.array(keep, bool)].reset_index(drop=True)
    out.attrs.update(df.attrs)
    out.attrs["n_dropped"] = int(len(df) - len(out))
    return out


def read_volve_checkshots(zip_path: str) -> dict:
    """{well key: DataFrame MD, TVDSS, TWT} of the vertical time-depth pairs in the Volve ``08.VSP_VELOCITY`` zip.

    Per wellbore folder: the ``TZV_TIME_CHECKSHOT`` table whose curve name says OPTIMIZED (combination of rig-source
    and normal-incidence VSP, "optimized for Petrel use"), else the one with most levels; folders without such a
    table use the Statoil VSP listing (``STATOIL_VSURV_*``). A folder named for several wellbores
    (``15_9-19 B&BT2``) is stored under each of them; ``volve_checkshots`` checks which one the depths fit."""
    import zipfile
    groups = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            base = parts[-1].upper()
            if len(parts) < 3 or base.endswith("_INF_1.ASC") or base.endswith("_INF_2.ASC"):
                continue
            if base.startswith("TZV_TIME_CHECKSHOT") and base.endswith(".ASC"):
                kind = "checkshot"
            elif base.startswith("STATOIL_VSURV"):
                kind = "vsp_listing"
            else:
                continue
            groups.setdefault(parts[-2], []).append((kind, name))
        out = {}
        for folder, items in groups.items():
            cand = []
            for kind, name in items:
                text = zf.read(name).decode("latin-1")
                df = parse_checkshot_table(text) if kind == "checkshot" else parse_vsp_listing(text)
                if len(df) < 5:
                    continue
                m = re.search(r"Curve name\s*:\s*(\S+)", text)
                curve = m.group(1) if m else ""
                cand.append(((kind == "checkshot", "OPTIMIZED" in curve.upper(), len(df)), kind, name, curve, df))
            if not cand:
                continue
            _, kind, name, curve, df = max(cand, key=lambda c: c[0])
            df = _monotonic_time_depth(df)
            df.attrs.update({"source": name, "kind": kind, "curve": curve, "folder": folder})
            m = re.match(r"^(.*?)([A-Z0-9]+)&([A-Z0-9]+)$", folder.strip())
            names = [m.group(1) + m.group(2), m.group(1) + m.group(3)] if m else [folder]
            for n in names:
                out[well_key(n)] = df
    return out


def read_volve_picks(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().upper() for c in df.columns]
    df["WELL_KEY"] = df["WELL"].str.replace("NO ", "", regex=False).str.replace(" ", "", regex=False)
    df["PICKS"] = df["PICKS"].astype(str).str.strip()
    return df
