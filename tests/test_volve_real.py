"""Volve real-data components: LAS (wrapped), well positioning, CPI classes, voxel upscaling, noise."""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import DATA_ROOT
from hcclust.data.volve_real import (add_spectral_noise, classify_cpi, position_along_well,
                                     reference_rows, well_voxels)
from hcclust.io.survey import Survey
from hcclust.io.wells import read_las, read_petrel_horizon, well_key

VOLVE_ROOT = os.path.join(DATA_ROOT, "volve dataset")
NEAR = "Seismic/ST0202R08_PZ_PSDM_NEAR_OFFSET_PP_TIME.MIG_FIN.POST_STACK.3D.JS-017534.segy"
PICKS = next((p for p in (os.path.join(VOLVE_ROOT, "metadata", "Volve_well_picks.csv"),
                          os.path.join(VOLVE_ROOT, "Volve_well_picks.csv")) if os.path.exists(p)),
             "Volve_well_picks.csv")


def test_read_las_wrapped_and_unwrapped():
    head = ("~Version\nVERS. 2.0: x\nWRAP. {w}: x\n~Well\nNULL. -999.25: null\nWELL. NO_15/9-19_A: well\n"
            "~Curve\nDEPTH .M : d\nPHIF .v/v : p\nSW .v/v : s\nVSH .v/v : v\n~Ascii\n")
    wrapped = head.format(w="YES") + "100.0\n 0.20 0.30\n 0.10\n100.5\n -999.25 0.90\n 0.70\n"
    flat = head.format(w="NO") + "100.0 0.20 0.30 0.10\n100.5 -999.25 0.90 0.70\n"
    for txt in (wrapped, flat):
        df, info = read_las(text=txt)
        assert list(df.columns) == ["PHIF", "SW", "VSH"]
        assert np.allclose(df.index, [100.0, 100.5])
        assert df.loc[100.0, "SW"] == pytest.approx(0.30)
        assert np.isnan(df.loc[100.5, "PHIF"])
        assert info["WELL"] == "NO_15/9-19_A"


def test_well_key_normalisation():
    assert well_key("NO 15/9-F-1 C") == well_key("15_9-F-1 C") == "15/9-F-1C"
    assert well_key("NO_15/9-19_A") == well_key("15_9-19 A") == "15/9-19A"
    assert well_key("NO 15/9-F-12 pilot") != well_key("NO 15/9-F-12")


def test_position_along_well_interpolation_and_extrapolation():
    wp = pd.DataFrame({"DEPTH": [1000.0, 2000.0, 3000.0], "EASTING": [0.0, 500.0, 1000.0],
                       "NORTHING": [0.0, 0.0, 0.0], "TVDSS": [-1000.0, -1800.0, -2600.0],
                       "TWT": [1000.0, 1600.0, np.nan]})
    md = np.array([1500.0, 2500.0, 3100.0, 3500.0])
    p = position_along_well(wp, md, grad_ms_per_m=0.6, max_extrapolation_md=150.0)
    assert np.allclose(p["x"][:3], [250.0, 750.0, 1050.0])
    assert np.isnan(p["x"][3])                      # beyond max extrapolation
    assert p["twt"][0] == pytest.approx(1300.0)     # interpolated between picks with TWT
    # below the last pick with TWT: TWT_last + gradient * (TVD - TVD_last)
    assert p["twt"][1] == pytest.approx(1600.0 + 0.6 * (2200.0 - 1800.0))
    assert p["extrapolated"].tolist() == [False, True, True, True]


def test_classify_cpi():
    df = pd.DataFrame({"PHIF": [0.25, 0.25, 0.05, 0.25, np.nan], "SW": [0.2, 0.9, 0.2, 0.2, 0.2],
                       "VSH": [0.1, 0.1, 0.1, 0.8, 0.1]})
    assert classify_cpi(df).tolist() == [2, 1, 0, 0, -1]


def _toy_survey():
    # X = 10*il, Y = 10*xl  (bin 10 m)
    return Survey(name="toy", inl_range=(0, 20, 1), crl_range=(0, 20, 1), z_range=(0, 0, 0), z_unit="T",
                  ax=0.0, bx=10.0, cx=0.0, ay=0.0, by=0.0, cy=10.0)


def test_well_voxels_majority_and_lookup():
    sv = _toy_survey()
    ils, xls = np.arange(21), np.arange(21)
    t = np.round(np.arange(0.0, 1.0, 0.004), 6)
    # vertical well at il=5, xl=7: TWT = MD (ms) so 1 m MD = 1 ms; 0.1 m sampling
    md = np.round(np.arange(400.0, 420.0, 0.1), 3)
    sw = np.where(md < 408.0, 0.2, 0.9)     # HC above 408 m, water below
    cpi = {"15/9-T-1": pd.DataFrame({"PHIF": 0.25, "SW": sw, "VSH": 0.1}, index=pd.Index(md, name="DEPTH"))}
    picks = pd.DataFrame({"WELL": ["NO 15/9-T-1"] * 2, "DEPTH": [0.0, 1000.0], "EASTING": [50.0, 50.0],
                          "NORTHING": [70.0, 70.0], "TVDSS": [0.0, -1000.0], "TWT": [0.0, 1000.0]})
    ref = well_voxels(cpi, picks, sv, ils, xls, t, (0, t.size), {}, min_samples=5)
    assert set(ref["voxels"][:, 0]) == {5} and set(ref["voxels"][:, 1]) == {7}
    k = ref["voxels"][:, 2]
    assert np.all(np.diff(k) == 1)                   # consecutive 4 ms samples along the path
    lab = dict(zip(k, ref["label"]))
    assert lab[101] == 2 and lab[104] == 1           # 404 ms -> HC, 416 ms -> water
    rows = reference_rows(ref, ref["voxels"][::-1].astype(np.int64))
    assert np.array_equal(rows, np.arange(len(k))[::-1])


def test_add_spectral_noise_snr_and_spectrum():
    rng = np.random.default_rng(0)
    nt = 200
    t = np.arange(nt) * 0.004
    w = np.exp(-((t - t.mean()) / 0.01) ** 2) * np.cos(2 * np.pi * 25 * (t - t.mean()))
    amp = np.stack([np.convolve(rng.standard_normal(nt), w, mode="same") for _ in range(400)]).reshape(20, 20, nt)
    amp = amp.astype(np.float32)
    for snr in (0.0, 10.0):
        out = add_spectral_noise(amp, snr, np.random.default_rng(1), (20, 180))
        noise = (out - amp)[..., 20:180]
        ratio = np.sqrt(np.mean(amp[..., 20:180] ** 2)) / np.sqrt(np.mean(noise ** 2))
        assert 20 * np.log10(ratio) == pytest.approx(snr, abs=0.05)
    s_sig = np.abs(np.fft.rfft(amp.reshape(-1, nt), axis=-1)).mean(0)
    s_noi = np.abs(np.fft.rfft((out - amp).reshape(-1, nt), axis=-1)).mean(0)
    assert np.corrcoef(s_sig, s_noi)[0, 1] > 0.9      # noise shares the data spectrum


def test_read_petrel_horizon():
    txt = ("#\n# header\n#\nST0202\nHOR\nSTAT\nTIME\n,File creator = x\n"
           "10133.0,2536.0,431848.87,6479135.99,2783.99\n10134.0,2536.0,431851.90,6479148.12,2784.85\n")
    a = read_petrel_horizon(txt)
    assert a.shape == (2, 5) and a[1, 4] == pytest.approx(2784.85)


@pytest.mark.skipif(not (os.path.exists(os.path.join(VOLVE_ROOT, NEAR)) and os.path.exists(PICKS)),
                    reason="Volve data not available")
def test_real_volve_reference():
    from hcclust.data.volve_real import build_volve_reference
    from hcclust.io.segy import SegyFile
    from hcclust.io.survey import survey_from_headers
    sf = SegyFile(os.path.join(VOLVE_ROOT, NEAR))
    c = sf.coordinates_sample(500)
    sv = survey_from_headers(c[:, 0], c[:, 1], c[:, 2], c[:, 3])
    assert sv.bin_size[0] == pytest.approx(12.5, abs=0.01)
    ils, xls = np.arange(10010, 10261), np.arange(2110, 2351)
    t = np.round(np.arange(2.30, 3.0001, 0.004), 6)
    dcfg = {"wells": {"cpi_zip": "Well logs/05.PETROPHYSICAL INTERPRETATION.zip", "picks": PICKS,
                      "cutoffs": {"vsh_cut": 0.5, "phi_cut": 0.08, "sw_cut": 0.6}}}
    ref = build_volve_reference(VOLVE_ROOT, dcfg, sv, ils, xls, t, (25, 151))
    assert len(ref["wells"]) >= 10
    n = np.bincount(ref["label"], minlength=3)
    assert n.min() > 50                              # all three classes represented
    assert len(np.unique(ref["lin"])) == len(ref["lin"])


# ----------------------------------------------------------------------------- directional surveys and checkshots
_SURVEY_TXT = """HEADER INFORMATION (all units in Statoil default)
----------------------------------------------------------------
WELL NAME: F-99
WELLBORE NAME: 15/9-F-99 A
Datum Name: Rotary Table(50.00m)
----------------------------------------------------------------
KB-MSL: 50.00m
Geo Datum: European 1950 - Mean
----------------------------------------------------------------
SURVEY LIST
MD        Inc       Azim      TVD       X-Offset (E/W)  Y-Offset (N/S)  UTM E/W         UTM N/S         DLS
m RKB     deg       deg       m RKB     m               m               m               m               deg/30m
100.00    0.00      0.00      100.00    0.000           0.000           435000.000      6478000.000     0.00
1100.00   0.00      0.00      1100.00   0.000           0.000           435000.000      6478000.000     0.00
2100.00   60.00     90.00     1900.00   500.000         0.000           435500.000      6478000.000     1.80
"""


def test_parse_volve_survey_header_and_tvdss():
    from hcclust.io.wells import parse_volve_survey
    df = parse_volve_survey(_SURVEY_TXT)
    assert len(df) == 3 and df.attrs["kb_msl_m"] == 50.0 and df.attrs["wellbore"] == "15/9-F-99 A"
    assert np.allclose(df.TVDSS, [50.0, 1050.0, 1850.0])
    assert np.isclose(df.EASTING.iloc[-1], 435500.0)


def test_position_from_survey_uses_tvdss_for_twt():
    import pandas as pd
    from hcclust.data.volve_real import position_from_survey
    from hcclust.io.wells import parse_volve_survey
    sv = parse_volve_survey(_SURVEY_TXT)
    picks = pd.DataFrame({"DEPTH": [1100.0, 2100.0], "TVDSS": [-1050.0, -1850.0], "TWT": [1000.0, 1800.0]})
    md = np.array([1100.0, 1600.0, 2100.0, 2200.0, 2400.0])
    p = position_from_survey(sv, picks, md, grad_ms_per_m=1.0, intercept_ms=0.0, max_extrapolation_md=150.0)
    assert np.isclose(p["tvd"][1], 1450.0) and np.isclose(p["twt"][1], 1400.0)   # TWT follows TVDSS, not MD
    assert np.isclose(p["x"][1], 435250.0)
    assert np.isfinite(p["x"][3]) and np.isnan(p["x"][4])                       # extrapolation limit
    assert p["extrapolated"][3] and not p["extrapolated"][1]


_CHECKSHOT_TXT = """Vertical time-depth pairs from VSP survey
Curve name                              : TZV_TIME_CHECKSHOT_OPTIMIZED
Depth datum                     : MSL
 MD RKB   TVD - MSL    TWT
    m         m         ms

 2500.00   2400.00   2300.00
 2600.00   2500.00   2356.00
 2600.00   2500.00   2356.00
 2700.00   2600.00   2412.00
 2800.00   2700.00   2468.00
 2900.00   2800.00   2524.00
"""

_VSURV_TXT = """RECNO    MD/RKB            TVD/RKB           TVD/MSL           S-R               T                 TV                TH-S              TC                TL
    1    0.11000000D+03    0.11000000D+03    0.85000000D+02    0.00000000D+00    0.54803789D-01    0.54803789D-01    0.27063598D-02    0.57510149D-01    0.57442360D-01
    2    0.11400000D+04    0.10799849D+04    0.10549849D+04    0.00000000D+00    0.54831028D+00    0.54831028D+00    0.27063598D-02    0.55101663D+00    0.43396139D+00
"""


def test_parse_checkshot_table_and_vsp_listing(tmp_path):
    import zipfile
    from hcclust.io.wells import parse_checkshot_table, parse_vsp_listing, read_volve_checkshots
    d = parse_checkshot_table(_CHECKSHOT_TXT)
    assert len(d) == 6 and d.attrs["md_datum"] == "RKB"
    assert np.isclose(d.TVDSS.iloc[0], 2400.0) and np.isclose(d.TWT.iloc[-1], 2524.0)
    v = parse_vsp_listing(_VSURV_TXT)
    assert len(v) == 2 and np.isclose(v.TVDSS.iloc[1], 1054.9849)
    assert np.isclose(v.TWT.iloc[1], 2000 * 0.55101663)  # TWT = 2 x TC
    z = tmp_path / "vsp.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("08.VSP_VELOCITY/15_9-F-11 T2/TZV_TIME_CHECKSHOT_3.ASC", _CHECKSHOT_TXT)
        zf.writestr("08.VSP_VELOCITY/15_9-F-11 T2/TZV_TIME_CHECKSHOT_1-3_INF_1.ASC", "OPERATOR : X\n")
        zf.writestr("08.VSP_VELOCITY/15_9-19 B&BT2/STATOIL_VSURV_ST9B.LIST", _VSURV_TXT * 3)
    cs = read_volve_checkshots(str(z))
    assert set(cs) == {"15/9-F-11T2", "15/9-19B", "15/9-19BT2"}
    f = cs["15/9-F-11T2"]
    assert len(f) == 5 and f.attrs["n_dropped"] == 1 and f.attrs["curve"] == "TZV_TIME_CHECKSHOT_OPTIMIZED"
    assert np.all(np.diff(cs["15/9-19BT2"].TWT) > 0)  # repeated listing levels dropped


def test_checkshot_comparison_matches_consistent_tie():
    from hcclust.io.wells import parse_checkshot_table
    from hcclust.volve_checkshots import checkshot_comparison
    cs = parse_checkshot_table(_CHECKSHOT_TXT)
    cs = cs.drop_duplicates().reset_index(drop=True)
    cs.attrs.update({"source": "a", "kind": "checkshot", "curve": "X"})
    key = "15/9-F-11T2"
    md = np.arange(2550.0, 2850.0, 0.5)
    cpi = {key: pd.DataFrame({"PHIF": 0.25, "SW": 0.3, "VSH": 0.1}, index=pd.Index(md, name="DEPTH"))}
    # picks exactly on the checkshot relation (TVDSS negative up in the picks file)
    picks = pd.DataFrame({"WELL": ["NO 15/9-F-11 T2"] * 3, "DEPTH": [2500.0, 2700.0, 2900.0],
                          "TVDSS": [-2400.0, -2600.0, -2800.0], "TWT": [2300.0, 2412.0, 2524.0],
                          "EASTING": 0.0, "NORTHING": 0.0})
    sv = pd.DataFrame({"MD": [0.0, 4000.0], "TVDSS": [-100.0, 3900.0], "EASTING": 0.0, "NORTHING": 0.0})
    t = np.arange(2.2, 2.7, 0.004)
    df, grad = checkshot_comparison(cpi, picks, {key: sv}, {key: cs}, t, (0, t.size))
    r = df.iloc[0]
    assert r.cpi_n > 100 and r.cpi_max_abs_ms < 1e-6 and r.cpi_same_time_sample_frac == 1.0
    assert abs(r.tvd_vs_survey_median_m) < 1e-6 and r.picks_window_max_abs_ms < 1e-6
    assert np.isclose(r.gradient_ms_per_m, 0.56)
