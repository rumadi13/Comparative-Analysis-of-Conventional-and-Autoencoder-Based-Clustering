"""Data files inside zip archives are found, extracted once to the cache and returned as local paths."""
import os
import zipfile

from hcclust.io.archive import first_existing, locate, resolve, resolve_glob


def _make_zip(root):
    zp = os.path.join(root, "Proj.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Proj/.survey", "survey-text")
        z.writestr("Proj/WellInfo/A.well", "a")
        z.writestr("Proj/WellInfo/B.well", "b")
        z.writestr("Proj/WellInfo/B.log", "x")
        z.writestr("Proj/Seismics/cube.bin", b"\x00\x01" * 1000)
    return zp


def test_resolve_extracts_member_once(tmp_path):
    root, cache = tmp_path / "data", tmp_path / "cache"
    root.mkdir()
    _make_zip(str(root))
    p = resolve(str(root), "Proj/Seismics/cube.bin", str(cache))
    assert p == str(cache / "archives" / "Proj" / "Seismics" / "cube.bin")
    assert open(p, "rb").read() == b"\x00\x01" * 1000
    mtime = os.path.getmtime(p)
    assert resolve(str(root), "Proj/Seismics/cube.bin", str(cache)) == p   # reused, not re-extracted
    assert os.path.getmtime(p) == mtime
    assert open(resolve(str(root), "Proj/.survey", str(cache))).read() == "survey-text"
    assert locate(str(root), "Proj/.survey")[1] == "Proj/.survey"


def test_resolve_prefers_plain_files_and_reports_missing(tmp_path):
    root = tmp_path / "data"
    (root / "Proj").mkdir(parents=True)
    (root / "Proj" / "x.txt").write_text("plain")
    assert resolve(str(root), "Proj/x.txt", str(tmp_path / "c")) == os.path.join(str(root), "Proj/x.txt")
    missing = resolve(str(root), "Proj/none.txt", str(tmp_path / "c"))
    assert not os.path.exists(missing)


def test_resolve_glob_in_archive(tmp_path):
    root, cache = tmp_path / "data", tmp_path / "cache"
    root.mkdir()
    _make_zip(str(root))
    hits = resolve_glob(str(root), "Proj/WellInfo/*.well", str(cache))
    assert [os.path.basename(h) for h in hits] == ["A.well", "B.well"]
    assert all(os.path.exists(h) for h in hits)


def test_first_existing(tmp_path):
    (tmp_path / "b.csv").write_text("x")
    assert first_existing(str(tmp_path), ["a.csv", "b.csv"]) == os.path.normpath(str(tmp_path / "b.csv"))
    assert first_existing(str(tmp_path), "a.csv") == os.path.normpath(str(tmp_path / "a.csv"))
