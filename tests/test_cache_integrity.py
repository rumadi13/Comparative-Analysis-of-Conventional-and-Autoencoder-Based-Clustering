"""Atomic writes and detection of truncated result files (an interrupted run restarts where it stopped)."""
import numpy as np
import pytest

from hcclust.pipeline import _valid_prediction
from hcclust.utils import atomic_write


def test_valid_prediction_detects_truncated_files(tmp_path):
    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    with atomic_write(good) as fh:
        np.savez_compressed(fh, labels__eval=np.zeros(5, np.int16), k=6)
    bad.write_bytes(good.read_bytes()[:40])
    assert _valid_prediction(good) and not _valid_prediction(bad)


def test_atomic_write_leaves_nothing_on_failure(tmp_path):
    with pytest.raises(RuntimeError):
        with atomic_write(tmp_path / "x.bin") as fh:
            fh.write(b"partial")
            raise RuntimeError("interrupted")
    assert list(tmp_path.iterdir()) == []
