"""The distributed results: same hash in every output folder, and tables that cannot be rebuilt are kept."""
import pandas as pd

from hcclust.config import config_hash
from hcclust.reporting.tables import TableWriter


def test_hash_ignores_output_and_cache_folder():
    base = {"project": {"output_dir": "output", "cache_dir": "cache", "n_clusters": 6}}
    other = {"project": {"output_dir": "output_repro", "cache_dir": "/tmp/cache", "n_clusters": 6}}
    changed = {"project": {"output_dir": "output", "cache_dir": "cache", "n_clusters": 5}}
    assert config_hash(base) == config_hash(other) != config_hash(changed)


def test_tables_without_inputs_are_kept(tmp_path):
    (tmp_path / "Table12_x.csv").write_text("a\n1\n")
    tw = TableWriter(tmp_path)
    tw.write("Table1_x", pd.DataFrame({"a": [1]}), "caption")
    assert tw.finalize() == ["Table12_x"]
    assert (tmp_path / "Table12_x.csv").exists() and (tmp_path / "Table1_x.csv").exists()
