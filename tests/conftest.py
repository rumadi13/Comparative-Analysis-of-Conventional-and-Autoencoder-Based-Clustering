import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# real-data tests run only when the data are present (HCCLUST_DATA_ROOT, default <repository>/data); else skipped
DATA_ROOT = os.environ.get("HCCLUST_DATA_ROOT", os.path.join(os.path.dirname(__file__), "..", "data"))
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "cache")


def data_file(relpath):
    """Real-data file under DATA_ROOT (zip members are extracted once into cache/archives); None if absent."""
    from hcclust.io.archive import resolve
    try:
        p = resolve(DATA_ROOT, relpath, CACHE_DIR) if os.path.isdir(DATA_ROOT) else None
    except Exception:
        return None
    return p if p and os.path.exists(p) else None
