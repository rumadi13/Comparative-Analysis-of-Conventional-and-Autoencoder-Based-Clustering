"""Seeding, logging, timing, environment capture and small I/O helpers."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_LOGGER_NAME = "hcclust"


def get_logger(log_file: str | os.PathLike | None = None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if sys.stdout is not None and not any(isinstance(h, logging.StreamHandler) and
                                          not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = str(log_file)
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(log_file)
                   for h in logger.handlers):
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def set_seed(seed: int, n_threads: int | None = None):
    """Seed python, numpy and torch; make torch CPU kernels deterministic."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if n_threads:
            torch.set_num_threads(int(n_threads))
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover
        pass


@contextmanager
def timer():
    t = {"start": time.perf_counter(), "elapsed": 0.0}
    try:
        yield t
    finally:
        t["elapsed"] = time.perf_counter() - t["start"]


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def atomic_write(path, mode: str = "wb"):
    """Write to ``<path>.tmp`` and rename over ``path`` only when complete, so that an interrupted
    run (power loss, shutdown) never leaves a truncated result file behind."""
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    kw = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
    try:
        with open(tmp, mode, **kw) as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_json(obj, path):
    with atomic_write(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def keep_awake(enable: bool = True) -> bool:
    """Ask Windows not to enter idle sleep while this process runs (lid/power button still work)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enable else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:  # pragma: no cover
        return False


def pid_alive(pid: int) -> bool:
    """True if a process with this PID is running (never signals or kills it)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}
    for mod in ["numpy", "scipy", "pandas", "sklearn", "torch", "matplotlib", "yaml"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = None
    from . import __version__
    info["hcclust"] = __version__
    try:  # the commit is recorded only for a clean working tree (otherwise it would not describe the code run)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        stderr=subprocess.DEVNULL, text=True).strip()
        info["git_commit"] = None if dirty else commit
    except Exception:
        info["git_commit"] = None
    return info


def progress_factory(enabled: bool = True):
    if not enabled:
        return None
    try:
        from tqdm.auto import tqdm

        def _p(it, desc=None):
            return tqdm(it, desc=desc, leave=False, mininterval=2.0)
        return _p
    except ImportError:  # pragma: no cover
        return None
