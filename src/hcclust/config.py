"""YAML configuration with ``extends:`` inheritance, env/CLI overrides and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike, overrides: dict | None = None) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = deep_merge(base, cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    env_root = os.environ.get("HCCLUST_DATA_ROOT")
    if env_root:
        cfg.setdefault("project", {})["data_root"] = env_root
    cfg.setdefault("project", {})["config_path"] = str(path)
    return cfg


# settings that depend on the computer, not on the analysis: left out of the configuration hash and of shared files
MACHINE_KEYS = ("config_path", "data_root", "progress")
# folder names do not affect the results either: hashed with their default values
DEFAULT_FOLDERS = {"output_dir": "output", "cache_dir": "cache"}


def config_hash(cfg: dict) -> str:
    """First 12 hex digits of the SHA-256 of the configuration without the machine-specific settings
    (``project.config_path``, ``project.data_root``, ``project.progress``) and with the default output and cache
    folders: the same analysis gives the same hash on every computer and in every output folder."""
    c = copy.deepcopy(cfg)
    for k in MACHINE_KEYS:
        c.get("project", {}).pop(k, None)
    for k, v in DEFAULT_FOLDERS.items():
        if k in c.get("project", {}):
            c["project"][k] = v
    blob = json.dumps(c, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def portable_path(path, cfg: dict):
    """``path`` with the local data folder replaced by ``<data_root>`` (for metadata that is shared)."""
    if path is None:
        return None
    p = str(path).replace("\\", "/")
    root = str(cfg.get("project", {}).get("data_root", "")).replace("\\", "/").rstrip("/")
    if root and (p == root or p.startswith(root + "/")):
        return "<data_root>" + p[len(root):]
    return p


def portable_config(cfg: dict) -> dict:
    """Copy of the configuration without local paths: data_root as ``<data_root>``, config_path relative."""
    c = copy.deepcopy(cfg)
    proj = c.setdefault("project", {})
    if "data_root" in proj:
        proj["data_root"] = "<data_root>"
    if proj.get("config_path"):
        try:
            proj["config_path"] = Path(proj["config_path"]).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            proj["config_path"] = Path(proj["config_path"]).name
    return c


def section_hash(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def parse_set_overrides(items: list[str] | None) -> dict:
    """Parse CLI ``--set a.b.c=value`` items (value parsed as YAML)."""
    out: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
