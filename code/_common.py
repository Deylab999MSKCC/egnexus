"""
Shared helpers for the egNexus pipeline.

Three things live here:

1. Config file loading: training and evaluation configs are YAML files.
   `load_config()` reads them, validates required keys, and returns a dict.

2. Manifest tracking: each training run has a manifest.json that records
   every step taken, with timestamps and input file info.

3. Label file copying: when a script consumes pos/neg files, it copies them
   into the run/eval directory for reproducibility.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml


# ----------------------------- Config loading -------------------------------

def load_config(config_path) -> dict:
    """Load a YAML config file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if config is None:
        raise ValueError(f"Config file is empty: {config_path}")
    return config


def require_keys(config: dict, keys: list, config_path=None) -> None:
    """Assert that all keys are present in the config; raise informatively if not."""
    missing = [k for k in keys if k not in config]
    if missing:
        loc = f" in {config_path}" if config_path else ""
        raise KeyError(f"Missing required keys{loc}: {', '.join(missing)}")


def resolve_run_dir(config: dict, base: str = "runs") -> Path:
    """Map a config's `run_name` field to runs/<run_name>/."""
    if "run_name" not in config:
        raise KeyError("Config must have a 'run_name' field")
    return Path(base) / config["run_name"]


# --------------------------------- Time -------------------------------------

def now_iso() -> str:
    """Current UTC time in ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


# ----------------------------- File metadata --------------------------------

def file_info(path) -> dict:
    """Stats for a file, used in manifest entries."""
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    try:
        n_lines = sum(1 for _ in open(path, "rb"))
    except Exception:
        n_lines = None
    return {
        "original_path": str(path.resolve()),
        "size_bytes":    path.stat().st_size,
        "line_count":    n_lines,
    }


# --------------------------- Manifest tracking ------------------------------

def append_manifest(run_dir, record: dict) -> None:
    """Append a step record to <run_dir>/manifest.json.

    Each record gets an automatic 'timestamp' field.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"

    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
    else:
        manifest = {
            "run_dir":    str(run_dir.resolve()),
            "created_at": now_iso(),
            "steps":      [],
        }

    rec = dict(record)
    rec["timestamp"] = now_iso()
    manifest["steps"].append(rec)

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)


# --------------------------- Label file copying -----------------------------

def copy_label_files(pos_src, neg_src, dest_dir):
    """
    Copy pos.txt and neg.txt into <dest_dir>/labels/ for reproducibility.

    Returns (pos_copy_path, neg_copy_path, pos_info_dict, neg_info_dict).
    """
    dest_dir = Path(dest_dir)
    labels_dir = dest_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    pos_src = Path(pos_src)
    neg_src = Path(neg_src)
    pos_dest = labels_dir / "pos.txt"
    neg_dest = labels_dir / "neg.txt"

    shutil.copy2(pos_src, pos_dest)
    shutil.copy2(neg_src, neg_dest)

    return pos_dest, neg_dest, file_info(pos_src), file_info(neg_src)


def copy_config_file(config_path, dest_dir, name: str = "config.yaml") -> Path:
    """Copy a config file into dest_dir for full provenance."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    shutil.copy2(config_path, dest)
    return dest
