"""
Shared helpers for the egNexus pipeline.

- manifest tracking: each training run has a manifest.json that records
  every step taken, with timestamps and input/output file info
- label file copying: when a script consumes pos/neg files, it copies them
  into the run/eval directory so the run is self-documenting and
  reproducible even if the originals move
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def now_iso() -> str:
    """Current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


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


def append_manifest(run_dir, record: dict) -> None:
    """Append a step record to <run_dir>/manifest.json.

    Manifest structure:
        {
            "run_dir":    "/abs/path/to/run",
            "created_at": "iso timestamp",
            "steps":      [ {step record}, ... ]
        }

    Each record is whatever the caller wants to log; a `timestamp`
    field is added automatically.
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
