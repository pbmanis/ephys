# Claude added 2026-10-28: save/restore a whole alignment session beside the day data.
"""Persist an alignment session (atlas sectioning + mosaic importer) per day.

One JSON file, ``cn_alignment_session.json``, lives in the acq4 day directory
(the top-level ``yyyy.mm.dd_nnn`` folder) so that the atlas sectioning and the
slice-stack alignment can be recovered between runs. Mosaic files are stored as
paths relative to the day directory, so the day folder can be moved or mounted
elsewhere and the file still resolves.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

SESSION_NAME = "cn_alignment_session.json"
VERSION = 1


def session_path(day_dir) -> Path:
    return Path(day_dir) / SESSION_NAME


def rel_path(path, day_dir) -> str:
    """``path`` relative to ``day_dir`` when it lies beneath it, else absolute."""
    p = Path(path)
    try:
        return str(p.relative_to(day_dir))
    except ValueError:
        return str(p)


def abs_path(path, day_dir) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(day_dir) / p


def _jsonable(obj):
    """numpy arrays/scalars -> plain lists/numbers so ``json`` can write them."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def save_session(day_dir, sectioning: Optional[dict], mosaics: Optional[dict]) -> Path:
    """Write the session file for ``day_dir`` (previous one kept as ``.bak``)."""
    path = session_path(day_dir)
    doc = {
        "version": VERSION,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "day_dir": str(day_dir),
        "sectioning": sectioning,
        "mosaics": mosaics,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=_jsonable))
    if path.exists():
        os.replace(path, path.with_suffix(".json.bak"))
    os.replace(tmp, path)
    return path


def load_session(day_dir) -> Optional[dict]:
    """Return the session saved for ``day_dir``, or None if absent/unreadable."""
    path = session_path(day_dir)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None
    return doc if isinstance(doc, dict) else None
