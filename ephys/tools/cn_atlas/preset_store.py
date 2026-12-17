# Claude added 2026-10-28: per-user atlas-sectioning presets stored on disk.
"""Named sectioning presets, one JSON file each under ``~/.ephys/Section alignment``.

A preset holds the section plane (orientation, tilts, thickness, position,
display checkboxes, coordinate frame) but not a drawn line, oblique reslice or
bregma calibration, which belong to a particular animal / session.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

PRESET_KEYS = ("orientation", "tilt_u", "tilt_v", "thickness", "position",
               "show_outlines", "smooth_outlines", "clip_3d", "coord_frame")


def preset_dir() -> Path:
    d = Path.home() / ".ephys" / "Section alignment"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(name: str) -> Path:
    safe = re.sub(r"[^\w .+-]", "_", name).strip() or "preset"
    return preset_dir() / f"{safe}.json"


def list_presets() -> list:
    """Preset names (file stems), sorted."""
    return sorted(p.stem for p in preset_dir().glob("*.json"))


def save_preset(name: str, section_state: dict) -> Path:
    path = _file(name)
    data = {k: section_state[k] for k in PRESET_KEYS if k in section_state}
    path.write_text(json.dumps(data, indent=2))
    return path


def load_preset(name: str) -> Optional[dict]:
    try:
        data = json.loads(_file(name).read_text())
    except Exception:  # noqa: BLE001
        return None
    return data if isinstance(data, dict) else None


def delete_preset(name: str) -> None:
    _file(name).unlink(missing_ok=True)
