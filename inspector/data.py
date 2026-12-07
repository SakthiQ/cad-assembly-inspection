"""Loading the inspection data: CAD render, part mask, part list (JSON) and real photos.

The data provided for the assignment does not follow the naming in the brief
(`<>_Real.jpeg`, `<>_CAD.png`, ...).  It uses `BG_*.png` (real photo),
`FG_*.png` (CAD render), `Mask_*.bmp` and `0000.json`.  The JSON in one case
also refers to a mask file name that does not exist.  This module accepts both
naming schemes and never relies on the file name written inside the JSON.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# role -> glob patterns, first match wins
_PATTERNS = {
    "cad": ["FG_*.png", "*_CAD.png", "*_CAD.*"],
    "mask": ["Mask_*.bmp", "*_Mask.png", "*_Mask.*"],
    "json": ["*PartNamesToPixelMap.json", "*.json"],
    "real": ["BG_*.png", "*_Real.jpeg", "*_Real.jpg", "*_Real.png"],
}


@dataclass
class Case:
    """One inspection case: a CAD view with its mask, and one or more real photos."""

    name: str
    folder: Path
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: list[Path] = field(default_factory=list)


@dataclass
class PartSpec:
    stencil: int
    name: str


def _first(folder: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0]
    return None


def _case_name(folder: Path, root: Path) -> str:
    """The Drive download keeps the first case in its top folder (there is no
    'TestCase1' sub-folder), and that top folder may be `root` itself or sit one
    level down (e.g. data/drive-download-.../).  Call it TestCase1 either way, so
    names match eval/expected.json however the download was unpacked."""
    if folder == root or folder.name.lower().startswith("drive-download"):
        return "TestCase1"
    return folder.name


def discover_cases(root: str | Path) -> list[Case]:
    """Find every folder under `root` that contains a CAD image, a mask and a JSON."""
    root = Path(root)
    cases = []
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        cad, mask, js = (_first(folder, _PATTERNS[k]) for k in ("cad", "mask", "json"))
        if not (cad and mask and js):
            continue
        reals: list[Path] = []
        for pat in _PATTERNS["real"]:
            reals += [p for p in sorted(folder.glob(pat)) if p not in reals]
        cases.append(Case(_case_name(folder, root), folder, cad, mask, js, reals))
    return cases


def load_part_list(json_path: str | Path) -> list[PartSpec]:
    """Read the part list.

    Accepts the provided format
    ``{"<any file name>": [{"Name": ..., "StencilValue": ...}, ...]}``
    and the simpler ``{"part name": pixel_value}`` format from the brief.
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    parts: list[PartSpec] = []
    if isinstance(data, dict) and data and all(isinstance(v, (int, float)) for v in data.values()):
        parts = [PartSpec(int(v), str(k)) for k, v in data.items()]
    else:
        entries = data if isinstance(data, list) else next(iter(data.values()))
        for e in entries:
            parts.append(PartSpec(int(e["StencilValue"]), str(e["Name"]).strip()))
    return sorted(parts, key=lambda p: p.stencil)


def read_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def read_stencil(path: str | Path, expected_values: list[int] | None = None) -> np.ndarray:
    """Return the mask as a 2-D array of part ids.

    The ids are small integers (1..32), so the mask looks black when viewed.
    In the provided BMPs the ids live in one colour channel only (red); the
    other channels are zero.  We pick the channel that best matches the
    expected ids instead of hard-coding it, so a grey-scale mask also works.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim == 2:
        return raw
    expected = set(expected_values or [])
    best, best_score = raw[..., 0], -1
    for c in range(raw.shape[2]):
        vals = set(np.unique(raw[..., c]).tolist()) - {0}
        score = len(vals & expected) if expected else len(vals)
        if score > best_score:
            best, best_score = raw[..., c], score
    return best
