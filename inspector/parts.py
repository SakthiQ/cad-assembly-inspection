"""Turn the raw stencil mask into clean, checkable part regions.

Two facts about the provided masks drive this module:

1. Many parts listed in the JSON have **no pixels** in the mask: they are on
   the far side of the assembly and cannot be seen from this camera view.
   They must be reported as "not visible", never as "missing".
2. The renderer leaves **anti-aliasing noise**: hundreds of isolated pixels
   carrying a part id along the edges of other parts.  A part that only
   exists as this kind of noise is not really visible either.  We remove it
   with a morphological opening and a minimum component area.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .data import PartSpec

HIDDEN = "hidden"          # zero pixels in the mask
TOO_SMALL = "too_small"    # only noise / slivers visible - cannot be judged
VISIBLE = "visible"


@dataclass
class Part:
    stencil: int
    name: str
    family: str
    raw_pixels: int
    area: int                      # pixels after cleaning
    visibility: str
    region: np.ndarray | None      # bool mask (CAD frame, full resolution)
    bbox: tuple[int, int, int, int] | None  # x, y, w, h


def family_of(name: str) -> str:
    """'large_washer_5' -> 'large_washer', 'Bolts_M8_4' -> 'Bolts_M8',
    'hex nut ..._BRep_1.019' -> 'hex nut ..._BRep'.  Parts of the same family
    are identical hardware, which lets us compare them with each other."""
    fam = name.strip()
    while True:
        new = re.sub(r"[\s_\-.]+\d+$", "", fam)
        if new == fam or not new:
            break
        fam = new
    return fam.lower()


def extract_parts(
    stencil: np.ndarray,
    specs: list[PartSpec],
    min_area_frac: float = 3.0e-4,
    min_component_frac: float = 4.0e-5,
) -> list[Part]:
    """Build one `Part` per JSON entry.

    min_area_frac:       a part needs at least this fraction of the image
                         (~3,600 px on a 12 MP image) to be judged reliably.
    min_component_frac:  connected pieces smaller than this are treated as
                         rendering noise and dropped.
    """
    total = stencil.size
    min_comp = max(30, int(min_component_frac * total))
    min_area = max(200, int(min_area_frac * total))
    kernel = np.ones((5, 5), np.uint8)
    parts = []
    for spec in specs:
        raw = stencil == spec.stencil
        n_raw = int(raw.sum())
        fam = family_of(spec.name)
        if n_raw == 0:
            parts.append(Part(spec.stencil, spec.name, fam, 0, 0, HIDDEN, None, None))
            continue
        opened = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        keep = np.zeros(raw.shape, bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_comp:
                keep |= lab == i
        area = int(keep.sum())
        if area < min_area:
            parts.append(Part(spec.stencil, spec.name, fam, n_raw, area, TOO_SMALL, None, None))
            continue
        ys, xs = np.nonzero(keep)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        parts.append(Part(spec.stencil, spec.name, fam, n_raw, area, VISIBLE, keep, bbox))
    return parts
