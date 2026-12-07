"""End-to-end inspection of one real photo against its CAD case."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .data import Case, load_part_list, read_bgr, read_stencil
from .features import DinoFeatures
from .parts import extract_parts
from .registration import register
from .report import render_panel, write_results
from .verify import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, PartResult, Settings, inspect


@dataclass
class InspectionOutput:
    case: str
    image: str
    results: list[PartResult]
    registration_score: float
    seconds: float
    panel_path: Path

    def counts(self) -> dict[str, int]:
        return {k: sum(r.status == k for r in self.results) for k in (PRESENT, MISSING, SUSPECT, NOT_VISIBLE)}


def alignment_quality(score: float) -> str:
    """Put the registration score in words.

    The score is the correlation between CAD edges and photo edges after
    alignment.  A render and a photo never match perfectly (texture, shadows,
    background), so even a correct alignment scores well below 1: 0.44-0.67 on
    the provided photos.  Deliberately wrong inputs (the other case's photo, or
    the right photo shifted by 15 %) score -0.06 to 0.10.
    """
    if score >= 0.30:
        return "good"
    if score >= 0.15:
        return "uncertain"
    return "failed"


def run_case(case: Case, real_path: Path, out_dir: Path, extractor: DinoFeatures,
             settings: Settings | None = None) -> InspectionOutput:
    t0 = time.time()
    specs = load_part_list(case.json_path)
    cad = read_bgr(case.cad_path)
    stencil = read_stencil(case.mask_path, [s.stencil for s in specs])
    parts = extract_parts(stencil, specs)
    real = read_bgr(real_path)

    reg = register(cad, real, stencil)
    results = inspect(cad, real, parts, reg, extractor, settings)
    secs = time.time() - t0

    stem = out_dir / case.name / real_path.stem
    counts = {k: sum(r.status == k for r in results) for k in (PRESENT, MISSING, SUSPECT, NOT_VISIBLE)}
    quality = alignment_quality(reg.score)
    if quality == "failed":
        verdict = "ALIGNMENT FAILED - results unreliable"
    else:
        verdict = "ASSEMBLY OK" if counts[MISSING] == 0 and counts[SUSPECT] == 0 else "ATTENTION NEEDED"
    title = f"{verdict}  -  {case.name} / {real_path.name}"
    subtitle = (f"{len(specs)} parts in CAD list  |  CAD-photo alignment: {quality} "
                f"(edge match {reg.score:.2f}; a wrong photo scores about 0.1)  |  "
                f"DINOv2 part check  |  {secs:.0f}s on CPU")
    panel = render_panel(cad, real, results, title, subtitle, stem.with_name(stem.name + "_panel.png"))
    write_results(results, {"case": case.name, "image": real_path.name,
                            "registration_score": round(reg.score, 4),
                            "alignment_quality": quality,
                            "homography_cad_to_real": reg.H.round(6).tolist(),
                            "counts": counts}, stem)
    return InspectionOutput(case.name, real_path.name, results, reg.score, secs, panel)
