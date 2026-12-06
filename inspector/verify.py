"""Decide, for every visible part, whether it is present in the real photo.

For each part we look at a window around the place where the (aligned) CAD
says the part should be, and ask one question with two possible answers:

    "Does this spot in the photo look more like the CAD *part*,
     or more like the *surfaces around it* (what you would see if the
     part were not there)?"

Both answers are described with DINOv2 patch features taken from the CAD
render itself, so no training data and no hand-tuned colour rules are needed.

    evidence = mean over part patches of  [ sim(photo, CAD part)
                                            - sim(photo, CAD surrounding surfaces) ]

evidence > 0 means the photo looks more like the part than like bare surface.

A second, independent check compares parts of the same *family* (e.g. the
five identical bolt heads) with each other in the photo.  A part that is
there but looks unlike its siblings (damaged, covered, wrong part) is
flagged as SUSPECT for a human to look at.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import DinoFeatures
from .parts import VISIBLE, Part
from .registration import Registration

PRESENT, MISSING, SUSPECT, NOT_VISIBLE = "PRESENT", "MISSING", "SUSPECT", "NOT VISIBLE"


@dataclass
class Settings:
    window_scale: float = 2.5        # window side = scale * part size
    min_window_frac: float = 0.055   # ...but at least this fraction of image width
    max_shift_frac: float = 0.30     # local re-alignment limit, as fraction of part size
    evidence_threshold: float = 0.06  # below -> MISSING
    evidence_scale: float = 0.04     # softness of the confidence curve
    peer_drop: float = 0.15          # similarity drop vs. siblings that makes a part SUSPECT
    min_family_size: int = 3
    cad_lookalike: float = 0.80      # CAD similarity needed to count two parts as siblings


@dataclass
class PartResult:
    part: Part
    status: str
    confidence: float = 0.0                    # 0..1, confidence in the status
    evidence: float | None = None
    peer_similarity: float | None = None
    peer_reference: float | None = None
    shift_px: tuple[float, float] = (0.0, 0.0)  # local offset photo vs CAD (full-res px)
    contour_real: list[np.ndarray] = field(default_factory=list)
    contour_cad: list[np.ndarray] = field(default_factory=list)
    note: str = ""


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _edge(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(m / (np.percentile(m, 99) + 1e-6), (0, 0), 3.0)


def _local_shift(cad_w: np.ndarray, real: np.ndarray, bbox: tuple[int, int, int, int],
                 max_shift: float) -> tuple[float, float]:
    """Small translation that best lines up the part's edges in the photo.

    The global alignment is one transform for the whole object, so individual
    small parts can still be 10-50 px off.  We take the CAD edges around the
    part and slide them over the photo edges within +-max_shift pixels
    (exhaustive template search), keeping the best-correlating offset.
    """
    h, w = real.shape[:2]
    x0, y0, x1, y1 = bbox
    m = int(0.25 * max(x1 - x0, y1 - y0))
    tx0, ty0, tx1, ty1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    s = int(max_shift)
    sx0, sy0, sx1, sy1 = max(0, tx0 - s), max(0, ty0 - s), min(w, tx1 + s), min(h, ty1 + s)
    f = min(1.0, 96.0 / max(tx1 - tx0, ty1 - ty0))           # work at ~96 px template size
    tmpl = cv2.resize(_edge(cad_w[ty0:ty1, tx0:tx1]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    srch = cv2.resize(_edge(real[sy0:sy1, sx0:sx1]), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if srch.shape[0] < tmpl.shape[0] or srch.shape[1] < tmpl.shape[1] or tmpl.std() < 1e-6:
        return 0.0, 0.0
    score = cv2.matchTemplate(srch, tmpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, (bx, by) = cv2.minMaxLoc(score)
    dx = bx / f + sx0 - tx0
    dy = by / f + sy0 - ty0
    return float(dx), float(dy)


def _contours(mask: np.ndarray) -> list[np.ndarray]:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cnts if cv2.contourArea(c) > 20]


def inspect(cad: np.ndarray, real: np.ndarray, parts: list[Part], reg: Registration,
            extractor: DinoFeatures, settings: Settings | None = None) -> list[PartResult]:
    st = settings or Settings()
    h, w = real.shape[:2]
    size = (w, h)

    # labels of all *visible* (cleaned) parts in the CAD frame, then warped into the photo frame
    labels = np.zeros(cad.shape[:2], np.uint8)
    for p in sorted((p for p in parts if p.visibility == VISIBLE), key=lambda p: -p.area):
        labels[p.region] = p.stencil              # small parts drawn last, on top
    labels_w = reg.warp_image(labels, size, nearest=True)
    cad_w = reg.warp_image(cad, size)

    results: dict[int, PartResult] = {}
    jobs = []
    for p in parts:
        if p.visibility != VISIBLE:
            note = "hidden from this camera view" if p.raw_pixels == 0 else "too small in this view to judge"
            results[p.stencil] = PartResult(p, NOT_VISIBLE, note=note,
                                            contour_cad=_contours(p.region) if p.region is not None else [])
            continue
        part_w = labels_w == p.stencil
        if part_w.sum() < 50:
            results[p.stencil] = PartResult(p, NOT_VISIBLE, note="falls outside the photo")
            continue
        ys, xs = np.nonzero(part_w)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        part_size = max(x1 - x0, y1 - y0)
        side = int(max(part_size * st.window_scale, st.min_window_frac * w))
        side = min(side, w, h)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        wx0 = int(np.clip(cx - side // 2, 0, w - side))
        wy0 = int(np.clip(cy - side // 2, 0, h - side))
        win = (slice(wy0, wy0 + side), slice(wx0, wx0 + side))

        dx, dy = (0.0, 0.0)
        if part_size < 0.5 * side:   # small parts: refine their local position
            dx, dy = _local_shift(cad_w, real, (x0, y0, x1, y1), st.max_shift_frac * part_size)
        rx0 = int(np.clip(wx0 + round(dx), 0, w - side))
        ry0 = int(np.clip(wy0 + round(dy), 0, h - side))
        real_win = real[ry0:ry0 + side, rx0:rx0 + side]
        jobs.append((p, win, real_win, (rx0 - wx0, ry0 - wy0)))

    # --- DINOv2 two-hypothesis test --------------------------------------------------
    descs: dict[int, np.ndarray] = {}       # photo appearance of each part
    cad_descs: dict[int, np.ndarray] = {}   # CAD appearance of each part
    for p, win, real_win, shift in jobs:
        f_cad, f_real = extractor([cad_w[win], real_win])
        G = extractor.grid
        lab = labels_w[win]
        frac = cv2.resize((lab == p.stencil).astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)
        P = frac >= 0.5
        if P.sum() < 2:
            P = frac >= max(frac.max() * 0.6, 1e-3)
        cP = f_cad[P].mean(0)
        cP /= np.linalg.norm(cP)
        rP = f_real[P]                                       # photo patches where the part should be

        # "part absent" hypothesis: the surfaces around the part in the CAD window
        # (whatever the part sits on or next to).  Background (id 0) is excluded because
        # the render background is plain black while the photo background is a scene.
        lab_g = cv2.resize(lab, (G, G), interpolation=cv2.INTER_NEAREST)
        ctx = (frac < 0.05) & (lab_g > 0)
        if ctx.sum() < 3:
            ctx = frac < 0.05
        cB = f_cad[ctx].mean(0)
        cB /= np.linalg.norm(cB)
        sim_part = rP @ cP
        sim_bg = rP @ cB
        evidence = float((sim_part - sim_bg).mean())

        d = rP.mean(0)
        descs[p.stencil] = d / np.linalg.norm(d)
        cad_descs[p.stencil] = cP
        status = PRESENT if evidence >= st.evidence_threshold else MISSING
        # a missing part is drawn where the CAD says it belongs; a found part where it was found
        dx, dy = shift if status == PRESENT else (0, 0)
        real_contour = [c + np.array([dx, dy], np.int32) for c in _contours(labels_w == p.stencil)]
        results[p.stencil] = PartResult(p, status,
                                        evidence=evidence, shift_px=(float(dx), float(dy)),
                                        contour_real=real_contour, contour_cad=_contours(p.region))

    # --- family (sibling) consistency -------------------------------------------------
    families: dict[str, list[int]] = {}
    for sid in descs:
        families.setdefault(results[sid].part.family, []).append(sid)
    for fam, ids in families.items():
        present = [i for i in ids if results[i].status == PRESENT]
        sims = {}
        for i in present:
            # siblings = same family AND similar-looking in the CAD view (a bolt seen
            # end-on is not comparable with the same bolt type seen side-on)
            peers = [j for j in present if j != i and cad_descs[i] @ cad_descs[j] >= st.cad_lookalike]
            if len(peers) + 1 < st.min_family_size:
                continue
            others = np.stack([descs[j] for j in peers]).mean(0)
            sims[i] = float(descs[i] @ (others / np.linalg.norm(others)))
        if not sims:
            continue
        ref = float(np.median(list(sims.values())))
        for i, s in sims.items():
            results[i].peer_similarity, results[i].peer_reference = s, ref
            if s < ref - st.peer_drop:
                results[i].status = SUSPECT
                results[i].note = "present, but looks different from identical parts"

    # --- confidence & notes ------------------------------------------------------------
    for r in results.values():
        if r.evidence is None:
            continue
        margin = (r.evidence - st.evidence_threshold) / st.evidence_scale
        if r.status == MISSING:
            r.confidence = _sigmoid(-margin)
            r.note = r.note or "photo looks like bare surface here"
        elif r.status == SUSPECT:
            gap = (r.peer_reference - r.peer_similarity - st.peer_drop) / 0.05
            r.confidence = _sigmoid(gap)
        else:
            r.confidence = _sigmoid(margin)
    return [results[p.stencil] for p in parts]
