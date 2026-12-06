"""Visual and machine-readable outputs.

* `render_panel` -> one self-explanatory image per inspection:
  CAD (expected) | Real photo (actual) | results table, with
  green = present, red = missing, orange = suspect, grey = not visible.
* `write_results` -> JSON + CSV with every score, for audits and dashboards.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .verify import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, PartResult

COLORS = {  # RGB
    PRESENT: (34, 177, 76),
    MISSING: (230, 40, 40),
    SUSPECT: (255, 150, 0),
    NOT_VISIBLE: (150, 150, 150),
}
BG = (250, 250, 250)
INK = (30, 30, 30)
MUTED = (110, 110, 110)


def _font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
            ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def short_name(name: str, n: int = 30) -> str:
    if name.lower().startswith("hex nut style"):
        name = "hex bolt head " + name.rsplit("_", 1)[-1]
    return name if len(name) <= n else name[: n - 1] + "…"


def _crop_box(contours: list[np.ndarray], shape, pad: float = 0.08):
    pts = np.vstack([c.reshape(-1, 2) for c in contours]) if contours else None
    h, w = shape[:2]
    if pts is None:
        return 0, 0, w, h
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    px, py = int((x1 - x0) * pad) + 20, int((y1 - y0) * pad) + 20
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def _draw_view(img_bgr, results: list[PartResult], which: str, target_h: int, big_area: int):
    """Draw outlines + id tags of each part onto a cropped, resized copy of the image."""
    key = "contour_cad" if which == "cad" else "contour_real"
    all_cnts = [c for r in results if r.status != NOT_VISIBLE for c in getattr(r, key)]
    x0, y0, x1, y1 = _crop_box(all_cnts, img_bgr.shape)
    crop = img_bgr[y0:y1, x0:x1]
    s = target_h / crop.shape[0]
    view = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    overlay = view.copy()
    tags = []
    order = sorted((r for r in results if r.status != NOT_VISIBLE and getattr(r, key)),
                   key=lambda r: -r.part.area)
    for r in order:
        col = COLORS[r.status]
        cnts = [((c - [x0, y0]) * s).astype(np.int32) for c in getattr(r, key)]
        large = r.part.area >= big_area
        if not large:
            cv2.drawContours(overlay, cnts, -1, col, -1)
        cv2.drawContours(view, cnts, -1, col, 3 if large else 4, cv2.LINE_AA)
        pts = np.vstack([c.reshape(-1, 2) for c in cnts])
        if large:   # tag at top-left corner of big parts
            tx, ty = pts[:, 0].min() + 8, pts[:, 1].min() + 8
        else:
            tx, ty = pts[:, 0].max() + 4, pts[:, 1].min() - 4
        tags.append((int(tx), int(ty), str(r.part.stencil), col))
    view = cv2.addWeighted(overlay, 0.30, view, 0.70, 0)
    pil = Image.fromarray(view)
    d = ImageDraw.Draw(pil)
    f = _font(max(14, target_h // 48), bold=True)
    placed: list[tuple[int, int, int, int]] = []
    for tx, ty, t, col in tags:
        bb = d.textbbox((tx, ty), t, font=f)
        while any(bb[0] < q[2] + 6 and bb[2] + 6 > q[0] and bb[1] < q[3] + 4 and bb[3] + 4 > q[1] for q in placed):
            ty += bb[3] - bb[1] + 8                    # nudge down until it no longer overlaps
            bb = d.textbbox((tx, ty), t, font=f)
        placed.append(bb)
        d.rounded_rectangle((bb[0] - 4, bb[1] - 2, bb[2] + 4, bb[3] + 2), 4, fill=col)
        d.text((tx, ty), t, font=f, fill=(255, 255, 255))
    return pil


def render_panel(cad_bgr, real_bgr, results: list[PartResult], title: str, subtitle: str,
                 out_path: str | Path, view_h: int = 900) -> Path:
    big_area = int(0.05 * cad_bgr.shape[0] * cad_bgr.shape[1])
    cad_v = _draw_view(cad_bgr, results, "cad", view_h, big_area)
    real_v = _draw_view(real_bgr, results, "real", view_h, big_area)

    checked = [r for r in results if r.status != NOT_VISIBLE]
    hidden = [r for r in results if r.status == NOT_VISIBLE]
    counts = {k: sum(r.status == k for r in results) for k in COLORS}

    table_w, gap, margin = 760, 30, 40
    header_h = 150
    W = margin * 2 + cad_v.width + real_v.width + table_w + gap * 2
    H = header_h + view_h + 120
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    f_title, f_sub, f_cap = _font(40, True), _font(24), _font(26, True)
    f_row, f_row_b, f_small = _font(21), _font(21, True), _font(19)

    d.text((margin, 22), title, font=f_title, fill=INK)
    d.text((margin, 76), subtitle, font=f_sub, fill=MUTED)
    # summary chips
    x = W - margin
    for k, label in [(NOT_VISIBLE, "not visible"), (SUSPECT, "suspect"), (MISSING, "missing"), (PRESENT, "present")]:
        txt = f"{counts[k]} {label}"
        tw = d.textlength(txt, font=f_cap)
        x -= tw + 36
        d.rounded_rectangle((x, 30, x + tw + 24, 74), 10, fill=COLORS[k])
        d.text((x + 12, 36), txt, font=f_cap, fill=(255, 255, 255))
        x -= 12

    y0 = header_h
    canvas.paste(cad_v, (margin, y0))
    canvas.paste(real_v, (margin + cad_v.width + gap, y0))
    d.text((margin, y0 + view_h + 10), "CAD render (expected)", font=f_cap, fill=INK)
    d.text((margin + cad_v.width + gap, y0 + view_h + 10), "Real photo (actual), CAD aligned onto it",
           font=f_cap, fill=INK)

    # results table
    tx = margin + cad_v.width + real_v.width + gap * 2
    d.text((tx, y0), "Visible parts", font=f_cap, fill=INK)
    ty = y0 + 44
    d.text((tx, ty), "ID   Part", font=f_small, fill=MUTED)
    d.text((tx + 470, ty), "Status", font=f_small, fill=MUTED)
    d.text((tx + 640, ty), "Conf.", font=f_small, fill=MUTED)
    ty += 30
    row_h = 31
    for r in sorted(checked, key=lambda r: ([MISSING, SUSPECT, PRESENT].index(r.status), r.part.stencil)):
        col = COLORS[r.status]
        if r.status != PRESENT:
            d.rectangle((tx - 6, ty - 3, tx + table_w - 20, ty + row_h - 5), fill=tuple(int(c * 0.15 + 255 * 0.85) for c in col))
        d.text((tx, ty), f"{r.part.stencil:>2}", font=f_row_b, fill=INK)
        d.text((tx + 50, ty), short_name(r.part.name, 34), font=f_row, fill=INK)
        d.ellipse((tx + 470, ty + 6, tx + 484, ty + 20), fill=col)
        d.text((tx + 492, ty), r.status.title(), font=f_row_b, fill=col)
        d.text((tx + 640, ty), f"{r.confidence * 100:.0f}%", font=f_row, fill=INK)
        ty += row_h
    ty += 14
    d.text((tx, ty), f"Not visible from this camera view ({len(hidden)}):", font=f_row_b, fill=MUTED)
    ty += 30
    ids = ", ".join(str(r.part.stencil) for r in hidden)
    words, line = ids.split(" "), ""
    for wd in words:
        if d.textlength(line + wd, font=f_small) > table_w - 30:
            d.text((tx, ty), line, font=f_small, fill=MUTED)
            ty += 26
            line = ""
        line += wd + " "
    d.text((tx, ty), line, font=f_small, fill=MUTED)
    ty += 34
    d.text((tx, ty), "Hidden parts are not counted as missing:", font=f_small, fill=MUTED)
    d.text((tx, ty + 24), "the camera cannot see them in this view.", font=f_small, fill=MUTED)

    # legend
    ly = H - 52
    lx = margin
    for k, label in [(PRESENT, "Present in CAD and photo"), (MISSING, "Missing in photo"),
                     (SUSPECT, "Present but looks wrong (check)"), (NOT_VISIBLE, "Not visible in this view")]:
        d.rounded_rectangle((lx, ly + 4, lx + 26, ly + 26), 5, fill=COLORS[k])
        d.text((lx + 36, ly), label, font=f_row, fill=INK)
        lx += 60 + d.textlength(label, font=f_row)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def write_results(results: list[PartResult], meta: dict, out_stem: str | Path) -> None:
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "id": r.part.stencil,
            "name": r.part.name,
            "family": r.part.family,
            "status": r.status,
            "confidence": round(r.confidence, 3),
            "evidence": None if r.evidence is None else round(r.evidence, 4),
            "peer_similarity": None if r.peer_similarity is None else round(r.peer_similarity, 4),
            "peer_reference": None if r.peer_reference is None else round(r.peer_reference, 4),
            "local_shift_px": [round(r.shift_px[0], 1), round(r.shift_px[1], 1)],
            "mask_pixels": r.part.raw_pixels,
            "note": r.note,
        })
    out_stem.with_suffix(".json").write_text(json.dumps({**meta, "parts": rows}, indent=2), encoding="utf-8")
    with out_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
