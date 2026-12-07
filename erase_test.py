"""Bigger self-test: erase each visible part from the clean photos, one at a
time, and check that the inspector notices.

    python erase_test.py --data data

Why: the provided photos contain only 7 defects, and the decision threshold
was chosen while looking at them.  This test creates new defects the
threshold has never seen: for every visible, removable part in each clean
photo it paints that part out (OpenCV inpainting, which fills the area from
the surrounding surface, much like the examiners' own edited photos), runs
the full inspection on the edited photo, and records

* whether the erased part is reported (MISSING, or at least SUSPECT), and
* whether any *other* part is wrongly flagged (false alarm).

No setting is changed for this test; it uses exactly the same code and
thresholds as run_inspection.py.

Large structural parts (the box, side covers) are skipped: "erasing" a whole
wall from a photo does not produce a meaningful image.

Writes outputs/erase_test/: erase_test.md (results table), erase_test.json,
erase_examples.png (before/after crop of every erased part with the verdict),
plus the edited photos and their result panels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inspector.data import Case, discover_cases, load_part_list, read_bgr, read_stencil
from inspector.features import DinoFeatures
from inspector.parts import VISIBLE, extract_parts
from inspector.pipeline import run_case
from inspector.registration import register
from inspector.verify import MISSING, NOT_VISIBLE, PRESENT, SUSPECT
from run_inspection import find_data

MAX_AREA_FRAC = 0.02   # parts covering more of the image than this are structure, not hardware
TILE = 220             # size of one before/after crop in the examples sheet


def part_mask_in_photo(region: np.ndarray, H: np.ndarray, shift: tuple[float, float],
                       size: tuple[int, int]) -> np.ndarray:
    """Where the part is in the photo: its CAD region, mapped by the global
    alignment and then moved by the part's own local offset."""
    T = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], np.float64)
    m = cv2.warpPerspective(region.astype(np.uint8), T @ H, size, flags=cv2.INTER_NEAREST)
    return m > 0


def erase(photo: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Paint the masked part out of the photo.  Returns the edited photo and
    the bounding box (x0, y0, x1, y1) of the erased area."""
    ys, xs = np.nonzero(mask)
    size = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    pad = max(6, int(0.12 * size))                       # cover the part's outline and shadow edge
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    h, w = mask.shape
    m = 2 * pad + size // 2                              # work on a crop: inpainting is slow on 12 MP
    x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
    x1, y1 = min(w, xs.max() + 1 + m), min(h, ys.max() + 1 + m)
    crop_mask = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8), k)
    out = photo.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(photo[y0:y1, x0:x1], crop_mask, pad, cv2.INPAINT_TELEA)
    ey, ex = np.nonzero(crop_mask)
    return out, (x0 + ex.min(), y0 + ey.min(), x0 + ex.max() + 1, y0 + ey.max() + 1)


def tile(img: np.ndarray, box: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = box
    c = max(x1 - x0, y1 - y0)
    cx, cy, half = (x0 + x1) // 2, (y0 + y1) // 2, int(0.8 * c)
    h, w = img.shape[:2]
    crop = img[max(0, cy - half):min(h, cy + half), max(0, cx - half):min(w, cx + half)]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((TILE, TILE))


def font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def examples_sheet(items: list[dict], path: Path) -> None:
    """Grid of before/after crops, each labelled with the verdict."""
    cols, cell_w, cell_h = 4, 2 * TILE + 30, TILE + 70
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w + 20, rows * cell_h + 70), "white")
    d = ImageDraw.Draw(sheet)
    d.text((20, 15), "Erase test: each part painted out of the clean photo (left = original, "
                     "right = edited), with the inspector's verdict", font=font(26), fill=(30, 30, 30))
    colours = {MISSING: (200, 30, 30), SUSPECT: (230, 130, 0), PRESENT: (90, 90, 90)}
    for n, it in enumerate(items):
        x, y = 20 + (n % cols) * cell_w, 70 + (n // cols) * cell_h
        sheet.paste(it["before"], (x, y))
        sheet.paste(it["after"], (x + TILE + 6, y))
        ok = it["status"] != PRESENT
        mark = "caught" if ok else "NOT caught"
        d.text((x, y + TILE + 6), f"{it['case']} #{it['id']} {it['name'][:28]}", font=font(18), fill=(30, 30, 30))
        d.text((x, y + TILE + 32), f"{it['status']} ({mark})", font=font(20), fill=colours[it["status"]])
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--out", default="outputs/erase_test")
    ap.add_argument("--expected", default="eval/expected.json")
    args = ap.parse_args()
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extractor = DinoFeatures()

    records, examples, skipped = [], [], []
    for case in discover_cases(find_data(args.data)):
        for real_path in case.real_paths:
            exp = expected.get(f"{case.name}/{real_path.name}")
            if exp is None or exp.get("edited"):          # only unedited photos are a clean base
                continue
            already_missing = set(exp["missing"])

            specs = load_part_list(case.json_path)
            cad = read_bgr(case.cad_path)
            stencil = read_stencil(case.mask_path, [s.stencil for s in specs])
            parts = {p.stencil: p for p in extract_parts(stencil, specs)}
            photo = read_bgr(real_path)
            H = register(cad, photo, stencil).H
            base = run_case(case, real_path, out, extractor)   # clean run: where each part was found
            by_id = {r.part.stencil: r for r in base.results}
            checkable = [i for i, r in by_id.items() if r.status != NOT_VISIBLE]

            img_dir = out / case.name
            img_dir.mkdir(parents=True, exist_ok=True)
            edit_case = Case(f"{case.name}", img_dir, case.cad_path, case.mask_path, case.json_path)
            for sid in checkable:
                p, r0 = parts[sid], by_id[sid]
                if sid in already_missing or r0.status != PRESENT:
                    skipped.append((case.name, sid, p.name, "not present in the clean photo"))
                    continue
                if p.area / stencil.size > MAX_AREA_FRAC:
                    skipped.append((case.name, sid, p.name, "large structural part"))
                    continue
                mask = part_mask_in_photo(p.region, H, r0.shift_px, (photo.shape[1], photo.shape[0]))
                edited, box = erase(photo, mask)
                edit_path = img_dir / f"{real_path.stem}_minus_{sid}.png"
                cv2.imwrite(str(edit_path), edited, [cv2.IMWRITE_PNG_COMPRESSION, 1])

                res = run_case(edit_case, edit_path, out, extractor)
                got = {r.part.stencil: r for r in res.results}
                status = got[sid].status
                others = [i for i in checkable if i != sid and i not in already_missing]
                false_alarms = [i for i in others if got[i].status != PRESENT]
                records.append(dict(case=case.name, id=sid, name=p.name, status=status,
                                    confidence=round(got[sid].confidence, 3),
                                    evidence=None if got[sid].evidence is None else round(got[sid].evidence, 4),
                                    checked_others=len(others), false_alarms=false_alarms))
                examples.append(dict(case=case.name, id=sid, name=p.name, status=status,
                                     before=tile(photo, box), after=tile(edited, box)))
                fa = ", ".join(f"#{i} {got[i].status.lower()}" for i in false_alarms) or "none"
                print(f"{case.name:10s} erase #{sid:<3d} {p.name[:34]:34s} -> {status:8s} "
                      f"({got[sid].confidence:.0%})   false alarms: {fa}")

    n = len(records)
    caught = sum(r["status"] != PRESENT for r in records)
    exact = sum(r["status"] == MISSING for r in records)
    checks = sum(r["checked_others"] for r in records)
    fas = sum(len(r["false_alarms"]) for r in records)
    summary = (f"Erased parts caught: {caught}/{n} ({caught / max(1, n):.0%}), "
               f"of which labelled exactly MISSING: {exact}/{n}. "
               f"False alarms on the other parts: {fas}/{checks} checks ({fas / max(1, checks):.1%}).")
    print("\n" + summary)

    md = ["# Erase test", "",
          "Each visible, removable part was painted out of the clean photo, one at a time, and the "
          "full inspection was run on the edited photo with unchanged settings.", "", summary, "",
          "| Case | Erased part | Result | Confidence | False alarms on other parts |",
          "|---|---|---|---|---|"]
    md += [f"| {r['case']} | #{r['id']} {r['name']} | {r['status']} | {r['confidence']:.0%} | "
           f"{', '.join('#' + str(i) for i in r['false_alarms']) or 'none'} |" for r in records]
    if skipped:
        md += ["", "Not erased:", ""] + [f"* {c} #{i} {nm}: {why}" for c, i, nm, why in skipped]
    (out / "erase_test.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "erase_test.json").write_text(json.dumps(dict(summary=summary, results=records,
                                                         skipped=skipped), indent=2), encoding="utf-8")
    examples_sheet(examples, out / "erase_examples.png")
    print(f"wrote {out / 'erase_test.md'} and {out / 'erase_examples.png'}")


if __name__ == "__main__":
    main()
