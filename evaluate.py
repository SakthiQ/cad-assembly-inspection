"""Self-test: run the inspector on every provided photo and score it against
the known answers in eval/expected.json.

    python evaluate.py --data data

Prints a per-photo table and overall numbers, and writes
outputs/evaluation.md plus outputs/overview.png (all result panels in one image).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from inspector.data import discover_cases
from inspector.features import DinoFeatures
from inspector.pipeline import run_case
from inspector.verify import MISSING, NOT_VISIBLE, PRESENT
from run_inspection import find_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--expected", default="eval/expected.json")
    args = ap.parse_args()
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    out = Path(args.out)

    extractor = DinoFeatures()
    rows, panels = [], []
    tot = dict(defects=0, caught=0, exact=0, normal=0, false_alarms=0)
    for case in discover_cases(find_data(args.data)):
        for real in case.real_paths:
            key = f"{case.name}/{real.name}"
            if key not in expected:
                continue
            exp = expected[key]
            res = run_case(case, real, out, extractor)
            panels.append(res.panel_path)
            by_id = {r.part.stencil: r for r in res.results}
            defects = set(exp["missing"]) | set(exp["changed"])
            caught = [i for i in defects if by_id[i].status not in (PRESENT,)]
            exact = [i for i in exp["missing"] if by_id[i].status == MISSING]
            normal = [r for r in res.results if r.status != NOT_VISIBLE and r.part.stencil not in defects]
            false_alarms = [r for r in normal if r.status != PRESENT]
            tot["defects"] += len(defects)
            tot["caught"] += len(caught)
            tot["exact"] += len(exact)
            tot["normal"] += len(normal)
            tot["false_alarms"] += len(false_alarms)
            fa = ", ".join(f"#{r.part.stencil} {r.status.lower()}" for r in false_alarms) or "none"
            got = ", ".join(f"#{i} {by_id[i].status.lower()}" for i in sorted(defects)) or "-"
            rows.append((key, exp["description"], f"{len(caught)}/{len(defects)}", got, fa))
            print(f"{key:34s} defects caught {len(caught)}/{len(defects)}  [{got}]   false alarms: {fa}")

    seen = {r[0] for r in rows}
    not_found = [k for k in expected if not k.startswith("_") and k not in seen]
    if not_found:
        print("\nWARNING: these photos listed in eval/expected.json were not found in the data "
              "folder, so they were NOT tested:\n  " + "\n  ".join(not_found))

    recall = tot["caught"] / max(1, tot["defects"])
    fa_rate = tot["false_alarms"] / max(1, tot["normal"])
    summary = (f"Planted/real defects caught: {tot['caught']}/{tot['defects']} ({recall:.0%}); "
               f"missing parts labelled exactly MISSING: {tot['exact']}/"
               f"{sum(len(e['missing']) for k, e in expected.items() if not k.startswith('_'))}; "
               f"false alarms on unchanged visible parts: {tot['false_alarms']}/{tot['normal']} ({fa_rate:.1%}).")
    print("\n" + summary)

    md = ["# Evaluation on the provided photos", "", summary, "",
          "| Photo | What was changed | Defects caught | Result for changed parts | False alarms |",
          "|---|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    (out / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # overview: all panels stacked, scaled to a common width
    ims = [Image.open(p) for p in panels]
    W = 2400
    ims = [im.resize((W, int(im.height * W / im.width))) for im in ims]
    sheet = Image.new("RGB", (W, sum(im.height for im in ims) + 20 * (len(ims) - 1)), (255, 255, 255))
    y = 0
    for im in ims:
        sheet.paste(im, (0, y))
        y += im.height + 20
    sheet.save(out / "overview.png")
    print(f"wrote {out / 'evaluation.md'} and {out / 'overview.png'}")


if __name__ == "__main__":
    main()
