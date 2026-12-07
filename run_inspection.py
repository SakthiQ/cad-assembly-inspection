"""Run the CAD-vs-photo assembly inspection.

Examples
--------
    python run_inspection.py --data data                    # every case, every photo
    python run_inspection.py --data data --case TestCase2
    python run_inspection.py --data data --image BG_00_TestImage.png

Outputs go to ./outputs/<case>/: a result panel (PNG) plus JSON and CSV
with every part's status, confidence and scores.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inspector.data import discover_cases
from inspector.features import DinoFeatures
from inspector.pipeline import alignment_quality, run_case


def find_data(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    for cand in [Path("data"), *sorted(Path(".").glob("drive-download-*"))]:
        if cand.is_dir():
            return cand
    sys.exit("No data folder found. Pass --data <folder with the Drive download>.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder containing the downloaded assignment data")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    ap.add_argument("--case", help="only this case folder name, e.g. TestCase2")
    ap.add_argument("--image", help="only this real photo file name")
    args = ap.parse_args()

    cases = discover_cases(find_data(args.data))
    if args.case:
        cases = [c for c in cases if c.name == args.case]
    if not cases:
        sys.exit("No cases found.")
    extractor = DinoFeatures()
    for case in cases:
        for real in case.real_paths:
            if args.image and real.name != args.image:
                continue
            out = run_case(case, real, Path(args.out), extractor)
            c = out.counts()
            quality = alignment_quality(out.registration_score)
            print(f"{case.name:10s} {real.name:24s} present={c['PRESENT']:2d} missing={c['MISSING']:2d} "
                  f"suspect={c['SUSPECT']:2d} not_visible={c['NOT VISIBLE']:2d}  "
                  f"alignment={quality} ({out.registration_score:.2f})  ({out.seconds:.0f}s)")
            if quality == "failed":
                print("    !! CAD and photo could not be aligned: results for this photo are unreliable")
            for r in out.results:
                if r.status in ("MISSING", "SUSPECT"):
                    print(f"    -> {r.status:7s} #{r.part.stencil:<3d} {r.part.name}  ({r.confidence:.0%})")
            print(f"    panel: {out.panel_path}")


if __name__ == "__main__":
    main()
