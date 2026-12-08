# CAD-based assembly inspection

Compares a **photo of a real assembly** with its **CAD model** and reports, for every
part in the CAD part list, whether it is **present**, **missing**, **present but
suspicious**, or **not visible** from the camera view.

Built for the VizExperts AI Developer Intern assignment.
* **Problem 1** (working code): this repository.
* **Problem 2** (architecture for position and size checks): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
* Product roadmap: [docs/ROADMAP.md](docs/ROADMAP.md).

![Result: top-right bolt and washer missing](docs/images/case1_testimage1_missing.png)

---

## Results on the provided data

| Photo | What was changed | Result |
|---|---|---|
| TestCase1 `BG_00` | nothing (clean) | ✅ all 13 visible parts present, **no false alarms** |
| TestCase1 `BG_00_TestImage` | top-right bolt head + washer erased | ✅ both **MISSING** |
| TestCase1 `BG_00_TestImage2` | top-right bolt + washer cut and re-pasted | ✅ both **SUSPECT** (present but look wrong) |
| TestCase1 `BG_00_TestImage3` | top-left bolt head scribbled over | ✅ bolt head **SUSPECT**; ⚠️ its washer also flagged (68 % conf.) |
| TestCase2 `BG_00` | top two plate bolts absent (empty holes) | ✅ both **MISSING**, the other 6 visible parts present |

**Defects caught: 7 / 7. Missing parts labelled exactly "missing": 4 / 4.
False alarms: 1 of 53 checks on unchanged parts (1.9 %).**
(Reproduce with `python evaluate.py`; details in `outputs/evaluation.md`.)

> These results are on the provided data (5 photos, 7 defects). Measuring
> real-world accuracy needs a larger labelled set. See *Limitations*.

<details><summary>All result panels</summary>

![](docs/images/case1_clean.png)
![](docs/images/case1_testimage2_tampered.png)
![](docs/images/case1_testimage3_scribbled.png)
![](docs/images/case2_missing_bolts.png)
</details>

---

## How it works

```mermaid
flowchart LR
  A[CAD render + mask + part list] --> B[1. Clean the mask<br/>hidden / too-small / visible]
  P[Real photo] --> C
  A --> C[2. Align CAD to photo<br/>edge-based ECC homography]
  B --> D
  C --> D[3. Per part: two-hypothesis test<br/>DINOv2 features]
  D --> E[4. Sibling check<br/>identical parts should look alike]
  E --> F[5. Report<br/>panel + JSON + CSV]
```

**1. Understand which parts can be checked at all.**
The JSON lists 32 parts, but the camera sees one side of the box. Parts with
**zero pixels** in the mask are hidden from this view and are reported as
*not visible*, **never as missing**. The renderer also leaves anti-aliasing noise
(hundreds of stray pixels carrying a part id), so the mask is cleaned with a
morphological opening and a minimum area. Slivers too small to judge are
also *not visible*.

**2. Align the CAD with the photo.**
SIFT feature matching was tried first and failed (5 inliers): a clean render and
a phone photo on a patterned bed sheet share almost no key points. The views
*are* taken from a similar pose, so the code instead aligns **edge-strength images**
with OpenCV's ECC optimiser, coarse-to-fine (350 → 700 → 1400 px), keeping an
affine or homography step only if it improves the correlation. Small parts then
get a local re-alignment (template search of their edges within ±30 % of their size).

**3. Is the part there? A two-hypothesis test.**
For each visible part, a window around its expected location is cut from the
aligned CAD render and from the photo and passed through **DINOv2** (a pretrained
vision transformer whose patch features describe *what* is in a patch rather
than *how it is rendered*, which bridges the CAD↔photo gap without training).
The question asked is:

> *Does this spot in the photo look more like the CAD **part**, or more like
> the CAD **surfaces around it** (what you would see if the part were absent)?*

`evidence = mean over part patches [ sim(photo, CAD part) − sim(photo, CAD surroundings) ]`.
Below `0.06` → **MISSING**. On the provided data, present parts scored ≥ 0.107 and
missing parts ≤ 0.027.

**4. Sibling consistency.** Parts of the same family that look alike in the CAD
(e.g. the five identical bolt heads) should also look alike in the photo. A part
that is present but much less similar to its siblings than they are to each
other is flagged **SUSPECT**. This catches tampering that the presence test can't,
like the scribbled-over and the re-pasted bolt.

**5. Output.** One panel per photo (CAD | photo with aligned outlines | table with
confidence, and a note on how well the CAD and photo aligned), plus JSON/CSV with every score, the homography and each part's
local pixel offset (the seed of the position check in Problem 2).

---

## Run it

```bash
pip install -r requirements.txt          # first run downloads DINOv2-small (~88 MB)
# put the Google-Drive folder in ./data (or pass --data <folder>)
python run_inspection.py --data data     # all cases and photos -> outputs/
python run_inspection.py --data data --case TestCase2
python evaluate.py --data data           # self-test vs eval/expected.json
python erase_test.py --data data         # stress test: erase parts one by one (several minutes)
```

Runs on CPU, ~20 s per 12 MP photo. Accepts both the provided naming
(`BG_*.png`, `FG_*.png`, `Mask_*.bmp`, `*.json`) and the naming in the brief
(`*_Real.jpeg`, `*_CAD.png`, `*_Mask.png`, `*_PartNamesToPixelMap.json`).

## Repository layout

```
inspector/
  data.py          load cases; robust to naming differences; reads ids from the right mask channel
  parts.py         hidden / too small / visible; mask noise cleaning; part families
  registration.py  CAD -> photo alignment (edge-based ECC, coarse-to-fine)
  features.py      DINOv2 patch features
  verify.py        two-hypothesis presence test, local re-alignment, sibling check
  report.py        result panel, JSON, CSV
  pipeline.py      end-to-end for one photo
run_inspection.py  command-line entry point
evaluate.py        self-test against eval/expected.json
erase_test.py      stress test: paint parts out of the clean photos
docs/              ARCHITECTURE.md (Problem 2), ROADMAP.md, images
```

## Data quirks found and handled

* File names differ from the brief (`BG`/`FG`/`Mask`/`0000.json`).
* `TestCase2/0000.json` refers to `0000_00.bmp`, but the file is `Mask_00_00.bmp`, so the JSON's file name is ignored.
* Part ids are stored only in the **red channel** of the BMP; the channel is chosen automatically.
* 3 (Case 1) and 10 (Case 2) listed parts have no pixels at all: hidden.
* Many listed parts exist only as scattered edge pixels from anti-aliasing: treated as not visible.

## Limitations and next steps

* **Thin or nested parts** (washers, bolt heads inside washers) are harder: a removed one can be missed. Next step: precise per-part alignment.
* **Tiny evaluation set.** 5 photos and 7 defects; the threshold was set on the same data. A pilot with hundreds of labelled assemblies is needed to quote real accuracy.
* **One view.** 19–24 of 32 parts can't be seen. Multiple cameras or a turntable fix this.
* **2-D homography.** It assumes a roughly planar scene; parts standing out of the plane get a few pixels of parallax. Phase 2 replaces it with a 3-D pose (see architecture).
* **Thin parts next to an edited part** can be pulled along (the 68 % washer flag in TestImage3).
* **Needs a reasonable starting pose.** ECC refines but doesn't search globally; a very different camera angle would need a global initialisation (markers or render-and-compare pose).
* **Speed.** ~20 s per photo on CPU; ~1 s on a GPU.
