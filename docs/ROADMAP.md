# Product roadmap: CAD-based assembly inspection

## Problem and users

| | |
|---|---|
| **User** | Quality inspector / line operator at the end of an assembly station |
| **Pain** | Manual visual checks are slow, inconsistent and miss small parts (washers, bolts). An escaped missing bolt costs far more than the inspection. |
| **Job to be done** | "Tell me in seconds, with a picture, whether every part in the design is fitted, and where something is wrong." |
| **Key constraint** | There are many product variants. Collecting and labelling defect photos for each is too expensive, so the system must work **from the CAD alone**. |

## Success metrics

| Metric | Prototype (now) | Pilot target | Production target |
|---|---|---|---|
| Missing-part recall (defects caught) | 7/7 on the provided photos; 5/16 on self-erased parts | ≥ 99 % on 500 labelled assemblies | ≥ 99.5 % |
| False-alarm rate per visible part | 1/53 (1.9 %) | ≤ 1 % | ≤ 0.2 % |
| Time per photo | ~20 s (CPU) | ≤ 3 s (GPU) | ≤ 1 s |
| Parts checked per product | one view (8–13 of 32) | 2–3 views (≥ 90 %) | all critical parts |
| New variant onboarding | CAD + mask export | CAD only, < 1 h | CAD only, automated |

## Phases

```mermaid
gantt
  dateFormat  YYYY-MM-DD
  title Assembly inspection roadmap
  section Phase 0 · Prototype (this repo)
  Data analysis & presence checker      :done, p0a, 2026-12-06, 2d
  Self-test & report, Problem 2 design  :done, p0b, 2026-12-07, 2d
  section Phase 1 · Pilot (1 station)
  Fixed camera rig + calibration        :p1a, 2027-01-04, 2w
  Collect 500 labelled assemblies       :p1b, after p1a, 3w
  Threshold calibration per part type   :p1c, after p1b, 1w
  Operator UI + results DB              :p1d, 2027-01-18, 4w
  section Phase 2 · Measurement
  6-DoF pose (render-and-compare)       :p2a, after p1c, 3w
  SAM-2 part segmentation + fitting     :p2b, after p2a, 3w
  Position/size tolerance checks        :p2c, after p2b, 2w
  section Phase 3 · Scale
  Multi-camera coverage                 :p3a, after p2c, 4w
  GPU edge deployment, PLC/MES link     :p3b, after p2c, 4w
  Synthetic-data fine-tuning, drift monitoring :p3c, after p3a, 6w
```

### Phase 0: Prototype (done, this repository)
* Understand the data; handle hidden parts, render noise and naming inconsistencies.
* CAD→photo registration (edge-based ECC).
* Presence check per part (DINOv2 two-hypothesis test) + sibling consistency (SUSPECT).
* Visual report panel, JSON/CSV output, automated self-test.
* **Exit criteria met:** every planted and real defect in the provided data caught, one low-confidence false alarm. A later erase test caught only 5 of 16 self-erased parts, so per-part alignment is the first thing to improve.

### Phase 1: Pilot on one station
* Fixed camera + lighting enclosure → removes most alignment and lighting risk.
* Build a labelled set (good / missing / wrong part) from real production; measure recall and false alarms properly. 5 test photos are not statistically meaningful.
* Calibrate thresholds **per part family** (washers and bolts behave differently).
* Operator screen with "confirm / override" buttons → labels for free.

### Phase 2: Position and dimension checks (Problem 2)
* See [ARCHITECTURE.md](ARCHITECTURE.md): camera calibration, 6-DoF pose, per-part segmentation, measurement in mm, tolerance rules.

### Phase 3: Scale to the line
* Multi-view so hidden parts get checked; GPU edge box; PLC trigger and MES traceability; drift monitoring; fine-tuning on synthetic renders.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Domain gap between CAD render and photo | Wrong decisions | Foundation-model features (done); later fine-tune on domain-randomised renders |
| Tiny / thin parts (washers, edge slivers) | Unreliable checks | Minimum-visible-area rule → "not checkable" instead of a guess (done); higher resolution / closer second camera |
| Parts hidden in the view | Unchecked parts | Report them explicitly (done); add camera views |
| Threshold tuned on very little data | Over-fitting | Pilot data collection; per-family calibration; report confidence and margins |
| Reflections on plated parts | False alarms | Diffuse lighting, polariser |
| Operator distrust | Low adoption | Show the evidence (overlay + confidence), never just a red light; easy override |

## Assignment timeline (submission due 9 Dec 2026, 10:00)

| Date | Task |
|---|---|
| 6 Dec | Data analysis, working detector on all photos ✅ |
| 7 Dec | Review results, re-run, take screenshots, read through code and docs |
| 8 Dec | Push to GitHub, final README check, **submit the form** |
| 9 Dec | Buffer only |
