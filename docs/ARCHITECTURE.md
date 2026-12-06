# Problem Statement 2: Architecture for position and dimension checking

**Question:** we can already tell whether each part is *present*. How do we also
tell whether a present part is in the **correct location** and has the **correct
dimensions** compared to the CAD?

**Short answer:** move from *"does it look like the part?"* (2-D, appearance) to
*"where exactly is it, in millimetres?"* (3-D, geometry). That requires three
things the current prototype does not have: a **calibrated camera**, a
**6-DoF pose of the assembly**, and a **precise per-part segmentation of the
photo**. Everything after that is measurement against CAD tolerances.

---

## 1. Block diagram

```mermaid
flowchart LR
  subgraph IN["1 · Inputs"]
    CAD["CAD model<br/>(STEP / mesh + part tree<br/>+ GD&T tolerances)"]
    CAM["Calibrated camera(s)<br/>intrinsics K, lens distortion<br/>(+ optional depth sensor)"]
    IMG["Photo(s) of the<br/>assembled product"]
  end

  subgraph REG["2 · Registration (where is the product?)"]
    POSE["6-DoF pose estimation<br/>render-and-compare / FoundationPose<br/>or fiducial markers on the fixture"]
    RENDER["Render CAD at estimated pose<br/>→ expected mask, depth, edges<br/>for every part"]
  end

  subgraph SEG["3 · Per-part perception (where is each part, really?)"]
    PRES["Presence check<br/>(this prototype:<br/>DINOv2 two-hypothesis)"]
    PSEG["Instance segmentation<br/>SAM-2 prompted by the<br/>expected part box"]
    KP["Sub-pixel features<br/>edges, hole centres, corners,<br/>bolt-head hexagon fit"]
  end

  subgraph MEAS["4 · Measurement (compare with CAD)"]
    POS["Position<br/>centroid offset (mm)"]
    ORI["Orientation<br/>rotation error (deg)"]
    DIM["Dimensions<br/>length / width / diameter (mm)<br/>via edge-to-edge distances"]
  end

  subgraph DEC["5 · Decision"]
    TOL["Tolerance check vs. CAD<br/>(GD&T limits per part)"]
    OUT["OK · MISPLACED · WRONG SIZE ·<br/>MISSING · NEEDS REVIEW<br/>+ uncertainty (± mm)"]
  end

  subgraph OPS["6 · Operations"]
    UI["Operator screen:<br/>overlay + pass/fail"]
    DB["Results DB<br/>(traceability per serial no.)"]
    LOOP["Human review → labels →<br/>re-calibrate thresholds / fine-tune"]
  end

  CAD --> POSE
  CAM --> POSE
  IMG --> POSE
  POSE --> RENDER
  RENDER --> PRES
  RENDER --> PSEG
  IMG --> PSEG
  PRES --> PSEG
  PSEG --> KP
  KP --> POS & ORI & DIM
  RENDER --> POS & ORI & DIM
  POS & ORI & DIM --> TOL --> OUT
  OUT --> UI & DB
  UI --> LOOP --> TOL
```

---

## 2. What each block does and why

| # | Block | What it does | Why it is needed | Technology options |
|---|---|---|---|---|
| 1 | **Calibrated capture** | Fixed camera(s) on a stand, calibrated once with a checkerboard (focal length, lens distortion). Controlled lighting. | Without calibration, pixels can't be converted to millimetres, and lens distortion bends straight edges. | OpenCV `calibrateCamera`; diffuse LED ring light; optional stereo/structured-light depth camera (Intel RealSense, Zivid) |
| 2 | **6-DoF pose estimation** | Finds the exact 3-D position + rotation of the assembly relative to the camera. | The prototype uses a 2-D homography, which is only exact for a flat plane. Real parts stick out of the plane (bolt heads ~10 mm), so a homography introduces parallax errors of several mm. A 3-D pose removes that. | Render-and-compare (iterate pose until rendered edges match photo edges), FoundationPose / MegaPose (CAD-based, no training), or ArUco markers on the fixture for a cheap and very robust option |
| 3 | **Render expected view** | Renders the CAD at the found pose: expected mask, depth and edge map **per part**. | Gives the ground truth "where each part should be, how big it should look" in the exact camera geometry. | Open3D / pyrender / Blender headless |
| 4 | **Presence check** | Is the part there at all? (This repo's Problem 1 solution.) | Don't measure a part that isn't there. | DINOv2 two-hypothesis test + sibling consistency |
| 5 | **Instance segmentation** | Finds the exact outline of each present part in the photo. | Location/size are measured from the *real* outline, not from the CAD. | SAM-2 prompted with the expected box/points from step 3; or a small segmentation model fine-tuned on synthetic renders |
| 6 | **Sub-pixel features** | Fits geometric primitives to the real outline: circles for holes/washers, hexagons for bolt heads, lines for plate edges. | Pixel masks are noisy; fitted primitives give sub-pixel accuracy and directly give the dimension (diameter, edge length). | OpenCV `fitEllipse`, RANSAC line/circle fit, edge-based snapping |
| 7 | **Measurement** | Back-projects the fitted features to 3-D (using pose + depth/CAD plane) and computes, per part: centroid offset, rotation error, size error, all in mm/deg. | This is the actual answer to Problem 2. | Ray–plane intersection with the mounting surface from CAD; or depth map |
| 8 | **Tolerance decision** | Compares each error with the CAD tolerance and its own measurement uncertainty. | A 0.4 mm offset is fine on a ±1 mm bolt hole but a defect on a ±0.2 mm dowel. Measurement uncertainty must be included so we don't fail good parts. | Rules from GD&T in the CAD/PLM system; result = OK / MISPLACED / WRONG SIZE / NEEDS REVIEW |
| 9 | **Operations** | Operator display, database per serial number, human review queue. | Factories need traceability and a way to correct the system. Reviewed cases become labelled data. | Streamlit/Gradio station UI, PostgreSQL, MLflow for threshold/model versions |

---

## 3. How each quantity is measured

| Check | Measurement | Example decision |
|---|---|---|
| **Correct location** | Distance between CAD part centroid (rendered at pose) and real part centroid (fitted), converted to mm on the mounting plane | `‖Δ‖ ≤ 1.0 mm` → OK, else **MISPLACED** |
| **Correct orientation** | Angle between fitted primary axis (or hexagon orientation) and CAD axis | `\|Δθ\| ≤ 5°` → OK |
| **Correct dimensions** | Fitted diameter / edge lengths / area in mm vs CAD values | M8 head across-flats 13 mm vs M10 17 mm → **WRONG SIZE** (wrong bolt fitted) |
| **Seated correctly** (needs depth) | Height of part top above mounting plane vs CAD | bolt standing 3 mm proud → **NOT TIGHTENED** |

**Accuracy budget (example):** 12 MP camera at 0.5 m over a 250 mm field of view
≈ 0.06 mm per pixel. With ±2 px segmentation error and ±0.3 mm pose error, the
expected measurement uncertainty is ≈ ±0.4 mm. That is fine for ±1 mm bolt
positions, but **not** for tighter fits. For those you'd use a telecentric lens,
a higher-resolution camera or a depth sensor. The design states this
uncertainty explicitly with every result.

---

## 4. Why this design (trade-offs)

* **Pose first, measure second.** Measuring directly in the 2-D photo mixes up "part moved" with "camera moved". Solving the camera pose once per photo separates the two.
* **Use the CAD as the only reference, no golden sample required.** New product variants then need **zero new images**: just the CAD. A golden-sample comparison is a useful optional extra for a high-volume line.
* **Foundation models instead of custom training on day 1.** DINOv2 and SAM-2 work out of the box with CAD-derived prompts. Fine-tuning on synthetic CAD renders (domain-randomised lighting/texture) is the upgrade path once the line produces data.
* **Fixed station beats handheld.** With a fixed camera and fixture, the pose barely changes between products. That allows tight priors, faster and more reliable registration, and cheap marker-based pose.
* **Human-in-the-loop.** "NEEDS REVIEW" is a first-class outcome. Reviewed results feed back to tune thresholds per part type.

---

## 5. Factory deployment notes

* **Speed:** capture → result in under 2 s per view on a GPU edge box (Jetson Orin / RTX). Presence-only on CPU takes ~20 s in this prototype; ~1 s on GPU.
* **Lighting:** enclosure with diffuse light; polariser to reduce reflections on zinc-plated bolts.
* **Coverage:** 2–4 cameras, or a turntable, so that parts hidden in one view (the 19–24 "not visible" parts here) are checked from another.
* **Integration:** PLC trigger → capture → result → green/red stack light + MES record with serial number.
* **Monitoring:** track per-part score distributions over time to detect drift (lighting change, new supplier finish).

---

## 6. Connection to the prototype in this repository

The Problem 1 code already contains early versions of several blocks:

| Block | In the prototype |
|---|---|
| Registration | 2-D homography by coarse-to-fine ECC on edge images (`inspector/registration.py`) |
| Expected per-part regions | Mask warped by the homography (`inspector/verify.py`) |
| Presence | DINOv2 two-hypothesis test (`inspector/verify.py`) |
| Location (first step) | Per-part local offset in pixels (`local_shift_px` in the JSON output); this is the seed of the position check |
| Anomaly | Sibling-consistency check (SUSPECT): catches tampered/displaced parts such as `BG_00_TestImage2` |
