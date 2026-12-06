"""Align the CAD render with the real photo.

Why not SIFT/ORB feature matching?  We tried it: a clean render and a phone
photo on a patterned bed sheet share almost no matching key points (5 inliers
out of 8,000 key points).  The two views are, however, taken from nearly the
same camera pose.  So we use **ECC (Enhanced Correlation Coefficient)
alignment on edge-strength images**, coarse-to-fine:

* edges (gradient magnitude) look similar in a render and a photo even when
  the colours do not;
* ECC refines a starting transform (identity) by maximising correlation;
* only pixels on/near the CAD object are used, so the background is ignored;
* at every pyramid level we try an affine and a full homography model and keep
  whichever correlates best - a step that makes things worse is rejected.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LEVELS = ((350, 4.0), (700, 3.0), (1400, 2.0))   # (working width, blur sigma)


@dataclass
class Registration:
    H: np.ndarray        # 3x3, maps CAD full-res pixel -> real full-res pixel
    score: float         # edge correlation at the finest level (0..1)

    def warp_image(self, img: np.ndarray, size: tuple[int, int], nearest: bool = False) -> np.ndarray:
        flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, self.H, size, flags=flags)

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        p = np.c_[pts, np.ones(len(pts))] @ self.H.T
        return p[:, :2] / p[:, 2:3]


def _edge_strength(img: np.ndarray, width: int) -> np.ndarray:
    s = width / img.shape[1]
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return np.clip(mag / (np.percentile(mag, 99) + 1e-6), 0, 1)


def _corr(W: np.ndarray, tmpl: np.ndarray, img: np.ndarray, roi: np.ndarray) -> float:
    """Correlation between template and image after warping image by W (ECC convention)."""
    warped = cv2.warpPerspective(img, W, tmpl.shape[::-1], flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    a, b = tmpl[roi > 0], warped[roi > 0]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def register(cad: np.ndarray, real: np.ndarray, stencil: np.ndarray) -> Registration:
    """Estimate the homography that maps CAD pixels onto the real photo."""
    # W follows OpenCV's ECC convention: real(W x) ~ cad(x), in working-resolution pixels.
    W = np.eye(3, dtype=np.float32)
    real_eq = cv2.resize(real, (cad.shape[1], cad.shape[0]), interpolation=cv2.INTER_AREA) \
        if real.shape[:2] != cad.shape[:2] else real
    score = 0.0
    for i, (width, sigma) in enumerate(LEVELS):
        c = cv2.GaussianBlur(_edge_strength(cad, width), (0, 0), sigma)
        r = cv2.GaussianBlur(_edge_strength(real_eq, width), (0, 0), sigma)
        obj = (cv2.resize(stencil, c.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        obj = cv2.dilate(obj, np.ones((width // 40, width // 40), np.uint8))
        best_score, best_W = _corr(W, c, r, obj), W
        for mode in (cv2.MOTION_AFFINE, cv2.MOTION_HOMOGRAPHY):
            W0 = best_W.copy() if mode == cv2.MOTION_HOMOGRAPHY else best_W[:2].copy()
            try:
                _, Wn = cv2.findTransformECC(
                    c, r, W0, mode,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), obj, 5)
            except cv2.error:
                continue
            if Wn.shape[0] == 2:
                Wn = np.vstack([Wn, [0, 0, 1]]).astype(np.float32)
            sc = _corr(Wn, c, r, obj)
            if sc > best_score:
                best_score, best_W = sc, Wn
        W, score = best_W, best_score
        if i + 1 < len(LEVELS):                      # lift to the next resolution
            k = LEVELS[i + 1][0] / width
            S = np.diag([k, k, 1]).astype(np.float32)
            W = S @ W @ np.linalg.inv(S)

    # convert to full-resolution CAD -> real mapping
    k_cad = LEVELS[-1][0] / cad.shape[1]
    S_cad = np.diag([k_cad, k_cad, 1.0])
    S_real = np.diag([real.shape[1] / cad.shape[1], real.shape[0] / cad.shape[0], 1.0])
    H = S_real @ np.linalg.inv(S_cad) @ np.linalg.inv(W.astype(np.float64)) @ S_cad
    return Registration(H / H[2, 2], score)
