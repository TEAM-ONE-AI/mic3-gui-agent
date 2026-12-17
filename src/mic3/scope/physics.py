"""Microscopy image analysis for SCOPE: SEM/TEM particle detection and focus sharpness/contrast metrics.

Purely operates on RGB live-view crops from Screen.screenshot(). Zero twin API or DOM access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class DetectedFeature:
    cx: float  # pixel x inside the live-view crop
    cy: float  # pixel y inside the live-view crop
    radius: float
    contrast: float
    circularity: float
    score: float


def _crop_interior(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return interior grayscale ROI excluding top HUD text and bottom scale bar, plus (ox, oy) offsets."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.06), int(w * 0.94)
    if (y1 - y0) < 40 or (x1 - x0) < 40:
        return gray, 0, 0
    return gray[y0:y1, x0:x1], x0, y0


def is_tem_phosphor_screen(crop_rgb: np.ndarray) -> bool:
    """Detect whether the TEM live view is showing the green phosphor viewing screen (vs. grayscale CETA camera).

    Works at every magnification and beam diameter (even when an expanded beam fills the viewport):
    SMARTCAM NATURAL phosphor has unmistakable green chromaticity (G - R >= 5, G - B >= 5 on bright pixels),
    whereas CETA SEARCH / camera views are monochrome grayscale (R == G == B).
    """
    if crop_rgb.size == 0:
        return False
    h, w = crop_rgb.shape[:2]
    # Exclude top HUD / bottom scale / green viewport frame border
    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    sub = crop_rgb[y0:y1, x0:x1] if (y1 - y0 > 30 and x1 - x0 > 30) else crop_rgb
    r = sub[:, :, 0].astype(np.float32)
    g = sub[:, :, 1].astype(np.float32)
    b = sub[:, :, 2].astype(np.float32)
    bright = g > 55.0
    if float(np.mean(bright)) < 0.05:
        return False
    gr_diff = float(np.mean((g - r)[bright]))
    gb_diff = float(np.mean((g - b)[bright]))
    return gr_diff >= 5.0 and gb_diff >= 5.0


def detect_sem_particles(crop_rgb: np.ndarray) -> list[DetectedFeature]:
    """Detect bright tin-ball / nanoparticle features in an SEM live-view crop."""
    roi, ox, oy = _crop_interior(crop_rgb)
    rh, rw = roi.shape
    if rh < 40 or rw < 40:
        return []

    med = float(np.median(roi))
    mad = float(np.median(np.abs(roi - med))) * 1.4826
    std = max(mad, float(np.std(roi)), 5.0)

    # Adaptive bright threshold relative to local background (strict enough to reject blank-carbon noise!)
    bg = cv2.GaussianBlur(roi, (0, 0), sigmaX=max(15.0, rw * 0.04))
    diff = roi - bg
    thresh = max(35.0, 2.5 * std, float(np.percentile(diff, 94)))
    mask = (diff > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features: list[DetectedFeature] = []
    min_r = max(4.5, 0.007 * rw)
    max_r = 0.25 * rw
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < np.pi * min_r * min_r * 0.55:
            continue
        (u, v), r = cv2.minEnclosingCircle(cnt)
        if not (min_r <= r <= max_r):
            continue
        circ = float(area / (np.pi * r * r + 1e-6))
        if circ < 0.55:
            continue
        # Measure contrast against surrounding background (real tin balls are strongly bright)
        cx_i, cy_i = int(round(u)), int(round(v))
        r_i = max(2, int(round(r)))
        y0, y1 = max(0, cy_i - r_i), min(rh, cy_i + r_i + 1)
        x0, x1 = max(0, cx_i - r_i), min(rw, cx_i + r_i + 1)
        patch = roi[y0:y1, x0:x1]
        contrast = float(np.mean(patch) - med) if patch.size else 0.0
        peak_contrast = float(np.max(patch) - med) if patch.size else 0.0
        if contrast < 36.0 or peak_contrast < 52.0:
            continue
        dist_norm = float(np.hypot((u / rw) - 0.5, (v / rh) - 0.5))
        score = (r * circ * (contrast / 50.0)) / (1.0 + 1.5 * dist_norm)
        features.append(
            DetectedFeature(
                cx=float(u + ox),
                cy=float(v + oy),
                radius=float(r),
                contrast=contrast,
                circularity=circ,
                score=score,
            )
        )
    features.sort(key=lambda f: f.score, reverse=True)
    return features


def detect_tem_particles(crop_rgb: np.ndarray) -> list[DetectedFeature]:
    """Detect dark Au nanoparticles in a bright-field TEM camera live-view crop."""
    roi, ox, oy = _crop_interior(crop_rgb)
    rh, rw = roi.shape
    if rh < 40 or rw < 40:
        return []

    # Valid illuminated area (exclude dark beam-edge / circular aperture mask)
    valid = roi > max(20.0, float(np.percentile(roi, 15)) * 0.4)
    if np.mean(valid) < 0.15:
        return []

    # Local bright-field background estimation
    bg = cv2.GaussianBlur(roi, (0, 0), sigmaX=max(11.0, rw * 0.035))
    darkness = bg - roi  # positive where dark nanoparticle sits on lighter background
    valid_vals = darkness[valid]
    if valid_vals.size < 100:
        return []
    mad = float(np.median(np.abs(valid_vals - np.median(valid_vals)))) * 1.4826
    thresh = max(12.0, 3.2 * max(mad, 3.0))
    mask = ((darkness > thresh) & valid).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features: list[DetectedFeature] = []
    min_r = max(2.5, 0.004 * rw)
    max_r = 0.22 * rw
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 12.0:
            continue
        (u, v), r = cv2.minEnclosingCircle(cnt)
        if not (min_r <= r <= max_r):
            continue
        circ = float(area / (np.pi * r * r + 1e-6))
        if circ < 0.35:
            continue
        cx_i, cy_i = int(round(u)), int(round(v))
        r_i = max(2, int(round(r)))
        y0, y1 = max(0, cy_i - r_i), min(rh, cy_i + r_i + 1)
        x0, x1 = max(0, cx_i - r_i), min(rw, cx_i + r_i + 1)
        contrast = float(np.mean(darkness[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 0.0
        if contrast < 10.0:
            continue
        dist_norm = float(np.hypot((u / rw) - 0.5, (v / rh) - 0.5))
        score = (r * circ * (contrast / 25.0)) / (1.0 + 1.5 * dist_norm)
        features.append(
            DetectedFeature(
                cx=float(u + ox),
                cy=float(v + oy),
                radius=float(r),
                contrast=contrast,
                circularity=circ,
                score=score,
            )
        )
    features.sort(key=lambda f: f.score, reverse=True)
    return features


def _extract_beam_mask(roi: np.ndarray) -> np.ndarray | None:
    """If roi has a circular TEM beam disk on a pitch-black surround, return an eroded interior boolean mask.

    Fills interior dark holes (so dark Au nanoparticles inside the beam stay included!) and erodes
    the outer beam rim by ~24 px so zero black-to-bright boundary pixels ever leak into std/gradients.
    """
    h, w = roi.shape
    # Check if outer corners are pitch black (TEM circular beam / viewport margins)
    cw, ch = max(8, w // 12), max(8, h // 12)
    corners = [roi[:ch, :cw], roi[:ch, -cw:], roi[-ch:, :cw], roi[-ch:, -cw:]]
    dark_corners = sum(1 for c in corners if float(np.mean(c < 18.0)) > 0.70)
    if dark_corners < 2:
        return None

    bright = (roi > 24.0).astype(np.uint8)
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.08 * h * w:
        return None

    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [largest], -1, 1, thickness=-1)
    # Erode rim by ~24 px (scaled gently to image size) so beam boundary never leaks into std or Sobel/Laplacian
    rad = max(12, min(28, int(round(min(h, w) * 0.04))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    eroded = cv2.erode(filled, k)
    if int(np.sum(eroded)) < 400:
        return None
    return eroded > 0


def compute_focus_metrics(crop_rgb: np.ndarray) -> dict[str, float]:
    """Compute physical image sharpness, contrast, and spatial-frequency metrics on the live-view interior."""
    roi, _, _ = _crop_interior(crop_rgb)
    if roi.size < 100:
        return {"mean": 0.0, "tenengrad": 0.0, "lap_var": 0.0, "std": 0.0, "fft_high": 0.0, "fft_mid": 0.0, "brenner": 0.0, "local_std_med": 0.0}

    mask = _extract_beam_mask(roi)
    roi_f = roi.astype(np.float64)

    lap_full = cv2.Laplacian(roi_f, cv2.CV_64F, ksize=3)
    gx_full = cv2.Sobel(roi_f, cv2.CV_64F, 1, 0, ksize=3)
    gy_full = cv2.Sobel(roi_f, cv2.CV_64F, 0, 1, ksize=3)
    grad2_full = gx_full * gx_full + gy_full * gy_full
    brenner_full = (roi_f[:, 2:] - roi_f[:, :-2]) ** 2

    if mask is not None:
        vals = roi_f[mask]
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        lap_var = float(np.var(lap_full[mask]))
        tenengrad = float(np.mean(grad2_full[mask]))
        b_mask = mask[:, 1:-1]
        brenner = float(np.mean(brenner_full[b_mask])) if np.any(b_mask) else float(np.mean(brenner_full))
        # Inscribed rectangle inside mask for FFT & local_std
        ys, xs = np.where(mask)
        y0, y1 = int(np.percentile(ys, 15)), int(np.percentile(ys, 85))
        x0, x1 = int(np.percentile(xs, 15)), int(np.percentile(xs, 85))
        sub = roi_f[y0:y1, x0:x1] if (y1 - y0 > 32 and x1 - x0 > 32) else roi_f
    else:
        sub = roi_f
        mean_v = float(np.mean(sub))
        std_v = float(np.std(sub))
        lap_var = float(np.var(lap_full))
        tenengrad = float(np.mean(grad2_full))
        brenner = float(np.mean(brenner_full))

    # Normalized radial power spectrum (zero-mean, Hann windowed)
    s0 = sub - float(np.mean(sub))
    wy = np.hanning(s0.shape[0])[:, None]
    wx = np.hanning(s0.shape[1])[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(s0 * wy * wx))) ** 2
    F_norm = F / (float(np.sum(F)) + 1e-12)
    cy, cx = F.shape[0] * 0.5, F.shape[1] * 0.5
    yy, xx = np.ogrid[: F.shape[0], : F.shape[1]]
    rr = np.hypot((yy - cy) / (F.shape[0] * 0.5), (xx - cx) / (F.shape[1] * 0.5))
    fft_mid = float(np.sum(F_norm[(rr >= 0.12) & (rr < 0.35)]))
    fft_high = float(np.sum(F_norm[(rr >= 0.35) & (rr < 0.70)]))

    mu = cv2.GaussianBlur(sub, (9, 9), 2.0)
    mu2 = cv2.GaussianBlur(sub * sub, (9, 9), 2.0)
    local_std = np.sqrt(np.maximum(0.0, mu2 - mu * mu))

    return {
        "mean": mean_v,
        "std": std_v,
        "lap_var": lap_var,
        "tenengrad": tenengrad,
        "brenner": brenner,
        "fft_mid": fft_mid,
        "fft_high": fft_high,
        "local_std_med": float(np.median(local_std)),
    }
