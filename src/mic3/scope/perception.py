"""Visual perception for SCOPE: OCR, desktop title-bar detection, live-view canvas detection, and UI element parsing.

Strictly screenshot-only (RGB numpy arrays from Screen.screenshot()). Zero DOM or API access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_OCR_ENGINE = None


def get_ocr():
    """Lazy-initialize RapidOCR engine (local ONNXRuntime, zero API cost)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)
    return _OCR_ENGINE


@dataclass
class OCRSpan:
    bbox: list[float]  # [x0, y0, x1, y1]
    text: str
    score: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


def run_ocr(rgb: np.ndarray, roi: tuple[int, int, int, int] | None = None, min_score: float = 0.45) -> list[OCRSpan]:
    """Run local RapidOCR on full RGB screenshot or an [x0, y0, x1, y1] crop."""
    ox, oy = 0, 0
    if roi is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in roi]
        h, w = rgb.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return []
        crop = rgb[y0:y1, x0:x1]
        ox, oy = x0, y0
    else:
        crop = rgb

    bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    result, _ = get_ocr()(bgr)
    spans: list[OCRSpan] = []
    if not result:
        return spans
    for item in result:
        poly, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text or score < min_score:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        spans.append(
            OCRSpan(
                bbox=[round(min(xs) + ox, 1), round(min(ys) + oy, 1), round(max(xs) + ox, 1), round(max(ys) + oy, 1)],
                text=text,
                score=score,
            )
        )
    spans.sort(key=lambda s: (round(s.bbox[1] / 12.0), s.bbox[0]))
    return spans


def detect_desktop_title_bar(rgb: np.ndarray) -> dict[str, Any] | None:
    """Detect the desktop window title bar (#bar: 28px light gray gradient #e8e8e8 -> #c8c8c8) purely from pixels.

    Matches the exact 28-pixel linear vertical gray gradient so it never merges with a light menu bar below.
    Returns dict with bbox [x0, y0, x1, y1], maximized bool, and circle button bboxes if visible.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = np.ptp(rgb, axis=2)

    # Ideal 28px title bar gradient: linear #e8e8e8 (232) at top to #c8c8c8 (200) at bottom
    bar_h = 28
    template = np.linspace(232.0, 200.0, bar_h, dtype=np.float32)

    # Achromatic pixels in title-bar gray range
    achrom = (sat <= 6) & (gray >= 195) & (gray <= 238)

    # Compute per-row median of achromatic pixels and coverage
    row_cov = achrom.mean(axis=1)
    row_med = np.zeros(h, dtype=np.float32)
    for y in range(h):
        if row_cov[y] > 0.25:
            row_med[y] = float(np.median(gray[y, achrom[y]]))

    best: tuple[float, int] | None = None
    for y0 in range(0, min(h - bar_h, h - bar_h + 1)):
        cov = float(row_cov[y0 : y0 + bar_h].mean())
        if cov < 0.30:
            continue
        prof = row_med[y0 : y0 + bar_h]
        # Exact match to the #e8e8e8 -> #c8c8c8 linear ramp
        mae = float(np.mean(np.abs(prof - template)))
        if mae < 3.5 and (prof[1] - prof[-2]) >= 20.0:
            # Prefer lowest MAE (tie-break by highest coverage)
            score = mae - 2.0 * cov
            if best is None or score < best[0]:
                best = (score, y0)

    if best is None:
        return None

    y0 = best[1]
    y1 = y0 + bar_h

    # Find horizontal extent of columns matching the 28px linear gradient
    patch_g = gray[y0:y1, :]
    patch_s = sat[y0:y1, :]
    col_err = np.mean(np.abs(patch_g - template[:, None]), axis=0)
    col_achrom = (patch_s <= 8).mean(axis=0)
    # Allow text / buttons inside the bar: fill gaps across the bar
    valid_cols = (col_err < 10.0) & (col_achrom > 0.70)
    cols = np.where(valid_cols)[0]
    if len(cols) < 80:
        return None
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    # Snap edges by a few pixels if border/text sits near edge
    if x0 <= 12:
        x0 = 0
    if x1 >= w - 12:
        x1 = w

    maximized = (x0 <= 2) and (x1 >= w - 2) and (y0 <= 2)

    # Detect the 3 right-side circular buttons (12x12, gray ~153) inside the bar if visible
    buttons: list[dict[str, Any]] = []
    if (x1 - x0) > 100:
        rx0 = max(x0, x1 - 75)
        dot_g = gray[y0:y1, rx0:x1]
        dot_s = sat[y0:y1, rx0:x1]
        dot_mask = ((dot_s <= 8) & (dot_g >= 130) & (dot_g <= 178)).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dot_mask)
        dots = []
        for idx in range(1, n_cc):
            dx, dy, dw, dh, area = stats[idx]
            if 9 <= dw <= 16 and 9 <= dh <= 16 and 70 <= area <= 210:
                dots.append([float(rx0 + dx), float(y0 + dy), float(rx0 + dx + dw), float(y0 + dy + dh)])
        dots.sort(key=lambda b: b[0])
        names = ["minimise", "maximise / restore", "close"]
        for d, nm in zip(dots, names[: len(dots)]):
            buttons.append({"bbox": d, "type": "button", "label": "", "name": nm})

    return {
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
        "maximized": maximized,
        "buttons": buttons,
    }


def detect_live_canvas(rgb: np.ndarray, instrument: str | None = None) -> list[float] | None:
    """Detect the main live micrograph canvas [x0, y0, x1, y1] purely from pixels.

    Works on both TEM (dark square/rect view with phosphor screen / blue border / green beam)
    and SEM (4:3 textured gray viewport).
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # First check for TEM-style blue-framed canvas or large dark central square/rect
    if instrument != "SEM":
        # Check for blue border (#3b82f6-like: B > R + 60, B > 160) around the live view
        b_ch = rgb[:, :, 2].astype(np.int16)
        r_ch = rgb[:, :, 0].astype(np.int16)
        g_ch = rgb[:, :, 1].astype(np.int16)
        blue_border = ((b_ch - r_ch > 70) & (b_ch > 180) & (g_ch > 90)).astype(np.uint8)
        contours, _ = cv2.findContours(blue_border, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_blue = None
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw >= 350 and ch >= 350 and cw * ch > 0.15 * w * h:
                if best_blue is None or cw * ch > (best_blue[2] - best_blue[0]) * (best_blue[3] - best_blue[1]):
                    best_blue = [float(x), float(y), float(x + cw), float(y + ch)]
        if best_blue is not None:
            return best_blue

    # General central viewport detector: look for large achromatic/textured or dark image region
    # Exclude top 85px (title bar + menu + header) and bottom 30px (status bar)
    sat = np.ptp(rgb, axis=2)

    # SEM textured gray canvas: strictly achromatic (sat <= 5) mid-gray textured rectangle
    if instrument == "SEM":
        sem_mask = ((sat <= 5) & (gray >= 35) & (gray <= 215)).astype(np.uint8)
        sem_mask[:95, :] = 0
        sem_mask = cv2.morphologyEx(sem_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        sem_mask = cv2.morphologyEx(sem_mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(sem_mask)
        best = None
        for idx in range(1, n_cc):
            x, y, cw, ch, area = stats[idx]
            if cw >= 300 and ch >= 220 and area >= 0.65 * cw * ch:
                if best is None or area > best[4]:
                    best = (x, y, cw, ch, area)
        if best is not None:
            x, y, cw, ch, _ = best
            return [float(x), float(y), float(x + cw), float(y + ch)]

    # Fallback: largest dark/canvas rectangle in the interior (handles closed valve / TEM dark view)
    dark_or_bright = ((gray < 14) | ((rgb[:, :, 1].astype(int) - rgb[:, :, 0].astype(int) > 10) & (gray > 80))).astype(np.uint8)
    dark_or_bright[:90, :] = 0
    dark_or_bright = cv2.morphologyEx(dark_or_bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dark_or_bright)
    best = None
    for idx in range(1, n_cc):
        x, y, cw, ch, area = stats[idx]
        if cw >= 320 and ch >= 320 and area >= 0.45 * cw * ch:
            if best is None or cw * ch > best[2] * best[3]:
                best = (x, y, cw, ch)
    if best is not None:
        x, y, cw, ch = best
        return [float(x), float(y), float(x + cw), float(y + ch)]

    # Last resort: central region
    return [350.0, 110.0, 1250.0, 910.0]


def normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9µ°%.+-]+", " ", (s or "").lower()).strip()


def find_ocr_matches(
    spans: list[OCRSpan],
    patterns: list[str],
    *,
    region: tuple[float, float, float, float] | None = None,
    exact: bool = False,
) -> list[OCRSpan]:
    """Find OCR spans matching any regex/substring pattern, optionally filtered to a screen region."""
    out: list[OCRSpan] = []
    for sp in spans:
        if region is not None:
            x0, y0, x1, y1 = region
            if not (x0 <= sp.cx <= x1 and y0 <= sp.cy <= y1):
                continue
        norm = normalize_text(sp.text)
        for pat in patterns:
            if exact:
                if norm == normalize_text(pat):
                    out.append(sp)
                    break
            else:
                if re.search(pat, sp.text, flags=re.IGNORECASE):
                    out.append(sp)
                    break
    return out


def annotate_som(rgb: np.ndarray, elements: list[dict[str, Any]]) -> np.ndarray:
    """Draw clean Set-of-Mark numbered bounding boxes onto a COPY of the screenshot (never alters agent input)."""
    vis = rgb.copy()
    for idx, el in enumerate(elements):
        x0, y0, x1, y1 = [int(round(v)) for v in el["bbox"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 80, 0), 1)
        tag = str(idx)
        tx, ty = max(0, x0), max(12, y0 + 11)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.rectangle(vis, (tx, ty - th - 2), (tx + tw + 4, ty + 2), (255, 80, 0), -1)
        cv2.putText(vis, tag, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
