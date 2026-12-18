"""Screenshot-only GUI parser for parse_gui(screen, info).

Detects visible controls (bbox, type, label) purely from RGB screenshots:
- Desktop title bar and its window control buttons
- Classic menu bar items
- Floating/docked panel title bars and close buttons
- Live image canvases
- Interactive controls (buttons, text fields, dropdowns, tabs, sliders)

If a trained detector checkpoint exists, it is automatically used for high-F1 box+type detection,
paired with local RapidOCR for label reading.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mic3.scope.perception import (
    OCRSpan,
    detect_desktop_title_bar,
    detect_live_canvas,
    get_ocr,
    run_ocr,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DETECTOR_WEIGHTS = REPO_ROOT / "checkpoints" / "gui_detector" / "best.pt"

_LEARNED_MODEL = None
_LEARNED_MODEL_CHECKED = False


def _get_learned_detector():
    global _LEARNED_MODEL, _LEARNED_MODEL_CHECKED
    if _LEARNED_MODEL_CHECKED:
        return _LEARNED_MODEL
    if DEFAULT_DETECTOR_WEIGHTS.is_file():
        from ultralytics import YOLO

        _LEARNED_MODEL = YOLO(str(DEFAULT_DETECTOR_WEIGHTS))
    else:
        warnings.warn(
            "Missing checkpoints/gui_detector/best.pt. Using the heuristic parser without widget snapping.",
            RuntimeWarning,
            stacklevel=2,
        )
    _LEARNED_MODEL_CHECKED = True
    return _LEARNED_MODEL


def _box_iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def _ocr_label_for_box(box: list[float], spans: list[OCRSpan], elem_type: str) -> str:
    if elem_type == "image":
        return ""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 and bh < 20:
        # Very small icon buttons (e.g., window dots, close x)
        hits = [s for s in spans if x0 - 2 <= s.cx <= x1 + 2 and y0 - 2 <= s.cy <= y1 + 2]
        return " ".join(s.text for s in hits).strip()

    # Collect OCR spans whose centers fall inside the box (with slight padding)
    pad_x = min(4.0, 0.1 * bw)
    pad_y = min(4.0, 0.15 * bh)
    inside = [
        s
        for s in spans
        if (x0 - pad_x) <= s.cx <= (x1 + pad_x) and (y0 - pad_y) <= s.cy <= (y1 + pad_y)
    ]
    if elem_type == "title_bar":
        # Exclude trailing close 'x' button at far right of title bar
        inside = [s for s in inside if not (s.cx > x1 - 24 and s.text.lower() in ("x", "×"))]
    if inside:
        inside.sort(key=lambda s: (round(s.cy / 10.0), s.bbox[0]))
        return " ".join(s.text for s in inside).strip()[:80]

    # For text_field / slider / checkbox / dropdown, check label immediately to the left
    if elem_type in ("text_field", "slider", "checkbox", "radio", "dropdown"):
        left = [
            s
            for s in spans
            if (x0 - 150) <= s.bbox[2] <= (x0 + 8) and abs(s.cy - 0.5 * (y0 + y1)) <= max(14.0, 0.6 * bh)
        ]
        if left:
            left.sort(key=lambda s: x0 - s.bbox[2])
            return left[0].text.strip()[:80]
    return ""


def _rec_box_text(rgb: np.ndarray, b: list[float], elem_type: str) -> str:
    """Direct CRNN crop OCR fallback with 2x upscaling and dark-theme inversion for small/dark widgets."""
    if elem_type in ("image", "slider", "checkbox", "radio"):
        return ""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    cw, ch = x1 - x0, y1 - y0
    if cw < 10 or ch < 8:
        return ""
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
    if ch > 10 and cw > 10:
        crop = crop[2:-2, 2:-2]
    ocr = get_ocr()
    # For wide title bars, use upscaled detection + rec (CRNN alone squashes ultra-wide strips)
    if (cw / max(1.0, float(ch))) > 6.5:
        up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        best_txt, best_sc = "", 0.0
        for img_try in (up, 255 - up) if float(crop.mean()) < 130.0 else (up,):
            res, _ = ocr(img_try, use_det=True, use_cls=False, use_rec=True)
            if res:
                parts = [str(r[1]).strip() for r in res if float(r[2]) >= 0.35]
                sc = float(np.mean([float(r[2]) for r in res if float(r[2]) >= 0.35])) if parts else 0.0
                if sc > best_sc and parts:
                    best_sc = sc
                    best_txt = " ".join(parts).strip()[:80]
        return best_txt

    if crop.shape[0] < 28:
        crop_proc = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    else:
        crop_proc = crop
    crop_pad = cv2.copyMakeBorder(crop_proc, 6, 6, 6, 6, cv2.BORDER_REPLICATE)

    best_txt, best_sc = "", 0.0
    tries = (crop_pad, 255 - crop_pad) if float(crop.mean()) < 130.0 else (crop_pad,)
    for img_try in tries:
        res, _ = ocr(img_try, use_det=False, use_cls=False, use_rec=True)
        if res and res[0]:
            sc = float(res[0][1])
            txt = str(res[0][0]).strip()
            if sc > best_sc and txt:
                best_sc = sc
                best_txt = txt
        if best_sc >= 0.85:
            break
    if best_sc >= 0.42:
        return best_txt[:80]
    return ""


def _parse_with_learned_detector(rgb: np.ndarray, spans: list[OCRSpan]) -> list[dict[str, Any]]:
    model = _get_learned_detector()
    assert model is not None
    res = model.predict(rgb, device="cpu", imgsz=1280, conf=0.35, iou=0.55, verbose=False)[0]
    names = res.names
    out: list[dict[str, Any]] = []
    if res.boxes is not None:
        boxes = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, cls_id in zip(boxes, clss):
            etype = str(names[int(cls_id)])
            b = [round(float(v), 1) for v in box.tolist()]
            label = _ocr_label_for_box(b, spans, etype)
            if not label:
                label = _rec_box_text(rgb, b, etype)
            out.append({"bbox": b, "type": etype, "label": label})

    # Always ensure exact desktop title bar and its visible dots are cleanly represented
    bar = detect_desktop_title_bar(rgb)
    if bar is not None:
        bar_box = bar["bbox"]
        bar_label = _ocr_label_for_box(bar_box, spans, "title_bar") or _rec_box_text(rgb, bar_box, "title_bar")
        if not any(e["type"] == "title_bar" and _box_iou(e["bbox"], bar_box) > 0.5 for e in out):
            out.append({"bbox": bar_box, "type": "title_bar", "label": bar_label})
        for btn in bar["buttons"]:
            if not any(_box_iou(e["bbox"], btn["bbox"]) > 0.4 for e in out):
                out.append({"bbox": btn["bbox"], "type": "button", "label": ""})
    return out


def _parse_heuristic(rgb: np.ndarray, info: dict[str, Any], spans: list[OCRSpan]) -> list[dict[str, Any]]:
    """Pure OpenCV + RapidOCR fallback parser when no learned detector is available."""
    h, w = rgb.shape[:2]
    elements: list[dict[str, Any]] = []

    # 1. Desktop title bar + buttons
    bar = detect_desktop_title_bar(rgb)
    bar_y1 = 0.0
    if bar is not None:
        bar_y1 = bar["bbox"][3]
        bar_label = _ocr_label_for_box(bar["bbox"], spans, "title_bar")
        elements.append({"bbox": bar["bbox"], "type": "title_bar", "label": bar_label})
        for btn in bar["buttons"]:
            elements.append({"bbox": btn["bbox"], "type": "button", "label": ""})

    # 2. Live image canvas
    canvas = detect_live_canvas(rgb, instrument=info.get("instrument"))
    if canvas is not None:
        elements.append({"bbox": canvas, "type": "image", "label": ""})

    # 3. Classic menu bar items directly below desktop title bar
    menu_y0, menu_y1 = bar_y1, bar_y1 + 34.0
    for sp in spans:
        if menu_y0 <= sp.cy <= menu_y1 and sp.width <= 130 and sp.height <= 28:
            b = [
                round(max(0.0, sp.bbox[0] - 6.0), 1),
                round(max(bar_y1, sp.bbox[1] - 4.0), 1),
                round(min(float(w), sp.bbox[2] + 6.0), 1),
                round(min(float(h), sp.bbox[3] + 4.0), 1),
            ]
            elements.append({"bbox": b, "type": "menu_item", "label": sp.text})

    # 4. Rectangular UI controls via edge/box contours outside the live canvas
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    # Mask out the live canvas interior so micrograph features are never mistaken for widgets
    if canvas is not None:
        cx0, cy0, cx1, cy1 = [int(round(v)) for v in canvas]
        edges[max(0, cy0 + 2) : min(h, cy1 - 2), max(0, cx0 + 2) : min(w, cx1 - 2)] = 0
    edges[: int(menu_y1), :] = 0

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cand_boxes: list[list[float]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if not (14 <= cw <= 340 and 14 <= ch <= 54):
            continue
        area = cv2.contourArea(cnt)
        if area < 0.55 * cw * ch and cv2.arcLength(cnt, True) < 1.5 * (cw + ch):
            continue
        b = [float(x), float(y), float(x + cw), float(y + ch)]
        if any(_box_iou(b, prev) > 0.72 for prev in cand_boxes):
            continue
        if any(_box_iou(b, e["bbox"]) > 0.5 for e in elements):
            continue
        cand_boxes.append(b)

    for b in cand_boxes:
        x0, y0, x1, y1 = [int(v) for v in b]
        bw, bh = x1 - x0, y1 - y0
        label = _ocr_label_for_box(b, spans, "button")
        patch = rgb[y0:y1, x0:x1]
        mean_lum = float(patch.mean()) if patch.size else 128.0
        # Classify widget type heuristically
        if bw > 140 and 18 <= bh <= 30 and ("layout" in label.lower() or "none" in label.lower()):
            etype = "dropdown"
        elif bw >= 160 and 18 <= bh <= 28 and any(
            k in label.lower() for k in ("scan", "magnif", "focus", "column", "camera", "mode", "stage", "gun", "beam", "illum", "electron")
        ):
            etype = "title_bar"
        elif 35 <= bw <= 130 and 18 <= bh <= 30 and mean_lum < 78 and not label:
            etype = "text_field"
        else:
            etype = "button"
        elements.append({"bbox": [round(v, 1) for v in b], "type": etype, "label": label})

    return elements


def detect_widgets_yolo(rgb: np.ndarray, conf: float = 0.22) -> list[dict[str, Any]]:
    """Fast YOLOv11m widget bounding-box & type detector (no OCR) for snapping VLM click coordinates."""
    model = _get_learned_detector()
    if model is None:
        return []
    res = model.predict(rgb, device="cpu", imgsz=1280, conf=conf, iou=0.55, verbose=False)[0]
    names = res.names
    out: list[dict[str, Any]] = []
    if res.boxes is not None:
        boxes = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        for box, cls_id, c in zip(boxes, clss, confs):
            b = [float(v) for v in box.tolist()]
            out.append(
                {
                    "bbox": b,
                    "cx": 0.5 * (b[0] + b[2]),
                    "cy": 0.5 * (b[1] + b[3]),
                    "type": str(names[int(cls_id)]),
                    "conf": float(c),
                }
            )
    return out


def parse_gui_screenshot(rgb: np.ndarray, info: dict[str, Any]) -> list[dict[str, Any]]:
    """Run parse_gui on a screenshot RGB array (no screen interaction)."""
    if _get_learned_detector() is not None:
        spans = run_ocr(rgb, min_score=0.45)
        return _parse_with_learned_detector(rgb, spans)
    spans = run_ocr(rgb, min_score=0.25)
    return _parse_heuristic(rgb, info, spans)
