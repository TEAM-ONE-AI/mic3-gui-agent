"""OCR + regex instrument readout parsers for TEM and SEM GUIs (with Claude Vision fallback).

All parsers operate strictly on screenshots / OCR spans. Zero DOM or twin API access.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from mic3.scope.perception import OCRSpan, detect_live_canvas, run_ocr


def _parse_mag_string(text: str) -> float | None:
    """Parse magnification strings like '36 kx', '5,000 x', '5,000×', '1.2 Mx', '92000'."""
    t = text.replace(",", "").replace("×", "x")
    m = re.search(r"(\d+(?:\.\d+)?)\s*([kKmM])?\s*x\b", t)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "k":
        val *= 1e3
    elif unit == "m":
        val *= 1e6
    return val if 10.0 <= val <= 5e7 else None


def parse_ht_kv_from_spans(spans: list[OCRSpan], instrument: str) -> float | None:
    """Extract acceleration voltage in kV from OCR spans."""
    candidates: list[tuple[int, float]] = []
    for sp in spans:
        t = sp.text
        # Match e.g. '300 kV', '200 kV', '5.00 kV', 'EHT 5.00 kV', 'TEM twin (300 kV)'
        for m in re.finditer(r"(?:eht|ht|hv|vacc)?\s*(\d+(?:\.\d+)?)\s*kv\b", t, flags=re.IGNORECASE):
            val = float(m.group(1))
            if instrument == "TEM" and 40.0 <= val <= 400.0:
                prio = 0 if ("eht" in t.lower() or "spot" in t.lower() or sp.cy < 260) else 1
                candidates.append((prio, val))
            elif instrument == "SEM" and 0.1 <= val <= 40.0:
                prio = 0 if ("eht" in t.lower() or "inlens" in t.lower() or sp.cy > 900) else 1
                candidates.append((prio, val))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def _is_stem_mag_span(sp: OCRSpan, spans: list[OCRSpan], canvas: list[float] | None) -> bool:
    """Return True if a TEM magnification OCR span belongs to the STEM Scan Control panel (e.g. 'Mag 26 kx' above 'FOV 3.85 µm')."""
    if canvas is not None and (canvas[0] <= sp.cx <= canvas[2] and canvas[1] <= sp.cy <= canvas[3]):
        return False
    tl = sp.text.lower()
    if any(k in tl for k in ("stem", "fov", "camera length", "probe")):
        return True
    for other in spans:
        if other is sp:
            continue
        if abs(other.cx - sp.cx) > 270:
            continue
        ol = other.text.lower()
        dy = other.cy - sp.cy  # positive means `other` is below `sp`
        # Same-row 'STEM Mag =' on left paired with '26 kx' on right (up to ~260 px wide)
        if abs(dy) <= 22 and re.search(r"stem\s*mag|^\s*stem\s*$", ol):
            return True
        # 'Scan Control' or 'STEM' header sits ~12-75 px directly above STEM 'Mag 26 kx'
        if -75 <= dy <= -8 and re.search(r"scan\s*control|stem\s*imaging|^\s*stem\s*$", ol):
            return True
        # 'FOV 3.85 µm', '− STEM Mag', or 'Camera length' sits ~10-95 px directly below STEM 'Mag 26 kx'
        if 8 <= dy <= 95 and re.search(r"\bfov\b|camera\s*length|stem\s*mag", ol):
            return True
    return False


def parse_mag_from_spans(spans: list[OCRSpan], instrument: str, canvas: list[float] | None = None) -> float | None:
    """Extract current magnification from HUD, status bar, or Magnification panel OCR spans."""
    candidates: list[tuple[int, float]] = []
    for sp in spans:
        t = sp.text
        tl = t.lower()
        # On TEM, never confuse STEM Scan Control 'Mag 26 kx' with the actual TEM magnification
        if instrument == "TEM" and _is_stem_mag_span(sp, spans, canvas):
            continue
        # Exclude pixel dimensions like 1024x768 or 768 x 576
        if re.search(r"\d+\s*[x×\*]\s*\d+", t):
            # Still check if 'Mag 5,000 x' appears earlier on the same line
            m_mag = re.search(r"mag\s*[=:]?\s*([\d,.]+\s*[kKmM]?\s*[x×])", t, flags=re.IGNORECASE)
            if m_mag:
                val = _parse_mag_string(m_mag.group(1))
                if val is not None:
                    candidates.append((0, val))
            continue

        val = _parse_mag_string(t)
        if val is not None:
            # Prioritize HUD (top-left of canvas), bottom status bar, and explicit 'Mag' / mode labels
            in_hud = False
            if canvas is not None:
                cx0, cy0, cx1, cy1 = canvas
                in_hud = (cx0 <= sp.cx <= cx0 + 360) and (cy0 <= sp.cy <= cy0 + 130)
            in_status = sp.cy >= 920
            if in_hud:
                candidates.append((0, val))
            elif in_status or "mag" in tl or re.search(r"\b(?:sa|lm|mh|mi)\b", tl):
                candidates.append((1, val))
            else:
                candidates.append((2, val))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def parse_beam_nm_from_spans(spans: list[OCRSpan]) -> float | None:
    """Extract TEM illuminated area diameter in nm (from HUD '... µm beam' / '... nm beam')."""
    for sp in spans:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|mm)\s*beam", sp.text, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1))
            u = m.group(2).lower().replace("μ", "µ")
            mult = {"nm": 1.0, "µm": 1e3, "um": 1e3, "mm": 1e6}[u]
            return val * mult
    return None


def parse_tem_focus_nm_from_spans(spans: list[OCRSpan], canvas: list[float] | None = None) -> float | None:
    """Extract TEM focus/defocus readout in nm from the Objective Focus panel (ignoring STEM probe defocus & Stage X/Y)."""
    # Find Objective Focus panel anchors outside the live canvas; strictly reject STEM Scan Control & Alignment labels
    def _is_non_obj_focus(text: str) -> bool:
        tl = text.lower()
        return any(
            k in tl
            for k in (
                "fwhm",
                "probe",
                "mrad",
                "focus size",
                "focus time",
                "spot",
                "current",
                "scan",
                "bright",
                "fast",
            )
        )

    focus_anchors = [
        sp
        for sp in spans
        if re.search(r"\b(?:focus|defocus|eucentric|std\s*focus|c10)\b", sp.text, flags=re.IGNORECASE)
        and not _is_non_obj_focus(sp.text)
        and (canvas is None or not (canvas[0] <= sp.cx <= canvas[2] and canvas[1] <= sp.cy <= canvas[3]))
    ]
    if not focus_anchors:
        return None

    candidates: list[tuple[float, float]] = []
    for sp in spans:
        if canvas is not None and (canvas[0] <= sp.cx <= canvas[2] and canvas[1] <= sp.cy <= canvas[3]):
            continue
        tl = sp.text.lower()
        if any(k in tl for k in ("beam", "stage", "step", "fwhm", "probe", "mrad", "spot", "current", "fov", "aperture")):
            continue
        t_clean = sp.text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
        # Reject stage X/Y merged readouts like 'x 346.4 nm y 200.0 nm'
        if re.search(r"\bx\s*[+-]?\d", tl) and re.search(r"\by\s*[+-]?\d", tl):
            continue
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)\b", t_clean, flags=re.IGNORECASE)
        if not m:
            continue
        val = float(m.group(1))
        u = m.group(2).lower().replace("μ", "µ")
        nm = val * (1e3 if u in ("µm", "um") else 1.0)
        dist = min(abs(sp.cx - a.cx) + 2.0 * abs(sp.cy - a.cy) for a in focus_anchors)
        if dist < 240:
            candidates.append((dist, nm))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def parse_sem_wd_mm_from_spans(spans: list[OCRSpan]) -> float | None:
    """Extract SEM Working Distance in mm (preferring 4-decimal readout from Focus panel over 3-decimal status bar)."""
    candidates: list[tuple[int, float]] = []
    for sp in spans:
        t = sp.text
        # Match e.g. '5.8248 mm' or 'WD 5.825 mm'
        for m in re.finditer(r"(?:wd\s*[=:]?\s*)?(\d+\.\d{2,5})\s*mm\b", t, flags=re.IGNORECASE):
            val = float(m.group(1))
            # SEM WD is typically 1..25 mm (Stage is ~65 mm, Z is ~41.5 mm)
            if 0.5 <= val <= 30.0:
                n_dec = len(m.group(1).split(".")[1])
                # Prefer more decimals (4 decimals in WD panel > 3 decimals in status bar)
                prio = (-n_dec, 0 if "wd" in t.lower() else 1)
                candidates.append((prio, val))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def parse_sem_hfw_um_from_spans(spans: list[OCRSpan]) -> float | None:
    """Extract SEM Horizontal Field Width (HFW / Field) in µm."""
    for sp in spans:
        if re.search(r"(?:hfw|field|width)", sp.text, flags=re.IGNORECASE):
            m = re.search(r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|mm)\b", sp.text, flags=re.IGNORECASE)
            if m:
                v = float(m.group(1))
                u = m.group(2).lower().replace("μ", "µ")
                return v * {"nm": 1e-3, "µm": 1.0, "um": 1.0, "mm": 1e3}[u]
    # Also check standalone '200.68 µm' right next to HFW/Field label
    anchors = [s for s in spans if re.search(r"\b(?:hfw|field|image width)\b", s.text, flags=re.IGNORECASE)]
    for a in anchors:
        for sp in spans:
            if abs(sp.cy - a.cy) < 18 and sp.cx > a.cx:
                m = re.search(r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|mm)\b", sp.text, flags=re.IGNORECASE)
                if m:
                    v = float(m.group(1))
                    u = m.group(2).lower().replace("μ", "µ")
                    return v * {"nm": 1e-3, "µm": 1.0, "um": 1.0, "mm": 1e3}[u]
    return None


def parse_stage_um_from_spans(
    spans: list[OCRSpan], instrument: str, *, allow_unanchored: bool = False
) -> tuple[float, float] | None:
    """Extract stage (X, Y) in µm from Stage/Goniometer panel or status bar OCR spans."""
    if instrument == "SEM":
        # Match 'Stage 65.000, 65.000 mm' or '65.000, 65.000 mm'
        candidates: list[tuple[int, float, float]] = []
        for sp in spans:
            m = re.search(
                r"(?:stage\s*)?(-?\d+\.\d+)\s*[,;]\s*(-?\d+\.\d+)\s*(mm|µm|μm|um)\b",
                sp.text,
                flags=re.IGNORECASE,
            )
            if m:
                x, y = float(m.group(1)), float(m.group(2))
                u = m.group(3).lower().replace("μ", "µ")
                mult = 1e3 if u == "mm" else 1.0
                # Prefer higher decimal precision
                dec = max(len(m.group(1).split(".")[1]), len(m.group(2).split(".")[1]))
                candidates.append((-dec, x * mult, y * mult))
        if candidates:
            candidates.sort(key=lambda c: c[0])
            return candidates[0][1], candidates[0][2]
        return None

    # TEM: Require Stage/Goniometer/CompuStage/Tilt anchor (or tight crop via allow_unanchored)
    # so we NEVER confuse Stigmator/Alignment '0 nm 0 nm' or STEM 'probe FWHM 20.7 nm · defocus -429 nm' with Stage!
    anchors = [
        s
        for s in spans
        if re.search(r"stage|goniometer|compustage|tilt\s*x|tilt\s*y|x\s*/\s*y\s*[µμu]m", s.text, flags=re.IGNORECASE)
    ]

    def _near_stage_anchor(sp: OCRSpan) -> bool:
        if allow_unanchored:
            return True
        tl = sp.text.lower()
        if "stage" in tl or "goniometer" in tl:
            return True
        if not anchors:
            return False
        return any(abs(sp.cx - a.cx) <= 230 and -120 <= (sp.cy - a.cy) <= 260 for a in anchors)

    for sp in spans:
        tl = sp.text.lower()
        if any(k in tl for k in ("beam", "step", "fwhm", "defocus", "probe", "stigm", "shift", "mrad", "aperture")):
            continue
        if not _near_stage_anchor(sp):
            continue
        t_clean = sp.text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
        ms = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)", t_clean, flags=re.IGNORECASE)
        if len(ms) >= 2:
            vals = []
            for v_s, u_s in ms[:2]:
                u = u_s.lower().replace("μ", "µ")
                vals.append(float(v_s) * (1e-3 if u == "nm" else 1.0))
            return vals[0], vals[1]

    # Separate X and Y lines near Stage / Goniometer anchor
    if anchors:
        ax, ay = anchors[0].cx, anchors[0].cy
        x_val: float | None = None
        y_val: float | None = None
        for sp in spans:
            if abs(sp.cx - ax) > 220 or not (-60 <= sp.cy - ay <= 260):
                continue
            tl = sp.text.lower()
            if any(k in tl for k in ("tilt", "stigm", "shift", "fwhm", "defocus")):
                continue
            mx = re.search(r"\bX\s*[=:]?\s*([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)?", sp.text, flags=re.IGNORECASE)
            if mx and x_val is None:
                u = (mx.group(2) or "µm").lower().replace("μ", "µ")
                x_val = float(mx.group(1)) * (1e-3 if u == "nm" else 1.0)
            my = re.search(r"\bY\s*[=:]?\s*([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)?", sp.text, flags=re.IGNORECASE)
            if my and y_val is None:
                u = (my.group(2) or "µm").lower().replace("μ", "µ")
                y_val = float(my.group(1)) * (1e-3 if u == "nm" else 1.0)
        if x_val is not None and y_val is not None:
            return x_val, y_val
    return None


def read_focus_nm_in_region(rgb: np.ndarray, center_xy: tuple[float, float], half_w: int = 160, half_h: int = 45) -> float | None:
    """High-accuracy upscaled OCR crop for reading small TEM Focus readouts (e.g. '0 nm', '-600 nm', '+2.00 µm')."""
    import cv2

    h, w = rgb.shape[:2]
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    # Try a tight crop right on the numeric readout first (avoids neighbor labels), then wider context
    for hw, hh in ((min(95, half_w), min(30, half_h)), (half_w, half_h)):
        x0, y0 = max(0, cx - hw), max(0, cy - hh)
        x1, y1 = min(w, cx + hw), min(h, cy + hh)
        if x1 - x0 < 16 or y1 - y0 < 10:
            continue
        crop = rgb[y0:y1, x0:x1]
        up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        up_pad = cv2.copyMakeBorder(up, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        for img_try in (up_pad, 255 - up_pad):
            sp_list = run_ocr(img_try, min_score=0.18)
            for sp in sp_list:
                t_clean = sp.text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
                m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)", t_clean, flags=re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    u = m.group(2).lower().replace("μ", "µ")
                    return val * (1e3 if u in ("µm", "um") else 1.0)
    return None


def read_stage_um_in_region(rgb: np.ndarray, center_xy: tuple[float, float], half_w: int = 210, half_h: int = 34) -> tuple[float, float] | None:
    """High-accuracy upscaled OCR crop for dark-theme TEM Stage X/Y readouts (e.g. 'x 413.2 nm y -402.4 nm')."""
    import cv2

    h, w = rgb.shape[:2]
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    x0, y0 = max(0, cx - half_w), max(0, cy - half_h)
    x1, y1 = min(w, cx + half_w), min(h, cy + half_h)
    if x1 - x0 < 24 or y1 - y0 < 12:
        return None
    crop = rgb[y0:y1, x0:x1]
    up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    up_pad = cv2.copyMakeBorder(up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
    for img_try in (up_pad, 255 - up_pad):
        sp_list = run_ocr(img_try, min_score=0.18)
        if not sp_list:
            continue
        res = parse_stage_um_from_spans(sp_list, "TEM", allow_unanchored=True)
        if res is not None:
            return res
        # Join horizontally split spans on the same row (e.g. 'X 413.2' + 'nm y -402.4 nm')
        sp_sorted = sorted(sp_list, key=lambda s: (round(s.cy / 30.0), s.bbox[0]))
        joined = " ".join(s.text for s in sp_sorted)
        joined = joined.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
        ms = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*(nm|µm|μm|um)", joined, flags=re.IGNORECASE)
        if len(ms) >= 2:
            vals = []
            for v_s, u_s in ms[:2]:
                u = u_s.lower().replace("μ", "µ")
                vals.append(float(v_s) * (1e-3 if u == "nm" else 1.0))
            return vals[0], vals[1]
    return None


def read_all_from_screenshot(rgb: np.ndarray, instrument: str) -> dict[str, Any]:
    """Extract all visible readouts from a single screenshot using local OCR."""
    canvas = detect_live_canvas(rgb, instrument=instrument)
    spans = run_ocr(rgb, min_score=0.35)
    return {
        "ht_kv": parse_ht_kv_from_spans(spans, instrument),
        "mag": parse_mag_from_spans(spans, instrument, canvas=canvas),
        "beam_nm": parse_beam_nm_from_spans(spans) if instrument == "TEM" else None,
        "focus_nm": parse_tem_focus_nm_from_spans(spans, canvas=canvas) if instrument == "TEM" else None,
        "wd_mm": parse_sem_wd_mm_from_spans(spans) if instrument == "SEM" else None,
        "hfw_um": parse_sem_hfw_um_from_spans(spans) if instrument == "SEM" else None,
        "stage_um": parse_stage_um_from_spans(spans, instrument),
        "spans": spans,
        "canvas": canvas,
    }
