"""Hybrid GUI Controller for SCOPE: combines local CV/OCR/physics precision with Claude Vision semantic reasoning.

Strictly uses the public Screen interface (screenshot, click, double_click, drag, move, scroll, type, key, wait).
Zero DOM, browser internals, hidden simulator state, or microscope API access.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from PIL import Image

from mic3.scope.llm import ESCALATION_VISION_MODEL, ClaudeClient
from mic3.scope.parser import detect_widgets_yolo
from mic3.scope.perception import (
    OCRSpan,
    detect_live_canvas,
    find_ocr_matches,
    normalize_text,
    run_ocr,
)
from mic3.scope.physics import (
    compute_focus_metrics,
    detect_sem_particles,
    detect_tem_particles,
    is_tem_phosphor_screen,
)
from mic3.scope.readouts import (
    read_all_from_screenshot,
    read_focus_nm_in_region,
    read_stage_um_in_region,
)
from mic3.scope.window import (
    click_menu_item,
    close_all_floating_panels,
    ensure_maximized,
    open_panel_from_view_menu,
)


@dataclass
class SessionCache:
    """Per-Screen session state (invalidated when layout/panels change)."""

    controls: dict[str, tuple[float, float]] = field(default_factory=dict)
    last_canvas: list[float] | None = None
    maximized: bool = False
    no_stage_inputs: bool = False


_SESSION_CACHE: WeakKeyDictionary[Any, SessionCache] = WeakKeyDictionary()


def get_session(screen) -> SessionCache:
    if screen not in _SESSION_CACHE:
        _SESSION_CACHE[screen] = SessionCache()
    return _SESSION_CACHE[screen]


def invalidate_controls(screen) -> None:
    get_session(screen).controls.clear()


# Verified View-menu item patterns across TEM and SEM vendor skins
PANEL_VIEW_PATTERNS: dict[str, dict[str, list[str]]] = {
    "SEM": {
        "gun": [r"ht\s*/\s*gun", r"^gun$", r"hv\s*/\s*emission", r"electron\s*beam"],
        "beam": [r"^beam$", r"probe\s*current", r"ht\s*/\s*gun"],
        "scan": [r"^scan$", r"scanning", r"photo", r"acquire"],
        "mag": [r"magnif", r"\bmag\b", r"view\s*field"],
        "focus": [r"focus", r"\bwd\b", r"stigm"],
        "stage": [r"^stage$", r"stage\s*nav"],
        "status": [r"status"],
    },
    "TEM": {
        "beam": [r"beam\s*settings", r"^column$", r"column\s*valve", r"valve", r"specimen\s*/\s*beam", r"gun\s*/\s*beam", r"evacu"],
        "camera": [r"camera", r"acquire", r"capture", r"record"],
        "mag": [r"magnif", r"\bmag\b"],
        "focus": [r"^focus$", r"obj\s*focus", r"defocus"],
        "illum": [r"intensity", r"spot\s*size", r"illum", r"luminat", r"bright", r"condens", r"^probe$"],
        "stage": [r"goniometer", r"\bstage\b", r"compustage"],
        "status": [r"information", r"status"],
    },
}


class ScopeController:
    """Universal GUI instrument controller operating across TEM (300/200 kV) and SEM randomized skins."""

    def __init__(self, llm: ClaudeClient | None = None) -> None:
        self.llm = llm or ClaudeClient()

    # ------------------------------------------------------------------ workspace & panel management
    def prepare_workspace(self, screen, info: dict[str, Any]) -> np.ndarray:
        """Ensure desktop window is maximized and no modal image viewer is blocking."""
        screen.key("Escape")
        screen.wait(0.2)
        rgb = ensure_maximized(screen)
        sess = get_session(screen)
        sess.maximized = True
        canvas = detect_live_canvas(rgb, instrument=info.get("instrument"))
        if canvas is not None:
            sess.last_canvas = canvas
        return rgb

    def clear_floating_obstructions(self, screen) -> bool:
        """Close floating panels via Window -> Close floating panels (Level 2) and invalidate cache."""
        ok = close_all_floating_panels(screen, llm=self.llm)
        if ok:
            invalidate_controls(screen)
        return ok

    def open_panel(self, screen, info: dict[str, Any], panel_kind: str) -> bool:
        """Open a control panel group via the View menu with universal semantic fallback for unfamiliar vendor names."""
        inst = info.get("instrument", "TEM")
        pats = PANEL_VIEW_PATTERNS.get(inst, {}).get(panel_kind, [panel_kind])
        goal_map = {
            "gun": "SEM Gun / High Voltage / Emission / Column Chamber Valve control panel",
            "beam": (
                "TEM Column Valve / Beam Settings / Specimen-Beam / Evacuation control panel "
                "(contains 'Column valve' or 'Col. Valves Closed' toggle; NOT 'FEG Control' and NOT 'HV/Filament'!)"
                if inst == "TEM"
                else "SEM Beam / Probe Current / Gun control panel"
            ),
            "camera": "TEM Camera / Camera View / Acquire panel (contains 'Acquire'/'Save' button and 'Screen Up/Down'; NOT STEM 'Detector'!)",
            "scan": "SEM Scan / Capture / Acquire / Photo panel",
            "mag": f"{inst} Magnification control panel",
            "focus": f"{inst} Focus / Defocus / Working Distance (WD) control panel",
            "illum": "TEM Illumination / Intensity / Brightness / Probe / Condenser / C2 beam diameter panel",
            "stage": f"{inst} Stage / Goniometer / CompuStage / Specimen X-Y movement panel",
            "status": f"{inst} Instrument Status / Information readout panel",
        }
        goal = goal_map.get(panel_kind, f"{inst} {panel_kind} control panel")
        if open_panel_from_view_menu(screen, pats, llm=self.llm, semantic_goal=goal):
            invalidate_controls(screen)
            return True
        return False

    def _detect_control_columns(self, rgb: np.ndarray, inst: str = "TEM") -> list[tuple[int, int, float]]:
        """Return all docked control columns [(x0, x1, scroll_x), ...] outside the live canvas, excluding gallery panes.

        Handles single-sidebar (left or right), dual-side (left + right), AND double-wide left/right sidebars
        (e.g. canvas[0] = 619 px with two 300 px columns side by side).
        """
        h, w = rgb.shape[:2]
        canvas = detect_live_canvas(rgb, instrument=inst)
        candidates: list[tuple[int, int]] = []
        if canvas is not None:
            left_w = int(canvas[0])
            right_x = int(canvas[2])
            right_w = w - right_x
            if left_w >= 500:
                mid = left_w // 2
                candidates.extend([(0, mid), (mid, left_w)])
            elif left_w >= 180:
                candidates.append((0, min(320, left_w)))
            if right_w >= 500:
                mid = right_x + right_w // 2
                candidates.extend([(mid, w), (right_x, mid)])
            elif right_w >= 180:
                candidates.append((max(w - 320, right_x), w))
        if not candidates:
            candidates = [(0, 310), (w - 310, w)]

        cols: list[tuple[int, int, float, int]] = []
        for x0, x1 in candidates:
            top_spans = run_ocr(rgb, roi=(x0, 60, x1, 210), min_score=0.35)
            is_gallery = any(
                any(
                    g in s.text.lower()
                    for g in (
                        "captured images",
                        "image gallery",
                        "acquired images",
                        "nothing acquired",
                        "data panel",
                        "thumbnails",
                        "saved images",
                    )
                )
                for s in top_spans
            )
            if is_gallery:
                continue
            body_spans = run_ocr(rgb, roi=(x0, 70, x1, h - 45), min_score=0.35)
            n_txt = len(body_spans)
            if n_txt >= 1:
                cols.append((x0, x1, 0.5 * (x0 + x1), n_txt))

        if not cols:
            return [(0, 310, 145.0), (w - 310, w, float(w - 145))]
        cols.sort(key=lambda c: -c[3])
        return [(c[0], c[1], c[2]) for c in cols]

    def _detect_docked_column_x(self, rgb: np.ndarray, inst: str = "TEM", hint_x: float | None = None) -> float:
        """Return x coordinate inside a docked control column, NEVER inside gallery or live view."""
        cols = self._detect_control_columns(rgb, inst=inst)
        if hint_x is not None:
            for x0, x1, cx in cols:
                if x0 <= hint_x <= x1:
                    return float(hint_x)
        return cols[0][2]

    def scroll_side_column(self, screen, rgb: np.ndarray, dy: int = 550) -> np.ndarray:
        """Scroll whichever outer side column holds the docked control panels."""
        h = rgb.shape[0]
        col_x = self._detect_docked_column_x(rgb)
        screen.scroll(col_x, h * 0.5, dy=dy)
        screen.wait(0.35)
        invalidate_controls(screen)
        return screen.screenshot()

    def _scroll_column_for_panel_ex(
        self, screen, info: dict[str, Any], panel_kind: str, *, skip_current: bool = False
    ) -> tuple[np.ndarray, bool]:
        """In Level 1 (tall docked column(s)), scan every non-gallery control column until panel_kind appears."""
        rgb = screen.screenshot()
        inst = info.get("instrument", "TEM")
        cols = self._detect_control_columns(rgb, inst=inst)
        h = rgb.shape[0]

        kw_map = {
            "TEM": {
                "beam": [r"column\s*valve", r"col\.?\s*valve", r"open/close", r"\bvalve\b", r"beam\s*on", r"beam\s*settings"],
                # CRITICAL: never match bare 'Acquire' inside the EDS panel!
                "camera": [r"screen\s*down", r"screen\s*up", r"screen\s*in", r"screen\s*out", r"camera\s*view", r"camera\s*control", r"exposure", r"binning", r"live\s*fft"],
                "mag": [r"magnif", r"\+\s*mag", r"-\s*mag", r"\bsa\b.*\bmh\b"],
                # CRITICAL: never match STEM Scan Control 'probe FWHM ... defocus -429 nm' or 'Focus Size'!
                "focus": [r"^defocus$", r"c10\s*\(defocus\)", r"obj\.?\s*focus", r"eucentric\s*focus", r"\beucentric\b", r"std\s*focus"],
                # CRITICAL: never match display 'Main image -> Brightness', Alignment 'BRIGHT', or Adjust 'Illumination Shift'!
                "illum": [r"illum\w*\s*(?:area|size|diam|beam)", r"[+\-−]\s*illum", r"c2\s*\(beam", r"spot\s*size", r"condens", r"beam\s*size", r"beam\s*diam", r"^intensity$", r"intensity\s*/", r"^probe$"],
                "stage": [r"stage", r"goniometer", r"tilt\s*x", r"stage\s*neutral"],
            },
            "SEM": {
                "gun": [r"gun\s*valve", r"col\.?\s*chamber", r"\bvalve\b", r"electron\s*beam", r"hv\s*/\s*emission", r"^gun$"],
                "scan": [r"scan\s*speed", r"\bphoto\b", r"\bfreeze\b", r"\bcapture\b"],
                "mag": [r"magnif", r"view\s*field", r"image\s*width", r"\bhfw\b", r"mag\s*x2"],
                "focus": [r"focus\s*/\s*stigm", r"wd\s*&\s*focus", r"wd\s*&\s*z", r"\bwd\s*=", r"wd\s*\(mm\)", r"wd\s*[−\-+]", r"working\s*dist", r"stigmator"],
                "stage": [r"stage\s*nav", r"x\s*/\s*y\s*/\s*z", r"\btilt\b", r"stage"],
            },
        }
        pats = kw_map.get(inst, {}).get(panel_kind, [panel_kind])

        def panel_match_y(img: np.ndarray, rx0: int, rx1: int) -> float | None:
            """Return max cy of matching panel anchor in (rx0..rx1), or None if absent (never clips bottom panels!)."""
            spans = run_ocr(img, roi=(rx0, 60, rx1, max(120, h - 35)), min_score=0.35)
            hits = find_ocr_matches(spans, pats)
            if hits:
                return max(s.cy for s in hits)
            if inst == "TEM" and panel_kind == "focus":
                # Also match non-STEM 'defocus' labels and Fine+Coarse pair
                non_stem_df = [
                    s
                    for s in spans
                    if re.search(r"\bdefocus\b", s.text, flags=re.IGNORECASE)
                    and not any(k in s.text.lower() for k in ("fwhm", "mrad", "probe", "spot", "current"))
                ]
                if non_stem_df:
                    return max(s.cy for s in non_stem_df)
                fines = find_ocr_matches(spans, [r"^fine$"])
                coarses = find_ocr_matches(spans, [r"^coarse$"])
                if fines and coarses:
                    return max(s.cy for s in fines + coarses)
            if inst == "TEM" and panel_kind == "illum":
                # Compound JEOL/Hitachi signature: 'Spot' row immediately above 'Brightness' row (never display Brightness!)
                spots = find_ocr_matches(spans, [r"^spot$"])
                brights = find_ocr_matches(spans, [r"^brightness$"])
                for sp_s in spots:
                    for sp_b in brights:
                        if 8 <= (sp_b.cy - sp_s.cy) <= 95:
                            return sp_b.cy
            return None

        def nudge_if_low(img: np.ndarray, col_x: float, match_y: float) -> np.ndarray:
            if match_y > h - 185:
                screen.scroll(col_x, h * 0.5, dy=280)
                screen.wait(0.28)
                invalidate_controls(screen)
                return screen.screenshot()
            return img

        # Check if already visible in ANY non-gallery control column (unless caller already confirmed current view lacks it!)
        if not skip_current:
            for x0, x1, col_x in cols:
                my = panel_match_y(rgb, x0, x1)
                if my is not None:
                    return nudge_if_low(rgb, col_x, my), True

        # If skip_current=True, first scroll down from the current position to get past any decoy panel!
        if skip_current:
            x0, x1, col_x = cols[0]
            prev_col = rgb[60 : h - 40, x0:x1].astype(np.float32)
            screen.scroll(col_x, h * 0.5, dy=520)
            screen.wait(0.30)
            invalidate_controls(screen)
            rgb2 = screen.screenshot()
            cur_col = rgb2[60 : h - 40, x0:x1].astype(np.float32)
            if float(np.mean(np.abs(cur_col - prev_col))) >= 0.5:
                return rgb2, True

        # Scan each control column top-to-bottom (stops immediately if bottom reached!)
        for x0, x1, col_x in cols:
            screen.scroll(col_x, h * 0.5, dy=-5000)
            screen.wait(0.30)
            invalidate_controls(screen)
            rgb = screen.screenshot()
            if not skip_current:
                my = panel_match_y(rgb, x0, x1)
                if my is not None:
                    return nudge_if_low(rgb, col_x, my), True

            for _ in range(10):
                prev_col = rgb[60 : h - 40, x0:x1].astype(np.float32)
                screen.scroll(col_x, h * 0.5, dy=550)
                screen.wait(0.30)
                invalidate_controls(screen)
                rgb = screen.screenshot()
                my = panel_match_y(rgb, x0, x1)
                if my is not None:
                    return nudge_if_low(rgb, col_x, my), True
                cur_col = rgb[60 : h - 40, x0:x1].astype(np.float32)
                if float(np.mean(np.abs(cur_col - prev_col))) < 0.4:
                    break
        return rgb, False

    def _scroll_column_for_panel(self, screen, info: dict[str, Any], panel_kind: str) -> np.ndarray:
        rgb, _ = self._scroll_column_for_panel_ex(screen, info, panel_kind)
        return rgb

    def _get_live_crop(self, screen, info: dict[str, Any]) -> tuple[np.ndarray, list[float]]:
        rgb = screen.screenshot()
        inst = info.get("instrument", "TEM")
        canvas = detect_live_canvas(rgb, instrument=inst)
        sess = get_session(screen)
        if canvas is None:
            canvas = sess.last_canvas or [350.0, 110.0, 1250.0, 900.0]
        else:
            sess.last_canvas = canvas
        x0, y0, x1, y1 = [int(round(v)) for v in canvas]
        h, w = rgb.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        return rgb[y0:y1, x0:x1], [float(x0), float(y0), float(x1), float(y1)]

    # ------------------------------------------------------------------ Claude Vision semantic locator
    def _ask_claude_locate(
        self,
        rgb: np.ndarray,
        info: dict[str, Any],
        target_description: str,
        purpose: str = "locate_control",
        escalate: bool = False,
    ) -> dict[str, Any] | None:
        if not self.llm.available():
            return None
        h, w = rgb.shape[:2]
        max_w = 1280
        scale = min(1.0, max_w / float(w))
        rw, rh = int(round(w * scale)), int(round(h * scale))
        prompt = (
            f"You are operating a {info.get('instrument', 'EM')} microscope GUI (Level {info.get('level', 1)}). "
            f"The screenshot is {rw}x{rh} pixels.\n"
            f"Task: Locate the following control(s): {target_description}\n"
            "Rules:\n"
            "- If ALL requested control(s) are clearly visible and NOT covered by a floating window, return status='found' "
            f"with their EXACT pixel centers (x, y) in this {rw}x{rh} image.\n"
            "- If a floating panel is covering the needed control, return status='close_floating'.\n"
            "- If the control's panel is docked off-screen vertically in the side column (partially cut off at bottom/top), "
            "return status='scroll' with scroll_x and scroll_dy (positive=down, negative=up).\n"
            "- If the control's panel is closed/missing (Level 2), return status='open_panel' with panel_hint.\n"
            "Return ONLY valid JSON with schema:\n"
            '{"status": "found"|"close_floating"|"scroll"|"open_panel"|"not_found", '
            '"controls": {"<key>": {"x": 123, "y": 456, "label": "..."}}, '
            '"values": {}, "panel_hint": "", "scroll_x": 140, "scroll_dy": 400, "note": ""}'
        )
        try:
            data, used_scale = self.llm.ask_vision_json(
                rgb,
                prompt,
                model=(ESCALATION_VISION_MODEL if escalate else None),
                max_tokens=640,
                purpose=(f"{purpose}_opus" if escalate else purpose),
                max_width=max_w,
                quality=82,
            )
        except Exception:
            return None

        if not isinstance(data, dict):
            return None
        inv = 1.0 / (used_scale or 1.0)
        controls = data.get("controls") or {}
        scaled: dict[str, dict[str, Any]] = {}
        for k, v in controls.items():
            if isinstance(v, dict) and "x" in v and "y" in v:
                try:
                    scaled[k] = {
                        "x": float(v["x"]) * inv,
                        "y": float(v["y"]) * inv,
                        "label": str(v.get("label", "")),
                    }
                except Exception:
                    continue
        data["controls"] = scaled
        if "scroll_x" in data and data["scroll_x"] is not None:
            data["scroll_x"] = float(data["scroll_x"]) * inv
        return data

    def _ask_claude_readouts(self, rgb: np.ndarray, info: dict[str, Any], need: list[str]) -> dict[str, Any]:
        """Use Claude Vision as fallback when local OCR misses a readout."""
        if not self.llm.available():
            return {}
        inst = info.get("instrument", "TEM")
        prompt = (
            f"Read the current {inst} microscope numeric values shown on this GUI screenshot.\n"
            f"Requested fields: {', '.join(need)}\n"
            "Return ONLY valid JSON with any values you can clearly read (use null if not visible):\n"
            '{"ht_kv": null, "mag": null, "beam_nm": null, "focus_nm": null, "wd_mm": null, '
            '"stage_x_um": null, "stage_y_um": null, "valve_open": null}\n'
            "IMPORTANT unit conversions:\n"
            "- mag: plain number (e.g. '36 kx' -> 36000, '5,000 x' -> 5000)\n"
            "- beam_nm: in nm (e.g. '1.07 µm beam' -> 1070)\n"
            "- focus_nm: in nm (e.g. '-1.40 µm' -> -1400, '+200 nm' -> 200)\n"
            "- wd_mm: in mm (e.g. '5.8248 mm' -> 5.8248)\n"
            "- stage_x_um, stage_y_um: in µm! Note SEM displays mm (e.g. '65.000 mm' -> 65000.0 µm); TEM displays µm or nm!"
        )
        try:
            data, _ = self.llm.ask_vision_json(rgb, prompt, max_tokens=256, purpose="readouts_fallback", max_width=1280)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _snap_to_ocr(
        self, pt: tuple[float, float], spans: list[OCRSpan], label_hint: str = "", radius: float = 24.0
    ) -> tuple[float, float]:
        px, py = pt
        best = None
        hn = normalize_text(label_hint)
        for sp in spans:
            d = math.hypot(sp.cx - px, sp.cy - py)
            if d <= radius:
                sn = normalize_text(sp.text)
                bonus = 10.0 if (hn and (hn in sn or sn in hn)) else 0.0
                score = d - bonus
                if best is None or score < best[0]:
                    best = (score, (sp.cx, sp.cy))
        return best[1] if best is not None else pt

    def _snap_to_yolo(
        self,
        pt: tuple[float, float],
        widgets: list[dict[str, Any]],
        expected_type: str | None = None,
        max_radius: float = 65.0,
    ) -> tuple[float, float]:
        """Snap a VLM-predicted (x, y) onto the exact pixel center of the nearest matching YOLOv11m widget box.

        For text_field controls, strongly prefers horizontal same-row snapping (|dy| <= 22 px, |dx| <= 95 px)
        so horizontal label-to-input offsets snap accurately without ever jumping vertically to another row.
        """
        if not widgets:
            return pt
        px, py = pt
        # 1. If pt is already strictly inside a widget of the expected type, snap to its exact center!
        for w in widgets:
            if expected_type and w["type"] != expected_type:
                continue
            x0, y0, x1, y1 = w["bbox"]
            if x0 <= px <= x1 and y0 <= py <= y1:
                return (w["cx"], w["cy"])
        # 2. For text_field: prefer same-row horizontal snap (prevents vertical row-jumping!)
        if expected_type == "text_field":
            row_best = None
            for w in widgets:
                if w["type"] != "text_field":
                    continue
                dx = abs(w["cx"] - px)
                dy = abs(w["cy"] - py)
                if dy <= 22.0 and dx <= 95.0:
                    cost = dx + 3.0 * dy
                    if row_best is None or cost < row_best[0]:
                        row_best = (cost, (w["cx"], w["cy"]))
            if row_best is not None:
                return row_best[1]
        # 3. Otherwise snap to closest widget of the expected type within max_radius
        best = None
        for w in widgets:
            if expected_type and w["type"] != expected_type:
                continue
            d = math.hypot(w["cx"] - px, w["cy"] - py)
            if d <= max_radius:
                if best is None or d < best[0]:
                    best = (d, (w["cx"], w["cy"]))
        return best[1] if best is not None else pt

    def _locate_group(
        self,
        screen,
        info: dict[str, Any],
        cache_prefix: str,
        required_keys: list[str],
        claude_desc: str,
        panel_kind: str,
        *,
        max_rounds: int = 4,
    ) -> dict[str, tuple[float, float]]:
        """Locate a named group of controls via cache + Claude Vision semantics + YOLOv11m exact box snapping."""
        sess = get_session(screen)
        if all(f"{cache_prefix}:{k}" in sess.controls for k in required_keys):
            prefix = f"{cache_prefix}:"
            return {k[len(prefix) :]: v for k, v in sess.controls.items() if k.startswith(prefix)}

        rgb = self.prepare_workspace(screen, info)
        for attempt in range(max_rounds):
            ans = self._ask_claude_locate(
                rgb, info, claude_desc, purpose=f"locate_{cache_prefix}", escalate=(attempt >= 2)
            )
            if ans:
                st = ans.get("status", "")
                ctrls = ans.get("controls") or {}
                if st == "found" and all(k in ctrls for k in required_keys):
                    widgets = detect_widgets_yolo(rgb)
                    out: dict[str, tuple[float, float]] = {}
                    for k, v in ctrls.items():
                        pt = (v["x"], v["y"])
                        if k.endswith("_in"):
                            pt = self._snap_to_yolo(pt, widgets, expected_type="text_field", max_radius=75.0)
                        elif k != "readout":
                            pt = self._snap_to_yolo(pt, widgets, expected_type="button", max_radius=22.0)
                        sess.controls[f"{cache_prefix}:{k}"] = pt
                        out[k] = pt
                    return out
                elif st == "close_floating":
                    self.clear_floating_obstructions(screen)
                    rgb = screen.screenshot()
                    continue
                elif st == "open_panel":
                    prev_rgb = rgb
                    rgb = self._reveal_panel(screen, info, panel_kind, skip_current=(attempt >= 1))
                    if (
                        info.get("level", 1) < 2
                        and float(np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)))) < 0.6
                    ):
                        # Current view did not change (decoy OCR match!) -> force scroll down or open via View menu!
                        rgb = self._reveal_panel(screen, info, panel_kind, skip_current=True)
                        if float(np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)))) < 0.6:
                            self.open_panel(screen, info, panel_kind)
                            rgb = screen.screenshot()
                    continue
                elif st == "scroll":
                    col_x = self._detect_docked_column_x(rgb, inst=info.get("instrument", "TEM"), hint_x=ans.get("scroll_x"))
                    sdy = float(ans.get("scroll_dy") or 550.0)
                    screen.scroll(col_x, 500.0, dy=sdy)
                    screen.wait(0.35)
                    invalidate_controls(screen)
                    rgb = screen.screenshot()
                    continue

            # Deterministic workspace recovery if panel is hidden/covered/scrolled
            if attempt == 0:
                rgb = self._reveal_panel(screen, info, panel_kind)
            elif attempt == 1:
                if info.get("level", 1) >= 2:
                    self.clear_floating_obstructions(screen)
                    self.open_panel(screen, info, panel_kind)
                    rgb = screen.screenshot()
                else:
                    # Also try clicking a relevant work-set tab if present (e.g. Setup/Search/Tune/Camera)
                    rgb = self._scroll_column_for_panel(screen, info, panel_kind)
            elif attempt == 2:
                rgb = self.scroll_side_column(screen, rgb, dy=600)
        return {}

    def _type_into_field(self, screen, pt: tuple[float, float], text: str) -> None:
        screen.click(pt[0], pt[1])
        screen.wait(0.12)
        screen.key("Control+a")
        screen.key("Backspace")
        screen.wait(0.08)
        screen.type(str(text))
        screen.wait(0.12)

    def _fill_and_submit(
        self,
        screen,
        info: dict[str, Any],
        cache_prefix: str,
        field_values: dict[str, str],
        submit_key: str,
        claude_desc: str,
        panel_kind: str,
        *,
        wait_after: float = 1.0,
    ) -> bool:
        req = list(field_values.keys()) + [submit_key]
        pts = self._locate_group(screen, info, cache_prefix, req, claude_desc, panel_kind)
        if not pts or not all(k in pts for k in field_values):
            return False
        for k, val in field_values.items():
            self._type_into_field(screen, pts[k], val)
        if submit_key in pts:
            screen.click(pts[submit_key][0], pts[submit_key][1])
        else:
            screen.key("Enter")
        screen.wait(wait_after)
        return True

    def locate_and_click(
        self,
        screen,
        info: dict[str, Any],
        control_key: str,
        ocr_patterns: list[str],
        claude_desc: str,
        panel_kind: str,
        *,
        wait_after: float = 0.5,
        use_cache: bool = True,
        max_rounds: int = 4,
    ) -> bool:
        """Find a single button by cache -> OCR -> Claude Vision (with Level 2 panel opening/closing/scrolling) and click it."""
        sess = get_session(screen)
        if use_cache and control_key in sess.controls:
            x, y = sess.controls[control_key]
            screen.click(x, y)
            screen.wait(wait_after)
            return True

        rgb = self.prepare_workspace(screen, info)
        canvas = detect_live_canvas(rgb, instrument=info.get("instrument"))

        for attempt in range(max_rounds):
            spans = run_ocr(rgb, min_score=0.42)
            widgets = detect_widgets_yolo(rgb, conf=0.25)
            btn_boxes = [w["bbox"] for w in widgets if w["type"] == "button"]
            ui_spans = []
            for sp in spans:
                if sp.cy < 58:
                    continue
                in_btn = any(b[0] - 4 <= sp.cx <= b[2] + 4 and b[1] - 4 <= sp.cy <= b[3] + 4 for b in btn_boxes)
                if not in_btn and canvas is not None:
                    cx0, cy0, cx1, cy1 = canvas
                    if cx0 + 4 <= sp.cx <= cx1 - 4 and cy0 + 4 <= sp.cy <= cy1 - 4:
                        continue
                ui_spans.append(sp)

            if ocr_patterns:
                # Only fast-click OCR matches that sit inside a YOLO-detected button (never headers/tabs/labels!)
                btn_spans = [
                    sp
                    for sp in ui_spans
                    if any(b[0] - 4 <= sp.cx <= b[2] + 4 and b[1] - 4 <= sp.cy <= b[3] + 4 for b in btn_boxes)
                ]
                hits = find_ocr_matches(btn_spans if btn_boxes else ui_spans, ocr_patterns)
                if hits:
                    hits.sort(key=lambda s: (len(s.text), -s.score))
                    pt = self._snap_to_yolo((hits[0].cx, hits[0].cy), widgets, expected_type="button", max_radius=24.0)
                    sess.controls[control_key] = pt
                    screen.click(pt[0], pt[1])
                    screen.wait(wait_after)
                    return True

            ans = self._ask_claude_locate(
                rgb, info, claude_desc, purpose=f"locate_{control_key}", escalate=(attempt >= 2)
            )
            if ans:
                status = ans.get("status", "")
                ctrls = ans.get("controls") or {}
                if status == "found" and ctrls:
                    first = next(iter(ctrls.values()))
                    widgets = detect_widgets_yolo(rgb)
                    pt = self._snap_to_yolo((first["x"], first["y"]), widgets, expected_type="button", max_radius=42.0)
                    pt = self._snap_to_ocr(pt, ui_spans, first.get("label", ""), radius=20.0)
                    sess.controls[control_key] = pt
                    screen.click(pt[0], pt[1])
                    screen.wait(wait_after)
                    return True
                elif status == "close_floating":
                    self.clear_floating_obstructions(screen)
                    rgb = screen.screenshot()
                    continue
                elif status == "open_panel":
                    prev_rgb = rgb
                    rgb = self._reveal_panel(screen, info, panel_kind, skip_current=(attempt >= 1))
                    if (
                        info.get("level", 1) < 2
                        and float(np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)))) < 0.6
                    ):
                        rgb = self._reveal_panel(screen, info, panel_kind, skip_current=True)
                        if float(np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)))) < 0.6:
                            self.open_panel(screen, info, panel_kind)
                            rgb = screen.screenshot()
                    continue
                elif status == "scroll":
                    col_x = self._detect_docked_column_x(rgb)
                    sdy = float(ans.get("scroll_dy") or 550.0)
                    screen.scroll(col_x, 500.0, dy=sdy)
                    screen.wait(0.35)
                    invalidate_controls(screen)
                    rgb = screen.screenshot()
                    continue

            if attempt == 0:
                rgb = self._reveal_panel(screen, info, panel_kind)
            elif attempt == 1:
                if info.get("level", 1) >= 2:
                    self.clear_floating_obstructions(screen)
                    self.open_panel(screen, info, panel_kind)
                    rgb = screen.screenshot()
                else:
                    rgb = self._scroll_column_for_panel(screen, info, panel_kind)
            elif attempt == 2:
                rgb = self.scroll_side_column(screen, rgb, dy=600)
        return False

    def _click_workset_tab_if_present(self, screen, info: dict[str, Any], panel_kind: str) -> bool:
        """On Level 1 tabbed TEM skins (e.g. TFS Setup|Search|Tune|Camera on left OR right), click the tab owning panel_kind."""
        if info.get("instrument") != "TEM" or info.get("level", 1) >= 2:
            return False
        rgb = screen.screenshot()
        w = rgb.shape[1]
        tab_spans = run_ocr(rgb, roi=(0, 44, w, 102), min_score=0.30)
        tab_map: dict[str, tuple[float, float]] = {}
        for sp in tab_spans:
            tl = sp.text.strip().lower()
            for name in ("setup", "search", "tune", "alignment", "camera", "stem"):
                if name in tl:
                    tab_map[name] = (sp.cx, sp.cy)
        if len(tab_map) < 2:
            return False
        wanted_order = {
            "beam": ["setup"],
            "gun": ["setup"],
            "camera": ["camera"],
            "mag": ["search", "tune"],
            "stage": ["search"],
            "focus": ["tune", "search"],
            "illum": ["tune", "search", "setup"],
        }.get(panel_kind, ["search", "tune"])
        kw = {
            "beam": [r"valve", r"beam\s*settings"],
            "gun": [r"valve", r"beam\s*settings"],
            "camera": [r"acquire", r"camera\s*view", r"exposure"],
            "mag": [r"magnif", r"\+\s*mag", r"-\s*mag"],
            "stage": [r"stage", r"goniometer"],
            "focus": [r"^defocus$", r"c10\s*\(defocus\)", r"eucentric", r"std\s*focus", r"obj\.?\s*focus"],
            "illum": [r"\bintens", r"c2\s*\(beam", r"spot\s*size", r"\billum", r"condens", r"^probe$"],
        }.get(panel_kind, [panel_kind])
        clicked_any = False
        for tname in wanted_order:
            if tname in tab_map:
                tx, ty = tab_map[tname]
                screen.click(tx, ty)
                screen.wait(0.45)
                invalidate_controls(screen)
                clicked_any = True
                rx0, rx1 = (0, 420) if tx < w * 0.5 else (w - 420, w)
                if find_ocr_matches(run_ocr(screen.screenshot(), roi=(rx0, 92, rx1, 960), min_score=0.35), kw):
                    return True
        return clicked_any

    def _reveal_panel(
        self, screen, info: dict[str, Any], panel_kind: str, *, skip_current: bool = False
    ) -> np.ndarray:
        """Bring panel_kind into view on BOTH Level 1 and Level 2.

        - Level 2: clear obstructing floating panels, then open via View menu.
        - Level 1: switch work-set tab if tabbed TEM skin; scroll docked control columns FIRST
          so we NEVER accidentally toggle an already-open Level 1 panel OFF via View -> ...;
          only open via View menu if the panel is genuinely absent from all docked columns.
        """
        if info.get("level", 1) >= 2:
            self.clear_floating_obstructions(screen)
            self.open_panel(screen, info, panel_kind)
            return screen.screenshot()
        if not skip_current and self._click_workset_tab_if_present(screen, info, panel_kind):
            return self._scroll_column_for_panel(screen, info, panel_kind)
        rgb, found = self._scroll_column_for_panel_ex(screen, info, panel_kind, skip_current=skip_current)
        if found:
            return rgb
        self.open_panel(screen, info, panel_kind)
        return self._scroll_column_for_panel(screen, info, panel_kind)

    # ------------------------------------------------------------------ Readout helpers with panel opening
    def read_mag(self, screen, info: dict[str, Any], *, allow_open: bool = True) -> float | None:
        rgb = screen.screenshot()
        inst = info.get("instrument", "TEM")
        vals = read_all_from_screenshot(rgb, inst)
        if vals["mag"] is not None:
            return vals["mag"]
        if allow_open:
            rgb = self._reveal_panel(screen, info, "mag")
            vals = read_all_from_screenshot(rgb, inst)
            if vals["mag"] is not None:
                return vals["mag"]
        fb = self._ask_claude_readouts(rgb, info, ["mag"])
        return float(fb["mag"]) if fb.get("mag") is not None else None

    def read_beam_nm(self, screen, info: dict[str, Any]) -> float | None:
        rgb = screen.screenshot()
        vals = read_all_from_screenshot(rgb, "TEM")
        if vals["beam_nm"] is not None:
            return vals["beam_nm"]
        fb = self._ask_claude_readouts(rgb, info, ["beam_nm"])
        return float(fb["beam_nm"]) if fb.get("beam_nm") is not None else None

    def read_tem_focus_nm(
        self,
        screen,
        info: dict[str, Any],
        *,
        readout_pt: tuple[float, float] | None = None,
        allow_open: bool = True,
        allow_llm: bool = True,
    ) -> float | None:
        rgb = screen.screenshot()
        if readout_pt is not None:
            v = read_focus_nm_in_region(rgb, readout_pt)
            if v is not None:
                return v
        vals = read_all_from_screenshot(rgb, "TEM")
        if vals["focus_nm"] is not None:
            return vals["focus_nm"]
        if allow_open:
            rgb = self._reveal_panel(screen, info, "focus")
            vals = read_all_from_screenshot(rgb, "TEM")
            if vals["focus_nm"] is not None:
                return vals["focus_nm"]
        if not allow_llm:
            return None
        fb = self._ask_claude_readouts(rgb, info, ["focus_nm"])
        return float(fb["focus_nm"]) if fb.get("focus_nm") is not None else None

    def read_sem_wd_mm(self, screen, info: dict[str, Any]) -> float | None:
        rgb = screen.screenshot()
        vals = read_all_from_screenshot(rgb, "SEM")
        if vals["wd_mm"] is not None:
            return vals["wd_mm"]
        rgb = self._reveal_panel(screen, info, "focus")
        vals = read_all_from_screenshot(rgb, "SEM")
        if vals["wd_mm"] is not None:
            return vals["wd_mm"]
        fb = self._ask_claude_readouts(rgb, info, ["wd_mm"])
        return float(fb["wd_mm"]) if fb.get("wd_mm") is not None else None

    def read_stage_um(
        self,
        screen,
        info: dict[str, Any],
        *,
        readout_pt: tuple[float, float] | None = None,
        allow_open: bool = True,
        allow_llm: bool = True,
    ) -> tuple[float, float] | None:
        inst = info.get("instrument", "TEM")
        rgb = screen.screenshot()
        if inst == "TEM" and readout_pt is not None:
            v = read_stage_um_in_region(rgb, readout_pt)
            if v is not None:
                return v
        vals = read_all_from_screenshot(rgb, inst)
        if vals["stage_um"] is not None:
            return vals["stage_um"]
        # Reveal Stage / Goniometer panel (essential on TEM and Level 1/2 SEM)
        if allow_open:
            rgb = self._reveal_panel(screen, info, "stage")
            vals = read_all_from_screenshot(rgb, inst)
            if vals["stage_um"] is not None:
                return vals["stage_um"]
        if not allow_llm:
            return None
        fb = self._ask_claude_readouts(rgb, info, ["stage_x_um", "stage_y_um"])
        if fb.get("stage_x_um") is not None and fb.get("stage_y_um") is not None:
            return float(fb["stage_x_um"]), float(fb["stage_y_um"])
        return None

    # ------------------------------------------------------------------ Task 2: open_gun_valve
    def open_gun_valve(self, screen, info: dict[str, Any]) -> None:
        rgb = self.prepare_workspace(screen, info)
        inst = info.get("instrument", "TEM")

        # On Level 2, clear obstructing floating panels first so live-canvas darkness check is accurate
        if info.get("level", 1) >= 2:
            self.clear_floating_obstructions(screen)
            rgb = screen.screenshot()

        if inst == "TEM":
            # Wait 2.4s so the GUI's polling loop reflects a freshly closed column valve before we inspect!
            screen.wait(2.4)
            invalidate_controls(screen)
            rgb = screen.screenshot()
            for attempt in range(4):
                crop, _ = self._get_live_crop(screen, info)
                crop_spans = run_ocr(crop, min_score=0.30) if float(np.mean(crop)) < 45.0 else []
                valve_closed_txt = any(
                    ("valve" in s.text.lower() and "closed" in s.text.lower()) for s in crop_spans
                )
                beam_is_dark = float(np.mean(crop)) < 22.0 or valve_closed_txt
                dark_hint = (
                    "OBSERVATION: The live microscope view is currently DARK/BLANK, which strongly indicates the column valve is CLOSED! "
                    "You MUST click the column valve button to open it."
                    if beam_is_dark
                    else "Check whether the column valve button is inactive/closed (click it) or already active/open with bright beam."
                )
                ans = self._ask_claude_locate(
                    rgb,
                    info,
                    (
                        "The TEM column valve toggle button INSIDE the Column / Beam / Gun / Beam Settings / Specimen-Beam control panel "
                        "(labeled e.g. 'Column valve', 'Open/Close' next to 'Column valve', 'Col. Valves Closed', 'Beam Valve'). "
                        "CRITICAL: NEVER click the bottom status bar indicator pill ('Valves' at the very bottom y > 930) — "
                        "that bottom bar pill is a READ-ONLY indicator! If the Column/Beam/Gun control panel is not visible on screen, "
                        "you MUST return status='open_panel'. "
                        f"{dark_hint} "
                        "If ALREADY OPEN (bright beam clearly visible AND control panel button active), set note='already_open', status='found', controls={}. "
                        "If CLOSED and the control panel button is visible, set status='found', controls={'valve': {x, y, label}}."
                    ),
                    purpose="open_gun_valve_tem",
                )
                if ans:
                    st = ans.get("status", "")
                    note = str(ans.get("note", "")).lower()
                    ctrls = ans.get("controls") or {}
                    if st == "found" and not ctrls and "already_open" in note and not beam_is_dark:
                        return
                    if st == "found" and ctrls:
                        first = next(iter(ctrls.values()))
                        # Reject bottom status bar read-only indicator pills (y > 935)
                        if first["y"] > 935:
                            rgb = self._reveal_panel(screen, info, "beam")
                            continue
                        widgets = detect_widgets_yolo(rgb)
                        pt = self._snap_to_yolo((first["x"], first["y"]), widgets, expected_type="button", max_radius=24.0)
                        screen.click(pt[0], pt[1])
                        screen.wait(2.2)
                        # Verify visually that beam appeared (not pitch dark and no 'Column valves closed' text)
                        crop_after, _ = self._get_live_crop(screen, info)
                        closed_after = float(np.mean(crop_after)) < 22.0 or any(
                            ("valve" in s.text.lower() and "closed" in s.text.lower())
                            for s in (run_ocr(crop_after, min_score=0.30) if float(np.mean(crop_after)) < 45.0 else [])
                        )
                        if (not closed_after) or attempt >= 2:
                            return
                        rgb = screen.screenshot()
                        continue
                    if st == "close_floating":
                        self.clear_floating_obstructions(screen)
                        rgb = screen.screenshot()
                        continue
                    if st == "open_panel":
                        rgb = self._reveal_panel(screen, info, "beam")
                        continue
                    if st == "scroll":
                        col_x = self._detect_docked_column_x(rgb)
                        screen.scroll(col_x, 500.0, dy=float(ans.get("scroll_dy") or 550.0))
                        screen.wait(0.35)
                        rgb = screen.screenshot()
                        continue
                rgb = self._reveal_panel(screen, info, "beam")
        else:
            # SEM: Gun valve Open button is inside Gun / Electron Beam / HV / Emission panel (View -> HT / Gun)
            # OR directly clickable as 'Gun' on the bottom status bar!
            for attempt in range(5):
                crop, _ = self._get_live_crop(screen, info)
                sem_dark = float(np.mean(crop)) < 16.0
                dark_note = (
                    "OBSERVATION: The live SEM image is currently DARK/BLACK, meaning the gun/column chamber valve is CLOSED! "
                    "You MUST open it — do NOT say already_open."
                    if sem_dark
                    else "Check whether the gun/column chamber valve is already Open or Closed."
                )
                ans = self._ask_claude_locate(
                    rgb,
                    info,
                    (
                        "The SEM Gun / Column Chamber Valve OPEN button INSIDE the 'Gun', 'Electron Beam', or 'HV / Emission' control panel "
                        "(next to 'Gun valve' or 'Col. Chamber Valve', labeled e.g. 'Gun Valve Open', 'Open', 'GV Open'). "
                        "CRITICAL: NEVER click the bottom status bar indicator ('Gun' / 'EHT' at y > 930) — those are READ-ONLY indicators! "
                        "If the Gun / Electron Beam / HV / Emission control panel is not visible, you MUST return status='open_panel'. "
                        f"{dark_note} "
                        "If ALREADY OPEN (bright live SEM image AND valve says Open), set note='already_open', status='found', controls={}. "
                        "If CLOSED, return status='found', controls={'open': {x, y, label}} pointing to the Valve OPEN button "
                        "(NOT HV 'On'/'EHT On'!)."
                    ),
                    purpose="open_gun_valve_sem",
                )
                if ans:
                    st = ans.get("status", "")
                    note = str(ans.get("note", "")).lower()
                    ctrls = ans.get("controls") or {}
                    if st == "found" and not ctrls and "already_open" in note and not sem_dark:
                        return
                    if st == "found" and ctrls:
                        first = next(iter(ctrls.values()))
                        if first["y"] > 935:
                            rgb = self._reveal_panel(screen, info, "gun")
                            continue
                        widgets = detect_widgets_yolo(rgb)
                        pt = self._snap_to_yolo((first["x"], first["y"]), widgets, expected_type="button", max_radius=24.0)
                        screen.click(pt[0], pt[1])
                        screen.wait(2.0)
                        # Verify live SEM image brightened (or valve says Open)
                        crop_after, _ = self._get_live_crop(screen, info)
                        if float(np.mean(crop_after)) >= 18.0:
                            return
                        rgb = screen.screenshot()
                        spans_after = run_ocr(rgb, min_score=0.35)
                        if any(re.search(r"gun\s*valve.*closed|chamber\s*valve.*closed", s.text, re.I) for s in spans_after):
                            rgb = self._reveal_panel(screen, info, "gun")
                            continue
                        if attempt >= 2:
                            return
                        rgb = self._reveal_panel(screen, info, "gun")
                        continue
                    if st == "close_floating":
                        self.clear_floating_obstructions(screen)
                        rgb = screen.screenshot()
                        continue
                    if st == "open_panel":
                        if info.get("level", 1) >= 2:
                            self.clear_floating_obstructions(screen)
                        self.open_panel(screen, info, "gun")
                        rgb = screen.screenshot()
                        continue
                    if st == "scroll":
                        col_x = self._detect_docked_column_x(rgb)
                        screen.scroll(col_x, 500.0, dy=float(ans.get("scroll_dy") or 550.0))
                        screen.wait(0.35)
                        rgb = screen.screenshot()
                        continue
                rgb = self._reveal_panel(screen, info, "gun")

    # ------------------------------------------------------------------ Task 3: acquire_image
    def acquire_image(self, screen, info: dict[str, Any]) -> None:
        self.prepare_workspace(screen, info)
        inst = info.get("instrument", "TEM")

        ocr_pats = (
            [r"^acquire$", r"^capture$", r"^photo$", r"^grab$"]
            if inst == "SEM"
            else [r"^acquire$", r"^capture$", r"^grab$"]
        )
        desc = (
            "The primary image acquisition button that captures an image into the SEM gallery "
            "(labeled e.g. 'Acquire', 'Photo', 'Capture', 'Grab' — NOT 'Live', NOT 'Freeze', NOT 'Run'). "
            "On SEM there is often an orange 'Acquire' button directly below the live image, or 'PHOTO'/'Capture' in the Scan panel."
            if inst == "SEM"
            else "The TEM camera Acquire/Save/Grab button inside the TEM Camera panel or top toolbar that captures an image into the gallery "
            "(labeled e.g. 'Acquire', 'Grab', 'Save', 'Capture' — NEVER pick STEM Scan Control 'Record', NOT 'Live', NOT 'Run', NOT 'FFT')."
        )
        panel_kind = "scan" if inst == "SEM" else "camera"

        clicked = self.locate_and_click(
            screen,
            info,
            "acquire",
            ocr_pats,
            desc,
            panel_kind,
            wait_after=0.5,
            use_cache=False,
        )
        if not clicked:
            self._reveal_panel(screen, info, panel_kind)
            self.locate_and_click(
                screen,
                info,
                "acquire",
                ocr_pats,
                desc,
                panel_kind,
                wait_after=0.5,
                use_cache=False,
            )

        # Wait longer for high-mag TEM frames (>= 150 kx can take 10-12s to compute)
        wait_s = 5.5
        if inst == "TEM":
            cur_mag = self.read_mag(screen, info) or 40000.0
            wait_s = 12.0 if cur_mag >= 140_000.0 else 8.0
        screen.wait(wait_s)
        screen.key("Escape")
        screen.wait(0.4)

    # ------------------------------------------------------------------ Task 4: find_feature
    def _sem_move_stage_mm(self, screen, info: dict[str, Any], x_mm: float, y_mm: float) -> bool:
        ok = self._fill_and_submit(
            screen,
            info,
            "sem_stage",
            {"x_in": f"{x_mm:.5f}", "y_in": f"{y_mm:.5f}"},
            "go",
            (
                "In the SEM Stage / Stage Navigator panel, locate: "
                "'x_in' (the X stage mm input box), 'y_in' (the Y stage mm input box), and 'go' (the Go / Move / Set button to move the stage). "
                "Do NOT pick Z, T, or R boxes. If Stage panel is missing, return status='open_panel'."
            ),
            "stage",
            wait_after=2.2,
        )
        return ok

    def _tem_move_stage_um(
        self, screen, info: dict[str, Any], target_x_um: float, target_y_um: float, *, max_iters: int = 38
    ) -> bool:
        # First try direct X/Y input fields in Goniometer / Stage panel (unless already known to be arrow-only)
        sess = get_session(screen)
        pts = (
            {}
            if sess.no_stage_inputs
            else self._locate_group(
                screen,
                info,
                "tem_stage_in",
                ["x_in", "y_in", "go"],
                (
                    "In the TEM Stage / Goniometer panel, locate: "
                    "'x_in' (X position input field in µm), 'y_in' (Y position input field in µm), and 'go' (Go / Move / Set button). "
                    "If this skin only has directional arrows (no X/Y text inputs), return status='not_found'. "
                    "If Stage/Goniometer panel is closed, return status='open_panel'."
                ),
                "stage",
                max_rounds=2,
            )
        )
        if not pts:
            sess.no_stage_inputs = True
        if pts and all(k in pts for k in ("x_in", "y_in", "go")):
            # Guard against x_in and y_in collapsing to the exact same YOLO box
            if math.hypot(pts["x_in"][0] - pts["y_in"][0], pts["x_in"][1] - pts["y_in"][1]) < 8.0:
                rgb_now = screen.screenshot()
                tf_row = sorted(
                    [
                        w
                        for w in detect_widgets_yolo(rgb_now, conf=0.20)
                        if w["type"] == "text_field" and abs(w["cy"] - pts["x_in"][1]) <= 18.0
                    ],
                    key=lambda w: w["cx"],
                )
                if len(tf_row) >= 2:
                    pts["x_in"] = (tf_row[0]["cx"], tf_row[0]["cy"])
                    pts["y_in"] = (tf_row[1]["cx"], tf_row[1]["cy"])
            p_before = self.read_stage_um(screen, info, allow_open=False, allow_llm=False)
            self._type_into_field(screen, pts["x_in"], f"{target_x_um:.3f}")
            self._type_into_field(screen, pts["y_in"], f"{target_y_um:.3f}")
            screen.click(pts["go"][0], pts["go"][1])
            screen.wait(1.2)
            p_after = self.read_stage_um(screen, info, allow_open=False, allow_llm=False)
            if p_before is None or p_after is None or math.hypot(p_after[0] - target_x_um, p_after[1] - target_y_um) < 0.20:
                return True
            # If X/Y text inputs failed to reach target, fall through to arrow pad!

        # Fallback: directional arrow buttons in Stage / Goniometer panel (symmetric pad geometry + local crop OCR!)
        arrows_desc = (
            "In the TEM Stage / Goniometer / CompuStage panel (which shows X/Y position in µm or nm), locate the four outer X/Y stage movement arrow buttons "
            "(the cross/diamond of 4 arrows near the top of the Stage panel — CRITICAL: NEVER pick 'Beam shift' / 'Direct Alignments' / 'Apertures' / 'Stigmator' arrow pads, "
            "do NOT pick the center home/neutral dot button, and do NOT pick Z or Tilt arrows!): "
            "'left' (◀), 'right' (▶), 'up' (▲), 'down' (▼), and optionally 'readout' (center of the X/Y position readout text right above the arrows). "
            "If the Stage / Goniometer panel is not visible on screen, return status='open_panel'."
        )
        pos = self.read_stage_um(screen, info)
        if pos is None:
            return False
        cx, cy = pos

        x_pos_key, x_neg_key, x_step = "right", "left", 0.1
        y_pos_key, y_neg_key, y_step = "up", "down", 0.1
        arrows: dict[str, tuple[float, float]] = {}
        sr_pt: tuple[float, float] | None = None

        def _fix_arrow_pad_symmetry(a: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
            # Enforce exact cross symmetry around (cx_pad, cy_pad) so left/right never snap onto the center home dot!
            out = dict(a)
            cx_pad = 0.5 * (out["up"][0] + out["down"][0])
            cy_pad = 0.5 * (out["left"][1] + out["right"][1])
            dx_l = cx_pad - out["left"][0]
            dx_r = out["right"][0] - cx_pad
            if dx_l < 12.0 and dx_r >= 14.0:
                out["left"] = (cx_pad - dx_r, cy_pad)
            elif dx_r < 12.0 and dx_l >= 14.0:
                out["right"] = (cx_pad + dx_l, cy_pad)
            dy_u = cy_pad - out["up"][1]
            dy_d = out["down"][1] - cy_pad
            if dy_u < 12.0 and dy_d >= 14.0:
                out["up"] = (cx_pad, cy_pad - dy_d)
            elif dy_d < 12.0 and dy_u >= 14.0:
                out["down"] = (cx_pad, cy_pad + dy_u)
            return out

        for cal_try in range(2):
            arrows = self._locate_group(screen, info, "tem_stage_arrows", ["left", "right", "up", "down"], arrows_desc, "stage", max_rounds=3)
            if not arrows:
                return False
            arrows = _fix_arrow_pad_symmetry(arrows)
            sr_pt = arrows.get("readout") or (0.5 * (arrows["up"][0] + arrows["down"][0]), arrows["up"][1] - 26.0)
            x_moved = False
            if abs(target_x_um - cx) >= 0.08:
                screen.click(arrows["right"][0], arrows["right"][1])
                screen.wait(0.6)
                p1 = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False)
                if p1 is not None and abs(p1[0] - cx) > 0.01:
                    if p1[0] < cx:
                        x_pos_key, x_neg_key = "left", "right"
                    x_step = abs(p1[0] - cx)
                    cx, cy = p1
                    x_moved = True
                else:
                    screen.click(arrows["left"][0], arrows["left"][1])
                    screen.wait(0.6)
                    p1b = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False)
                    if p1b is not None and abs(p1b[0] - cx) > 0.01:
                        if p1b[0] > cx:
                            x_pos_key, x_neg_key = "left", "right"
                        x_step = abs(p1b[0] - cx)
                        cx, cy = p1b
                        x_moved = True
            else:
                x_moved = True

            if x_moved or cal_try == 1:
                break
            # Clicking both right & left didn't move stage -> wrong arrow pad (e.g. Beam shift / Apertures); reveal Stage & retry!
            invalidate_controls(screen)
            self._reveal_panel(screen, info, "stage")

        # Calibrate Y arrow direction & step with 1 click on 'up' (fallback 'down')
        if abs(target_y_um - cy) >= 0.08:
            screen.click(arrows["up"][0], arrows["up"][1])
            screen.wait(0.6)
            p2 = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False)
            if p2 is not None and abs(p2[1] - cy) > 0.01:
                if p2[1] < cy:
                    y_pos_key, y_neg_key = "down", "up"
                y_step = abs(p2[1] - cy)
                cx, cy = p2
            else:
                screen.click(arrows["down"][0], arrows["down"][1])
                screen.wait(0.6)
                p2b = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False)
                if p2b is not None and abs(p2b[1] - cy) > 0.01:
                    if p2b[1] > cy:
                        y_pos_key, y_neg_key = "down", "up"
                    y_step = abs(p2b[1] - cy)
                    cx, cy = p2b

        # Closed-loop gentle stepping with live sign self-correction & fast local crop OCR
        stalls = 0
        for _ in range(max_iters):
            dx, dy = target_x_um - cx, target_y_um - cy
            if abs(dx) < 0.09 and abs(dy) < 0.09:
                return True
            moved_x = False
            moved_y = False
            nx, ny = 0, 0
            max_burst = 10 if max(abs(dx), abs(dy)) > 0.45 else 4
            if abs(dx) >= 0.09:
                moved_x = True
                k = x_pos_key if dx > 0 else x_neg_key
                nx = max(1, min(max_burst, int(round(abs(dx) / max(x_step, 0.015)))))
                for _ in range(nx):
                    screen.click(arrows[k][0], arrows[k][1])
                    screen.wait(0.10)
            if abs(dy) >= 0.09:
                moved_y = True
                k = y_pos_key if dy > 0 else y_neg_key
                ny = max(1, min(max_burst, int(round(abs(dy) / max(y_step, 0.015)))))
                for _ in range(ny):
                    screen.click(arrows[k][0], arrows[k][1])
                    screen.wait(0.10)
            screen.wait(0.75)
            p_now = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False, allow_llm=False)
            if p_now is None:
                p_now = self.read_stage_um(screen, info, readout_pt=sr_pt, allow_open=False, allow_llm=True)
            if p_now is None or (abs(p_now[0] - cx) < 1e-4 and abs(p_now[1] - cy) < 1e-4):
                stalls += 1
                if stalls >= 2:
                    break
                continue
            stalls = 0
            if moved_x and ((dx > 0 and p_now[0] < cx - 0.01) or (dx < 0 and p_now[0] > cx + 0.01)):
                x_pos_key, x_neg_key = x_neg_key, x_pos_key
            if moved_y and ((dy > 0 and p_now[1] < cy - 0.01) or (dy < 0 and p_now[1] > cy + 0.01)):
                y_pos_key, y_neg_key = y_neg_key, y_pos_key
            if moved_x and abs(p_now[0] - cx) > 0.01 and nx > 0:
                x_step = max(0.01, min(0.5, abs(p_now[0] - cx) / nx))
            if moved_y and abs(p_now[1] - cy) > 0.01 and ny > 0:
                y_step = max(0.01, min(0.5, abs(p_now[1] - cy) / ny))
            cx, cy = p_now
        return True

    def find_feature(self, screen, info: dict[str, Any]) -> None:
        self.prepare_workspace(screen, info)
        inst = info.get("instrument", "TEM")

        # Clear floating panels at Level 2 so live view is completely unobstructed for particle detection
        if info.get("level", 1) >= 2:
            self.clear_floating_obstructions(screen)

        if inst == "SEM":
            def find_tin_balls(c_rgb: np.ndarray):
                return detect_sem_particles(c_rgb)

            def center_and_frame_largest(c_rgb: np.ndarray, feats: list) -> None:
                # Pick the largest prominent tin ball and center it on an exact 0.001 mm gridpoint,
                # then ensure magnification >= 10,000x so the centered particle cleanly fills the center FOV.
                largest = max(feats, key=lambda f: f.radius)
                ch, cw = c_rgb.shape[:2]
                dx_frac = (largest.cx - 0.5 * cw) / max(1.0, float(cw))
                dy_frac = (largest.cy - 0.5 * ch) / max(1.0, float(ch))
                vals = read_all_from_screenshot(screen.screenshot(), "SEM")
                cur_mag = vals["mag"] or 5000.0
                hfw_um = vals["hfw_um"] or (200.68 * 5000.0 / cur_mag)
                if math.hypot(dx_frac, dy_frac) > 0.08:
                    pos = self.read_stage_um(screen, info)
                    if pos is not None:
                        tx_mm = round((pos[0] + dx_frac * hfw_um) / 1e3, 3)
                        ty_mm = round((pos[1] - dy_frac * hfw_um * (ch / max(1.0, float(cw)))) / 1e3, 3)
                        self._sem_move_stage_mm(screen, info, tx_mm, ty_mm)
                # Ensure mag >= 10,000x so the centered tin ball is well-resolved at the center of the field
                if cur_mag < 9500.0:
                    self._sem_set_mag(screen, info, 10000.0)

            crop, _ = self._get_live_crop(screen, info)
            feats = find_tin_balls(crop)
            if len(feats) >= 2 or (len(feats) == 1 and feats[0].radius >= 7.0 and feats[0].contrast >= 50.0):
                center_and_frame_largest(crop, feats)
                return

            # Spiral stage search if field of view is blank carbon
            pos = self.read_stage_um(screen, info)
            if pos is None:
                return
            x0_mm, y0_mm = pos[0] / 1e3, pos[1] / 1e3
            vals = read_all_from_screenshot(screen.screenshot(), "SEM")
            hfw_mm = (vals["hfw_um"] or 200.0) / 1e3
            step_mm = round(max(0.05, 0.75 * hfw_mm), 3)
            spiral = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (2, 0)]
            for sx, sy in spiral:
                self._sem_move_stage_mm(screen, info, round(x0_mm + sx * step_mm, 3), round(y0_mm + sy * step_mm, 3))
                if info.get("level", 1) >= 2:
                    self.clear_floating_obstructions(screen)
                crop, _ = self._get_live_crop(screen, info)
                feats = find_tin_balls(crop)
                if len(feats) >= 2 or (len(feats) == 1 and feats[0].radius >= 7.0 and feats[0].contrast >= 50.0):
                    center_and_frame_largest(crop, feats)
                    return
        else:
            # TEM: inspect live view (and bottom status 'under centre ...' if visible)
            rgb = screen.screenshot()
            spans = run_ocr(rgb, min_score=0.35)
            # Check if TEM live view already shows a particle (either visual detection or specimen HUD)
            if any("under centre particle" in s.text.lower() or "under center particle" in s.text.lower() for s in spans):
                return
            crop, _ = self._get_live_crop(screen, info)
            if not is_tem_phosphor_screen(crop) and len(detect_tem_particles(crop)) >= 1:
                return

            # Spiral search on TEM goniometer in 0.5 µm steps until a nanoparticle enters the field of view
            pos = self.read_stage_um(screen, info)
            if pos is None:
                return
            x0_um, y0_um = pos
            step_um = 0.5
            spiral = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
            for sx, sy in spiral:
                self._tem_move_stage_um(
                    screen, info, round(x0_um + sx * step_um, 3), round(y0_um + sy * step_um, 3), max_iters=10
                )
                rgb = screen.screenshot()
                spans = run_ocr(rgb, min_score=0.35)
                if any("under centre particle" in s.text.lower() or "under center particle" in s.text.lower() for s in spans):
                    return
                crop, _ = self._get_live_crop(screen, info)
                if not is_tem_phosphor_screen(crop) and len(detect_tem_particles(crop)) >= 1:
                    return

    # ------------------------------------------------------------------ Task 5: change_magnification
    def _tem_set_mag(self, screen, info: dict[str, Any], target_mag: float, tol_frac: float = 0.02) -> None:
        self.prepare_workspace(screen, info)
        cur = self.read_mag(screen, info)
        if cur is None:
            return
        if abs(cur / target_mag - 1.0) <= tol_frac:
            return

        mag_desc = (
            "In the TEM Magnification panel (which also has mode buttons like 'LM / Mi / SA / Mh' or 'Low Mag / High Mag' — "
            "CRITICAL: NEVER pick the STEM 'Scan Control' -> 'Mag' [-] [+] buttons!), locate: "
            "'mag_up' (increase TEM magnification button: '+ Mag', 'Mag +', '▲', '>'), "
            "'mag_dn' (decrease TEM magnification button: '- Mag', 'Mag -', '▼', '<'), "
            "and optionally 'mh' (the 'Mh' or 'High Mag' mode button if shown) and 'sa' (the 'SA' button if shown). "
            "If the TEM Magnification panel is not visible (only STEM Scan Control is shown), return status='open_panel'."
        )
        pts = self._locate_group(screen, info, "tem_mag", ["mag_up", "mag_dn"], mag_desc, "mag")
        if not pts:
            return

        # Step closed-loop toward target_mag without ever scrolling away mid-loop (allow_open=False)
        up_k, dn_k = "mag_up", "mag_dn"
        mh_clicked = False
        relocated = False
        stalls = 0
        for step_i in range(36):
            cur = self.read_mag(screen, info, allow_open=False)
            if cur is None:
                break
            err = abs(math.log(cur / target_mag))
            if err <= math.log(1.0 + max(tol_frac, 0.02)):
                return
            n_est = max(1, int(round(abs(math.log(target_mag / cur)) / math.log(1.27))))
            want_up = cur < target_mag
            key = up_k if want_up else dn_k
            # Step 1 click at a time whenever within ~3x of target so we can never overshoot past tolerance
            n_clicks = 1 if (n_est <= 4 or step_i == 0) else min(2, n_est - 2)
            for _ in range(n_clicks):
                screen.click(pts[key][0], pts[key][1])
                screen.wait(0.28)
            screen.wait(0.55)
            nxt = self.read_mag(screen, info, allow_open=False)
            if nxt is None:
                break
            # Guard against impossible >2.5x jump in the WRONG direction (e.g. bright beam washed out HUD -> stray OCR)
            if (want_up and nxt < cur / 2.5) or ((not want_up) and nxt > cur * 2.5):
                fb = self._ask_claude_readouts(screen.screenshot(), info, ["mag"])
                if fb.get("mag") is not None:
                    nxt = float(fb["mag"])
                else:
                    break
            # Polarity self-correction on first step if button moved cleanly in opposite direction
            if step_i == 0 and ((want_up and nxt < cur * 0.92) or ((not want_up) and nxt > cur * 1.08)):
                up_k, dn_k = dn_k, up_k
                continue
            new_err = abs(math.log(nxt / target_mag))
            if new_err > err + 0.015:
                rev = dn_k if key == up_k else up_k
                screen.click(pts[rev][0], pts[rev][1])
                screen.wait(0.40)
                return
            if abs(nxt - cur) < 1e-6:
                stalls += 1
                if stalls < 2:
                    screen.wait(0.6)
                    continue
                stalls = 0
                # If capped at SA/Mh boundary (e.g. 190 kx -> 320 kx), click Mh / High Mag preset button!
                if cur < target_mag and cur >= 150_000.0 and not mh_clicked:
                    mh_clicked = True
                    if "mh" in pts:
                        screen.click(pts["mh"][0], pts["mh"][1])
                        screen.wait(0.75)
                        continue
                    clicked_mh = self.locate_and_click(
                        screen,
                        info,
                        "tem_mag_mh",
                        [r"^mh$", r"high\s*mag"],
                        "In the TEM Magnification panel, click the 'Mh' or 'High Mag' mode button to unlock >190 kx magnifications.",
                        "mag",
                        wait_after=0.75,
                        use_cache=False,
                    )
                    if clicked_mh:
                        continue
                # If first click produced zero change (e.g. accidentally clicked STEM Scan Control Mag), reveal TEM Mag & retry!
                if not relocated:
                    relocated = True
                    invalidate_controls(screen)
                    self._reveal_panel(screen, info, "mag")
                    pts = self._locate_group(screen, info, "tem_mag", ["mag_up", "mag_dn"], mag_desc, "mag")
                    if pts:
                        continue
                break
            stalls = 0

    def _sem_set_mag(self, screen, info: dict[str, Any], target_mag: float) -> None:
        self.prepare_workspace(screen, info)
        target_int = max(20, int(round(target_mag)))
        ok = self._fill_and_submit(
            screen,
            info,
            "sem_mag_set",
            {"mag_in": str(target_int)},
            "set",
            (
                "In the SEM Magnification / Scanning: Mag panel, locate: "
                "'mag_in' (the text input box labeled 'Mag' where you type a magnification number) and "
                "'set' (the adjacent 'Set' or 'OK' button). "
                "Do NOT pick Angle/Scan Rotation box. If Magnification panel is closed, return status='open_panel'."
            ),
            "mag",
            wait_after=1.4,
        )
        if ok:
            new_mag = self.read_mag(screen, info)
            if new_mag is not None and abs(new_mag / target_int - 1.0) < 0.08:
                return
        # Fallback: step buttons (prefer always-visible toolbar 'Mag+' / 'Mag-' right next to live SEM canvas!)
        step_desc = (
            "Locate the SEM magnification step buttons 'mag_up' ('Mag+' / 'Mag x2' / '+') and 'mag_dn' ('Mag-' / 'Mag /2' / '-') — "
            "check the top/side toolbar directly next to the live SEM image FIRST, or the Magnification panel."
        )
        pts = self._locate_group(screen, info, "sem_mag_step", ["mag_up", "mag_dn"], step_desc, "mag")
        if not pts:
            return
        relocated = False
        for _ in range(15):
            cur = self.read_mag(screen, info)
            if cur is None:
                return
            err = abs(math.log(cur / target_int))
            if err < math.log(1.18):
                return
            k = "mag_up" if cur < target_int else "mag_dn"
            screen.click(pts[k][0], pts[k][1])
            screen.wait(0.9)
            nxt = self.read_mag(screen, info)
            if nxt is None:
                return
            if abs(nxt - cur) < 1e-6:
                if not relocated:
                    relocated = True
                    invalidate_controls(screen)
                    pts = self._locate_group(screen, info, "sem_mag_step", ["mag_up", "mag_dn"], step_desc, "mag")
                    if pts:
                        continue
                return
            if abs(math.log(nxt / target_int)) > err + 0.02:
                # Overshot (e.g. Mag x2 jumped from 4x to 8x when target was 5x): step back once and stop!
                rev = "mag_dn" if k == "mag_up" else "mag_up"
                screen.click(pts[rev][0], pts[rev][1])
                screen.wait(0.8)
                return

    def change_magnification(self, screen, info: dict[str, Any], factor: float) -> None:
        self.prepare_workspace(screen, info)
        cur = self.read_mag(screen, info)
        if cur is None:
            return
        target = cur * float(factor)
        if info.get("instrument") == "TEM":
            self._tem_set_mag(screen, info, target, tol_frac=0.14)
        else:
            self._sem_set_mag(screen, info, target)

    # ------------------------------------------------------------------ Task 6: change_beam_diameter (TEM only)
    def change_beam_diameter(self, screen, info: dict[str, Any], factor: float) -> None:
        if info.get("instrument") != "TEM":
            return
        self.prepare_workspace(screen, info)
        before_nm = self.read_beam_nm(screen, info)

        # Open-loop fallback when high-mag bright beam washes out the white HUD '... beam' text!
        if before_nm is None:
            for ol_try in range(2):
                pts = self._locate_group(
                    screen,
                    info,
                    "tem_beam",
                    ["btn_a", "btn_b"],
                    (
                        "In the TEM Probe / Illumination / Intensity / Brightness panel (opened via View -> Intensity / Spot size), "
                        "find the row labeled 'C2 (beam size)', 'Intensity', 'Brightness', or 'Illumination' "
                        "(CRITICAL: do NOT pick the 'Spot' row and do NOT pick display 'Main image -> Brightness'!). "
                        "Locate its two adjustment buttons: 'btn_a' ('+' / '+ Illum.' / '▲' / '>') and 'btn_b' ('-' / '- Illum.' / '▼' / '<'). "
                        "If this panel is not visible, return status='open_panel'."
                    ),
                    "illum",
                )
                if not pts:
                    return
                c0, _ = self._get_live_crop(screen, info)
                area0 = float(np.mean(c0 > 70))
                mean0 = float(np.mean(c0))
                screen.click(pts["btn_a"][0], pts["btn_a"][1])
                screen.wait(0.60)
                c1, _ = self._get_live_crop(screen, info)
                area1 = float(np.mean(c1 > 70))
                mean1 = float(np.mean(c1))
                # If clicking btn_a produced zero visual change on live view, retry once after revealing illum panel!
                if abs(area1 - area0) < 0.004 and abs(mean1 - mean0) < 0.8 and ol_try == 0:
                    invalidate_controls(screen)
                    self._reveal_panel(screen, info, "illum", skip_current=True)
                    continue
                if abs(area1 - area0) >= 0.015:
                    inc_k, dec_k = ("btn_a", "btn_b") if area1 > area0 else ("btn_b", "btn_a")
                elif abs(mean1 - mean0) >= 2.0:
                    # Verified empirically on TEM twins: expanding beam increases illuminated fraction & mean intensity
                    inc_k, dec_k = ("btn_a", "btn_b") if mean1 > mean0 else ("btn_b", "btn_a")
                else:
                    # Default TEM convention: '+' / '>' (btn_a) expands beam, '-' / '<' (btn_b) shrinks beam
                    inc_k, dec_k = "btn_a", "btn_b"
                want_k = inc_k if float(factor) > 1.0 else dec_k
                n_steps = max(1, int(round(abs(math.log(float(factor))) / math.log(1.28))))
                rem = (n_steps - 1) if want_k == "btn_a" else (n_steps + 1)
                for _ in range(max(0, rem)):
                    screen.click(pts[want_k][0], pts[want_k][1])
                    screen.wait(0.45)
                return
            return

        target_nm = before_nm * float(factor)
        step_log = math.log(1.28)

        # Self-calibrating sign check with occlusion / closed-panel recovery
        for retry in range(3):
            pts = self._locate_group(
                screen,
                info,
                "tem_beam",
                ["btn_a", "btn_b"],
                (
                    "In the TEM Probe / Illumination / Intensity / Brightness panel (opened via View -> Intensity / Spot size), "
                    "find the row labeled 'C2 (beam size)', 'Intensity', 'Brightness', or 'Beam size' "
                    "(CRITICAL: do NOT pick the 'Spot' row and do NOT pick display 'Main image -> Brightness' — "
                    "pick the condenser C2 / beam size / brightness / intensity row!). "
                    "Locate its two adjustment buttons: 'btn_a' ('+' / '▲' / '>') and 'btn_b' ('-' / '▼' / '<'). "
                    "If this Probe/Illumination/Intensity panel is not visible or covered, return status='open_panel'."
                ),
                "illum",
            )
            if not pts:
                return

            screen.click(pts["btn_a"][0], pts["btn_a"][1])
            screen.wait(0.6)
            after1 = self.read_beam_nm(screen, info)
            if after1 is not None and abs(after1 - before_nm) >= 1.0:
                inc_key = "btn_a" if after1 > before_nm else "btn_b"
                dec_key = "btn_b" if inc_key == "btn_a" else "btn_a"
                step_log = max(0.10, min(0.40, abs(math.log(after1 / before_nm))))
                break

            screen.click(pts["btn_b"][0], pts["btn_b"][1])
            screen.wait(0.6)
            after1 = self.read_beam_nm(screen, info)
            if after1 is not None and abs(after1 - before_nm) >= 1.0:
                inc_key = "btn_b" if after1 > before_nm else "btn_a"
                dec_key = "btn_a" if inc_key == "btn_b" else "btn_b"
                step_log = max(0.10, min(0.40, abs(math.log(after1 / before_nm))))
                break

            # Both clicks produced no change -> panel was likely wrong/occluded/scrolled; reveal & retry!
            invalidate_controls(screen)
            prev_img = screen.screenshot()
            rgb_after = self._reveal_panel(screen, info, "illum")
            if float(np.mean(np.abs(rgb_after.astype(np.float32) - prev_img.astype(np.float32)))) < 0.8:
                self.scroll_side_column(screen, rgb_after, dy=550)
            if retry == 2:
                return

        cur = after1
        for _ in range(18):
            if abs(math.log(cur / target_nm)) < math.log(1.18):
                return
            k = inc_key if cur < target_nm else dec_key
            screen.click(pts[k][0], pts[k][1])
            screen.wait(0.45)
            nxt = self.read_beam_nm(screen, info)
            if nxt is None:
                # Shrinking the beam brightens it and can wash out the white HUD text mid-loop:
                # continue open-loop for the remaining calibrated steps instead of stopping early!
                est_after = cur * math.exp(step_log if k == inc_key else -step_log)
                rem_clicks = max(0, min(6, int(round(abs(math.log(target_nm / est_after)) / max(step_log, 0.10)))))
                for _ in range(rem_clicks):
                    screen.click(pts[k][0], pts[k][1])
                    screen.wait(0.45)
                return
            if abs(math.log(nxt / target_nm)) > abs(math.log(cur / target_nm)) + 0.02:
                # Overshot: step back once and stop
                rev = dec_key if k == inc_key else inc_key
                screen.click(pts[rev][0], pts[rev][1])
                screen.wait(0.4)
                return
            if abs(nxt - cur) < 1e-3:
                break
            step_log = max(0.10, min(0.40, abs(math.log(nxt / cur))))
            cur = nxt

    # ------------------------------------------------------------------ Task 7: maximize_focus
    def _sem_set_wd_mm(self, screen, info: dict[str, Any], target_wd_mm: float, wait_after: float = 2.0) -> bool:
        return self._fill_and_submit(
            screen,
            info,
            "sem_wd",
            {"wd_in": f"{target_wd_mm:.5f}"},
            "set",
            (
                "In the SEM Focus / Stigmator / WD & Focus panel, locate: "
                "'wd_in' (the WD numeric input field in mm, e.g. placeholder 'mm' or 'WD mm') and "
                "'set' (the adjacent 'Set' or 'OK' button). "
                "If Focus/WD panel is closed, return status='open_panel'."
            ),
            "focus",
            wait_after=wait_after,
        )

    def _tem_get_focus_controls(self, screen, info: dict[str, Any]) -> dict[str, tuple[float, float]]:
        return self._locate_group(
            screen,
            info,
            "tem_focus",
            ["f_up", "f_dn"],
            (
                "In the TEM Objective Focus / OBJ FOCUS / Defocus panel (which shows a numeric defocus readout like '0 nm' or '+2000 nm' and Fine/Coarse step buttons), locate: "
                "'f_up' (focus increase button: '+ Focus', '▲', '>', or '+'), "
                "'f_dn' (focus decrease button: '- Focus', '▼', '<', or '-'), "
                "'readout' (center of the numeric defocus text like '0 nm' or '+2.00 µm' inside the Focus panel), "
                "and if present: 'coarse' ('Coarse'/'COARSE' step button) and 'fine' ('Fine'/'FINE' step button). "
                "CRITICAL: NEVER pick the STEM 'Scan Control' -> 'Focus' / 'Fast' scan buttons! "
                "If the Objective Focus / Defocus panel is not visible, return status='open_panel'."
            ),
            "focus",
        )

    def _tem_shift_defocus_nm(self, screen, info: dict[str, Any], delta_nm: float) -> None:
        self.prepare_workspace(screen, info)
        for attempt in range(2):
            pts = self._tem_get_focus_controls(screen, info)
            if pts:
                r_pt = pts.get("readout") or (
                    0.5 * (pts["f_up"][0] + pts["f_dn"][0]),
                    0.5 * (pts["f_up"][1] + pts["f_dn"][1]),
                )
                cur = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
                if cur is not None:
                    self._tem_set_focus_nm(screen, info, cur + delta_nm, pts=pts)
                    return
            if attempt == 0:
                invalidate_controls(screen)
                self._reveal_panel(screen, info, "focus")

    def _tem_set_focus_nm(
        self, screen, info: dict[str, Any], target_nm: float, *, pts: dict[str, tuple[float, float]] | None = None
    ) -> None:
        if pts is None:
            pts = self._tem_get_focus_controls(screen, info)
        if not pts:
            return
        r_pt = pts.get("readout")
        cur = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
        if cur is None:
            return
        if abs(target_nm - cur) < 40.0:
            return

        # Select Coarse if large jump (>350 nm) and Coarse button is available
        if abs(target_nm - cur) > 350.0 and "coarse" in pts:
            screen.click(pts["coarse"][0], pts["coarse"][1])
            screen.wait(0.22)

        # Calibrate direction and step size with a single click
        screen.click(pts["f_up"][0], pts["f_up"][1])
        screen.wait(0.32)
        nxt = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
        if nxt is None:
            return
        step = nxt - cur
        if abs(step) < 1.0:
            screen.click(pts["f_dn"][0], pts["f_dn"][1])
            screen.wait(0.32)
            nxt2 = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
            if nxt2 is None or abs(nxt2 - nxt) < 1.0:
                return
            inc_key, dec_key = ("f_dn", "f_up") if (nxt2 > nxt) else ("f_up", "f_dn")
            step_size = abs(nxt2 - nxt)
            cur = nxt2
        else:
            inc_key, dec_key = ("f_up", "f_dn") if (step > 0) else ("f_dn", "f_up")
            step_size = abs(step)
            cur = nxt

        # Coarse approach (bounded iterations)
        for _ in range(18):
            rem = target_nm - cur
            if abs(rem) <= max(45.0, 0.55 * step_size):
                break
            k = inc_key if rem > 0 else dec_key
            n_burst = max(1, min(12, int(abs(rem) / max(step_size, 5.0))))
            for _ in range(n_burst):
                screen.click(pts[k][0], pts[k][1])
                screen.wait(0.09)
            screen.wait(0.30)
            new_cur = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
            if new_cur is None or abs(new_cur - cur) < 1e-3:
                break
            step_size = abs(new_cur - cur) / max(1, n_burst)
            cur = new_cur

        # Fine polish if still > 65 nm off and Fine button exists
        if abs(target_nm - cur) > 65.0 and "fine" in pts:
            screen.click(pts["fine"][0], pts["fine"][1])
            screen.wait(0.22)
            for _ in range(15):
                rem = target_nm - cur
                if abs(rem) <= 45.0:
                    break
                k = inc_key if rem > 0 else dec_key
                n_fine = max(1, min(5, int(abs(rem) / 25.0)))
                for _ in range(n_fine):
                    screen.click(pts[k][0], pts[k][1])
                    screen.wait(0.09)
                screen.wait(0.25)
                new_cur = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
                if new_cur is None or abs(new_cur - cur) < 1e-3:
                    break
                cur = new_cur

    def _move_floating_panel_off_canvas(self, screen, info: dict[str, Any], anchor_pt: tuple[float, float]) -> bool:
        """If a Level 2 floating panel sits over the live canvas, drag its title bar cleanly to the side margin."""
        if info.get("level", 1) < 2:
            return False
        rgb = screen.screenshot()
        canvas = detect_live_canvas(rgb, instrument=info.get("instrument"))
        if canvas is None:
            return False
        cx0, cy0, cx1, cy1 = canvas
        ax, ay = anchor_pt
        # Check if control anchor lies inside (or within 40px of) the live canvas
        if not (cx0 - 40 <= ax <= cx1 + 40 and cy0 - 20 <= ay <= cy1 + 20):
            return False
        # Find the draggable floating title bar above anchor_pt via:
        # 1) YOLO title_bar, 2) YOLO small square close ('x') button (grab 90px left of it), 3) OCR Focus/WD header
        widgets = detect_widgets_yolo(rgb, conf=0.20)
        grab_pt: tuple[float, float] | None = None
        tbars = [
            w
            for w in widgets
            if w["type"] == "title_bar"
            and w["cy"] > 45
            and (ay - 260) <= w["cy"] <= (ay + 10)
            and abs(w["cx"] - ax) <= 220
        ]
        if tbars:
            tbars.sort(key=lambda w: abs(w["cx"] - ax) + abs(ay - w["cy"]))
            tb = tbars[0]
            grab_pt = (tb["bbox"][0] + min(80.0, 0.35 * (tb["bbox"][2] - tb["bbox"][0])), tb["cy"])
        else:
            xbtns = [
                w
                for w in widgets
                if w["type"] == "button"
                and w["cy"] > 45
                and (w["bbox"][2] - w["bbox"][0]) <= 28
                and (w["bbox"][3] - w["bbox"][1]) <= 28
                and (ay - 260) <= w["cy"] <= (ay - 10)
                and (ax - 60) <= w["cx"] <= (ax + 260)
            ]
            if xbtns:
                xbtns.sort(key=lambda w: abs(ay - w["cy"]) + abs(w["cx"] - ax))
                xb = xbtns[0]
                grab_pt = (max(20.0, xb["cx"] - 100.0), xb["cy"])
            else:
                roi = (
                    int(max(0, ax - 240)),
                    int(max(45, ay - 260)),
                    int(min(rgb.shape[1], ax + 240)),
                    int(max(50, ay - 10)),
                )
                hdrs = find_ocr_matches(run_ocr(rgb, roi=roi, min_score=0.30), [r"focus", r"stigm", r"defocus", r"\bwd\b"])
                if hdrs:
                    hdrs.sort(key=lambda s: s.cy)
                    grab_pt = (hdrs[0].cx, hdrs[0].cy)
        if grab_pt is None:
            return False
        # Drag panel to whichever outer side margin has enough room without clipping off the viewport edge!
        left_space = cx0
        right_space = float(rgb.shape[1]) - cx1
        if left_space >= right_space and left_space >= 240:
            dest_x = min(left_space - 120.0, 175.0)
        elif right_space >= 240:
            dest_x = max(cx1 + 120.0, float(rgb.shape[1]) - 175.0)
        else:
            # Neither side margin is wide enough to avoid clipping the floating panel -> leave in place
            return False
        dest_y = 220.0
        screen.drag(grab_pt[0], grab_pt[1], dest_x, dest_y, steps=16)
        screen.wait(0.45)
        invalidate_controls(screen)
        return True

    def maximize_focus(self, screen, info: dict[str, Any]) -> None:
        self.prepare_workspace(screen, info)
        invalidate_controls(screen)
        inst = info.get("instrument", "TEM")

        if inst == "SEM":
            # Closed-loop sharpness-maximizing autofocus on SEM (incoherent SE imaging peaks at df = 0 µm)
            wd0 = self.read_sem_wd_mm(screen, info)
            if wd0 is None:
                return

            pts = self._locate_group(
                screen,
                info,
                "sem_wd",
                ["wd_in", "set"],
                (
                    "In the SEM Focus / Stigmator / WD & Focus panel, locate: "
                    "'wd_in' (the WD numeric input field in mm) and 'set' (the adjacent 'Set' or 'OK' button). "
                    "If Focus/WD panel is closed, return status='open_panel'."
                ),
                "focus",
            )
            if not pts:
                return

            # If floating Focus panel overlaps the SEM live micrograph, drag it cleanly to the side margin!
            if self._move_floating_panel_off_canvas(screen, info, pts["wd_in"]):
                pts = self._locate_group(
                    screen,
                    info,
                    "sem_wd",
                    ["wd_in", "set"],
                    (
                        "In the SEM Focus / Stigmator / WD & Focus panel, locate: "
                        "'wd_in' (the WD numeric input field in mm) and 'set' (the adjacent 'Set' or 'OK' button)."
                    ),
                    "focus",
                )
                if not pts:
                    return

            def measure_at_wd(wd_mm: float) -> dict[str, float]:
                self._type_into_field(screen, pts["wd_in"], f"{wd_mm:.5f}")
                screen.key("Enter")
                screen.wait(0.15)
                if "set" in pts:
                    screen.click(pts["set"][0], pts["set"][1])
                screen.wait(2.4)
                crop, _ = self._get_live_crop(screen, info)
                return compute_focus_metrics(crop)

            def score_measurements(items: list[tuple[float, dict[str, float]]]) -> list[tuple[float, float]]:
                # Combine mean-normalized Tenengrad and Laplacian variance (unnormalized power; immune to shot-noise FFT inversion!)
                keys = ("tenengrad", "lap_var")
                means = {k: max(1e-9, float(np.mean([m[k] for _, m in items]))) for k in keys}
                out: list[tuple[float, float]] = []
                for wd, m in items:
                    s = sum(m[k] / means[k] for k in keys) / len(keys)
                    out.append((wd, s))
                return out

            def quad_peak(pts_xy: list[tuple[float, float]]) -> float:
                pts_xy = sorted(pts_xy, key=lambda x: x[0])
                best_x, _ = max(pts_xy, key=lambda x: x[1])
                idx = [p[0] for p in pts_xy].index(best_x)
                if 0 < idx < len(pts_xy) - 1:
                    x1, y1 = pts_xy[idx - 1]
                    x2, y2 = pts_xy[idx]
                    x3, y3 = pts_xy[idx + 1]
                    denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
                    if abs(denom) > 1e-18:
                        a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
                        b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
                        if a < 0:
                            xv = -b / (2.0 * a)
                            if x1 <= xv <= x3:
                                return xv
                return best_x

            # Stage 1: Coarse sweep around current WD (-60..+40 µm in 20 µm steps)
            # Self-verify on Probe #1 that WD actually moved (recovers immediately if wd_in missed focus!)
            raw_meas: list[tuple[float, dict[str, float]]] = []
            wd_first = wd0 - 0.060
            m_first = measure_at_wd(wd_first)
            wd_check = self.read_sem_wd_mm(screen, info)
            if wd_check is not None and abs(wd_check - wd0) < 0.008:
                invalidate_controls(screen)
                self._reveal_panel(screen, info, "focus")
                pts = self._locate_group(
                    screen,
                    info,
                    "sem_wd",
                    ["wd_in", "set"],
                    (
                        "In the SEM Focus / Stigmator / WD & Focus panel, locate: "
                        "'wd_in' (the WD numeric input field in mm) and 'set' (the adjacent 'Set' or 'OK' button)."
                    ),
                    "focus",
                )
                if not pts:
                    return
                m_first = measure_at_wd(wd_first)
                wd_check = self.read_sem_wd_mm(screen, info)
                if wd_check is not None and abs(wd_check - wd0) < 0.008:
                    # Fallback: WD text field did not submit -> use step buttons (< / > or - / +) in the Focus/WD panel!
                    step_pts = self._locate_group(
                        screen,
                        info,
                        "sem_wd_step",
                        ["wd_up", "wd_dn"],
                        (
                            "In the SEM Focus / WD panel, locate the working distance step buttons: "
                            "'wd_up' ('+' / '>' / '>>' / '▲') and 'wd_dn' ('-' / '<' / '<<' / '▼')."
                        ),
                        "focus",
                    )
                    if step_pts:
                        cur_wd = wd0
                        screen.click(step_pts["wd_up"][0], step_pts["wd_up"][1])
                        screen.wait(1.8)
                        w1 = self.read_sem_wd_mm(screen, info)
                        if w1 is not None and abs(w1 - cur_wd) >= 0.001:
                            inc_k, dec_k = ("wd_up", "wd_dn") if w1 > cur_wd else ("wd_dn", "wd_up")
                            st_mm = abs(w1 - cur_wd)
                            cur_wd = w1
                            c0, _ = self._get_live_crop(screen, info)
                            s_meas: list[tuple[float, dict[str, float]]] = [(cur_wd, compute_focus_metrics(c0))]

                            def _step_wd_to(tgt_mm: float) -> tuple[float, dict[str, float]]:
                                nonlocal cur_wd, st_mm
                                for _ in range(8):
                                    rem = tgt_mm - cur_wd
                                    if abs(rem) <= max(0.002, 0.55 * st_mm):
                                        break
                                    k = inc_k if rem > 0 else dec_k
                                    n = max(1, min(10, int(round(abs(rem) / max(st_mm, 0.001)))))
                                    for _ in range(n):
                                        screen.click(step_pts[k][0], step_pts[k][1])
                                        screen.wait(0.12)
                                    screen.wait(1.5)
                                    nw = self.read_sem_wd_mm(screen, info)
                                    if nw is None or abs(nw - cur_wd) < 1e-4:
                                        break
                                    st_mm = max(0.0005, abs(nw - cur_wd) / n)
                                    cur_wd = nw
                                screen.wait(1.2)
                                cr, _ = self._get_live_crop(screen, info)
                                return cur_wd, compute_focus_metrics(cr)

                            for off_um in (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0):
                                s_meas.append(_step_wd_to(wd0 + off_um * 1e-3))
                            best_w, _ = max(score_measurements(s_meas), key=lambda x: x[1])
                            for off_um in (-10.0, -5.0, 5.0, 10.0):
                                s_meas.append(_step_wd_to(best_w + off_um * 1e-3))
                            opt_w = quad_peak(score_measurements(s_meas))
                            _step_wd_to(opt_w)
                            return
            raw_meas.append((wd_first, m_first))
            for off_um in (-40.0, -20.0, 0.0, 20.0, 40.0, 60.0):
                wd = wd0 + off_um * 1e-3
                raw_meas.append((wd, measure_at_wd(wd)))

            scored = score_measurements(raw_meas)
            best_wd, _ = max(scored, key=lambda x: x[1])
            if best_wd == scored[0][0]:
                for extra_um in (-80.0, -100.0):
                    wd = wd0 + extra_um * 1e-3
                    raw_meas.append((wd, measure_at_wd(wd)))
            elif best_wd == scored[-1][0]:
                for extra_um in (80.0, 100.0):
                    wd = wd0 + extra_um * 1e-3
                    raw_meas.append((wd, measure_at_wd(wd)))
            scored = score_measurements(raw_meas)
            best_wd, _ = max(scored, key=lambda x: x[1])

            # Stage 2: Medium refinement (+/- 10 µm, +/- 5 µm around coarse peak)
            med_meas = [(w, m) for w, m in raw_meas if abs(w - best_wd) <= 0.012]
            for off_um in (-10.0, -5.0, 5.0, 10.0):
                wd = best_wd + off_um * 1e-3
                med_meas.append((wd, measure_at_wd(wd)))
            med_scored = score_measurements(med_meas)
            med_best_wd, _ = max(med_scored, key=lambda x: x[1])

            # Stage 3: Ultra-fine refinement (+/- 2.5 µm around medium peak) + quadratic peak fit -> <1.5 µm accuracy!
            fine_meas = [(w, m) for w, m in med_meas if abs(w - med_best_wd) <= 0.006]
            for off_um in (-2.5, 2.5):
                wd = med_best_wd + off_um * 1e-3
                fine_meas.append((wd, measure_at_wd(wd)))
            fine_scored = score_measurements(fine_meas)
            opt_wd = quad_peak(fine_scored)

            self._type_into_field(screen, pts["wd_in"], f"{opt_wd:.5f}")
            screen.key("Enter")
            screen.wait(0.15)
            if "set" in pts:
                screen.click(pts["set"][0], pts["set"][1])
            screen.wait(2.0)
            return

        # TEM: Coherent phase-contrast imaging (Au on thin holey carbon)!
        # Physical zero defocus corresponds to MINIMUM Fresnel-fringe phase contrast.
        # Real TEM microscopist workflow (empirically verified at 36 kx, 74 kx, and 190 kx):
        # 1. Stay on the unclipped default live view (do NOT click Screen Up into white-clipped CETA SEARCH!).
        # 2. If magnification < 110 kx, temporarily step up to ~150-190 kx where Fresnel phase contrast
        #    has 5x stronger SNR and Tenengrad + RMS contrast stay strictly monotonic from 0 nm out to +/-3000 nm.
        # 3. Walk downhill in Tenengrad to locate the zero-defocus valley, then polish with Laplacian variance (+/-200/100 nm).
        invalidate_controls(screen)
        crop0, _ = self._get_live_crop(screen, info)
        if float(np.mean(crop0)) < 6.0:
            self.open_gun_valve(screen, info)
            crop0, _ = self._get_live_crop(screen, info)

        cur_mag = self.read_mag(screen, info) or 40000.0
        if cur_mag < 110_000.0:
            self._tem_set_mag(screen, info, 150_000.0, tol_frac=0.20)
            invalidate_controls(screen)
            cur_mag = self.read_mag(screen, info) or 150_000.0

        coarse_metric_key = "tenengrad" if cur_mag >= 110_000.0 else "lap_var"

        pts: dict[str, tuple[float, float]] = {}
        r_pt: tuple[float, float] | None = None
        f0: float | None = None
        inc_key, dec_key = "f_up", "f_dn"
        step_nm = 500.0
        cur_f = 0.0
        calibrated = False
        for cal_attempt in range(2):
            pts = self._tem_get_focus_controls(screen, info)
            if not pts:
                if cal_attempt == 0:
                    invalidate_controls(screen)
                    self._reveal_panel(screen, info, "focus")
                    continue
                return
            if self._move_floating_panel_off_canvas(screen, info, pts["f_up"]):
                pts = self._tem_get_focus_controls(screen, info)
                if not pts:
                    return
            r_pt = pts.get("readout") or (
                0.5 * (pts["f_up"][0] + pts["f_dn"][0]),
                0.5 * (pts["f_up"][1] + pts["f_dn"][1]),
            )
            f0 = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
            if f0 is None:
                if cal_attempt == 0:
                    invalidate_controls(screen)
                    self._reveal_panel(screen, info, "focus")
                    continue
                return

            # Switch to Coarse mode and calibrate sign & step size ONCE (fast!)
            if "coarse" in pts:
                screen.click(pts["coarse"][0], pts["coarse"][1])
                screen.wait(0.22)

            screen.click(pts["f_up"][0], pts["f_up"][1])
            screen.wait(0.38)
            f1 = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
            if f1 is not None and abs(f1 - f0) >= 1.0:
                inc_key, dec_key = ("f_up", "f_dn") if (f1 > f0) else ("f_dn", "f_up")
                step_nm = abs(f1 - f0)
                cur_f = f1
                calibrated = True
                break
            screen.click(pts["f_dn"][0], pts["f_dn"][1])
            screen.wait(0.38)
            f2 = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False)
            base_f = f1 if f1 is not None else f0
            if f2 is not None and abs(f2 - base_f) >= 1.0:
                inc_key, dec_key = ("f_dn", "f_up") if (f2 > base_f) else ("f_up", "f_dn")
                step_nm = abs(f2 - base_f)
                cur_f = f2
                calibrated = True
                break
            if cal_attempt == 0:
                invalidate_controls(screen)
                self._reveal_panel(screen, info, "focus")
        if not calibrated or f0 is None:
            return

        def step_fast_to(target_nm: float) -> tuple[float, dict[str, float]]:
            nonlocal cur_f, step_nm, inc_key, dec_key
            target_nm = max(f0 - 4800.0, min(f0 + 4800.0, target_nm))
            for _ in range(6):
                rem = target_nm - cur_f
                if abs(rem) <= max(45.0, 0.55 * step_nm):
                    break
                k = inc_key if rem > 0 else dec_key
                n = max(1, min(12, int(round(abs(rem) / max(step_nm, 10.0)))))
                for _ in range(n):
                    screen.click(pts[k][0], pts[k][1])
                    screen.wait(0.07)
                screen.wait(0.32)
                expected = cur_f + (n * step_nm if k == inc_key else -n * step_nm)
                nf = self.read_tem_focus_nm(screen, info, readout_pt=r_pt, allow_open=False, allow_llm=False)
                if nf is None:
                    cur_f = expected
                    break
                # Recover if OCR drops the thin '-' sign on negative defocus (e.g. '-600 nm' -> '+600 nm')
                if nf > 0 and expected < -50.0 and abs(-nf - expected) < 0.35 * abs(nf - expected):
                    nf = -nf
                actual_delta = nf - cur_f
                if (k == inc_key and actual_delta < -50.0) or (k == dec_key and actual_delta > 50.0):
                    # Self-correct button polarity if step moved cleanly in opposite direction!
                    inc_key, dec_key = dec_key, inc_key
                    step_nm = max(5.0, min(500.0, abs(actual_delta) / max(1, n)))
                    cur_f = nf
                    continue
                if abs(actual_delta) < 1e-3:
                    break
                step_nm = max(5.0, min(500.0, abs(actual_delta) / max(1, n)))
                cur_f = nf
            # Wait for TEM server frame recompute & browser stream update (prevents measuring stale defocus frames!)
            screen.wait(0.85)
            crop, _ = self._get_live_crop(screen, info)
            return cur_f, compute_focus_metrics(crop)

        # Dual-regime TEM autofocus physics (verified empirically across JEOL, Hitachi, Zeiss, TFS, and beam x0.5/x2.0):
        # - Regime A (Auto-gain-stretched mid-gray CETA camera: non-phosphor, mean < 175, std > 14):
        #   Histogram auto-gain expands uniform carbon & sharp edges when defocused Fresnel outliers vanish at df=0 nm
        #   -> MAXIMIZE Tenengrad sharpness (~2.2x sharp peak right at df=0 nm!).
        # - Regime B (Unstretched green phosphor SMARTCAM OR bright-beam CETA: phosphor OR mean >= 175 / std <= 14):
        #   Fresnel phase-contrast fringes vanish at Gaussian focus (df=0 nm)
        #   -> MINIMIZE Weber relative contrast (std / mean) on phosphor, or Tenengrad on bright-beam CETA (5.4x valley!).
        crop_check, _ = self._get_live_crop(screen, info)
        m_check = compute_focus_metrics(crop_check)
        phosphor_mode = is_tem_phosphor_screen(crop_check)
        auto_stretched_camera = (not phosphor_mode) and (m_check["mean"] < 175.0) and (m_check["std"] > 14.0)
        bright_ceta_mode = (not phosphor_mode) and (not auto_stretched_camera)

        def focus_score(m: dict[str, float]) -> float:
            # Always MAXIMIZE focus_score!
            if auto_stretched_camera:
                return m["tenengrad"]
            if bright_ceta_mode:
                return -m["tenengrad"]
            return -(m["std"] / max(1.0, m["mean"]))

        raw_samples: list[tuple[float, dict[str, float]]] = []
        for off in (0.0, -600.0, -1200.0, -1800.0, -2400.0, -3000.0):
            raw_samples.append(step_fast_to(f0 + off))

        neg_vals = [focus_score(m) for _, m in raw_samples]
        best_idx = max(range(len(neg_vals)), key=lambda i: neg_vals[i])
        if best_idx == len(neg_vals) - 1:
            # Optimum sits at far negative edge (-3000 nm) -> extend further negative
            for off in (-3600.0, -4200.0):
                raw_samples.append(step_fast_to(f0 + off))
        elif best_idx == 0:
            # Optimum sits at f0 (initial defocus likely negative!) -> sweep positive direction too
            for off in (600.0, 1200.0, 1800.0, 2400.0, 3000.0):
                raw_samples.append(step_fast_to(f0 + off))
            pos_vals = [focus_score(m) for _, m in raw_samples]
            if max(range(len(pos_vals)), key=lambda i: pos_vals[i]) == len(pos_vals) - 1:
                for off in (3600.0, 4200.0):
                    raw_samples.append(step_fast_to(f0 + off))

        best_f, _ = max(raw_samples, key=lambda x: focus_score(x[1]))

        # Medium refinement (+/- 300 nm) then Fine localization (+/- 150 nm, +/- 75 nm)
        med_samples = [(f, focus_score(m)) for f, m in raw_samples if abs(f - best_f) <= 450.0]
        for off in (-300.0, 300.0):
            af, am = step_fast_to(best_f + off)
            med_samples.append((af, focus_score(am)))
        med_best_f, _ = max(med_samples, key=lambda x: x[1])

        if "fine" in pts:
            screen.click(pts["fine"][0], pts["fine"][1])
            screen.wait(0.22)
            step_nm = 25.0
        fine_samples = [(f, c) for f, c in med_samples if abs(f - med_best_f) <= 260.0]
        for off in (-200.0, 200.0, -100.0, 100.0, -50.0, 50.0):
            af, am = step_fast_to(med_best_f + off)
            fine_samples.append((af, focus_score(am)))
        # Quadratic peak interpolation on the top bracket around the best fine sample
        fine_sorted = sorted(fine_samples, key=lambda x: x[0])
        opt_f, _ = max(fine_sorted, key=lambda x: x[1])
        bidx = [p[0] for p in fine_sorted].index(opt_f)
        if 0 < bidx < len(fine_sorted) - 1:
            x1, y1 = fine_sorted[bidx - 1]
            x2, y2 = fine_sorted[bidx]
            x3, y3 = fine_sorted[bidx + 1]
            denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
            if abs(denom) > 1e-18:
                a = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
                b = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
                if a < 0:
                    xv = -b / (2.0 * a)
                    if x1 <= xv <= x3:
                        opt_f = xv

        step_fast_to(opt_f)
        screen.wait(0.4)

    # ------------------------------------------------------------------ Task 8: store_image
    def store_image(self, screen, info: dict[str, Any], folder: str) -> str:
        rgb = self.prepare_workspace(screen, info)
        inst = info.get("instrument", "TEM")

        vals = read_all_from_screenshot(rgb, inst)
        ht_kv = vals["ht_kv"]
        stage_um = vals["stage_um"]

        if stage_um is None:
            stage_um = self.read_stage_um(screen, info)
        if ht_kv is None:
            rgb2 = screen.screenshot()
            fb = self._ask_claude_readouts(rgb2, info, ["ht_kv", "stage_x_um", "stage_y_um"])
            if fb.get("ht_kv") is not None:
                ht_kv = float(fb["ht_kv"])
            if stage_um is None and fb.get("stage_x_um") is not None and fb.get("stage_y_um") is not None:
                stage_um = (float(fb["stage_x_um"]), float(fb["stage_y_um"]))

        if ht_kv is None or stage_um is None or ht_kv <= 0 or not all(
            math.isfinite(value) for value in (ht_kv, *stage_um)
        ):
            raise ValueError("Cannot save image without valid HT (kV) and stage position (µm)")
        sx, sy = stage_um

        # Clear any floating panels opened to read Stage so saved micrograph is clean
        if info.get("level", 1) >= 2:
            self.clear_floating_obstructions(screen)
        crop, _ = self._get_live_crop(screen, info)
        img_to_save = crop if (crop.shape[0] >= 200 and crop.shape[1] >= 200) else screen.screenshot()

        out_dir = Path(folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"scope_HT{ht_kv:g}kV_X{sx:.3f}um_Y{sy:.3f}um.png"
        out_path = out_dir / fname
        Image.fromarray(img_to_save).save(out_path)
        return str(out_path)

    # ------------------------------------------------------------------ Task 9: run_api_sequence
    def run_api_sequence(self, screen, info: dict[str, Any], calls: list[str]) -> None:
        self.prepare_workspace(screen, info)
        invalidate_controls(screen)
        inst = info.get("instrument", "TEM")

        for call in calls:
            c = str(call).strip()
            arg_part = c.split("(", 1)[1] if "(" in c else c
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", arg_part)]

            if "column_valves.open" in c or "CHAMBER_VALVE" in c:
                self.open_gun_valve(screen, info)

            elif "magnification.value" in c:
                val = float(c.split("=")[1].strip())
                self._tem_set_mag(screen, info, val, tol_frac=0.01)

            elif "AP_MAG" in c:
                m = re.search(r'"([\d.]+)"', c)
                val = float(m.group(1)) if m else nums[-1]
                self._sem_set_mag(screen, info, val)

            elif "optics.defocus" in c and "+=" in c:
                delta_m = float(c.split("+=")[1].strip())
                self._tem_shift_defocus_nm(screen, info, delta_m * 1e9)

            elif "AP_WD" in c:
                wd_m = nums[-1]
                self._sem_set_wd_mm(screen, info, wd_m * 1e3, wait_after=1.6)

            elif "relative_move" in c:
                mx = re.search(r"x\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", c)
                my = re.search(r"y\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", c)
                dx_um = float(mx.group(1)) * 1e6 if mx else 0.0
                dy_um = float(my.group(1)) * 1e6 if my else 0.0
                pos = self.read_stage_um(screen, info)
                if pos is not None:
                    self._tem_move_stage_um(screen, info, pos[0] + dx_um, pos[1] + dy_um)

            elif "MoveStage" in c and len(nums) >= 2:
                self._sem_move_stage_mm(screen, info, nums[0] * 1e3, nums[1] * 1e3)

            elif "acquire_camera_image" in c or "Grab" in c:
                self.acquire_image(screen, info)

        screen.wait(1.0 if inst == "TEM" else 2.0)
