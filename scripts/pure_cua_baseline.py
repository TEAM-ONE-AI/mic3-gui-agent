"""Pure Claude Computer-Use Baseline (no YOLOv11m, no OpenCV physics autofocus/particle detection, no local OCR).

Implements all 9 official mlm3.gui_agent tasks purely via multi-turn screenshot -> mouse/keyboard VLM reasoning
using claude-sonnet-5-5 under the exact same persistent CostLedger budget guard, for a fair paired ablation
against SCOPE's hybrid architecture (YOLOv11m+CRNN + Claude 5.5 + closed-loop microscopy physics).

Usage:
    . scripts/env.sh
    .venv/bin/python -m mlm3.gui_agent scripts/pure_cua_baseline.py --level 2 --layout random --seed 2027 --placements 1 --out runs/cua-baseline-l2-2027
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from mic3.scope.llm import ClaudeClient

_CLIENT: ClaudeClient | None = None


def _llm() -> ClaudeClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = ClaudeClient()
    return _CLIENT


def _run_cua_loop(screen, info: dict[str, Any], goal: str, *, max_steps: int = 12, purpose: str = "cua") -> dict[str, Any]:
    """Generic pure-VLM screenshot -> action loop (click, double_click, drag, scroll, type, key, wait, done)."""
    llm = _llm()
    w, h = screen.size
    history: list[str] = []
    last_data: dict[str, Any] = {}

    for step in range(max_steps):
        rgb = screen.screenshot()
        hist_str = "\n".join(history[-6:]) if history else "(none yet)"
        prompt = (
            f"You are operating a simulated {info.get('instrument', 'TEM')} microscope GUI (Level {info.get('level', 1)}).\n"
            f"Screenshot coordinate space after resizing is shown; return coordinates in the resized image space.\n"
            f"GOAL: {goal}\n"
            f"Recent actions:\n{hist_str}\n\n"
            "Choose ONE next GUI action (or 'done' when the goal is achieved). Return ONLY valid JSON:\n"
            '{"action": "click"|"double_click"|"drag"|"scroll"|"type"|"key"|"wait"|"done", '
            '"x": 0, "y": 0, "x1": 0, "y1": 0, "dy": 0, "text": "", "key": "", "seconds": 1.0, '
            '"meta": {}, "reason": ""}\n'
            "Rules:\n"
            "- If the microscope window is clipped/unmaximized, maximize it first (double-click its light-gray desktop title bar or click its maximize dot).\n"
            "- If floating panels block your view or controls are hidden, use Window->Close floating panels or View->... menu.\n"
            "- For 'type', click the input field first on one step, then on the next step use action='type' (which selects all, types text, and presses Enter)."
        )
        try:
            data, scale = llm.ask_vision_json(rgb, prompt, max_tokens=400, purpose=f"{purpose}_s{step}", max_width=1280, quality=80)
        except Exception as exc:
            history.append(f"step {step}: error {exc}")
            break
        if not isinstance(data, dict):
            break
        last_data = data
        act = str(data.get("action", "done")).lower()
        inv = 1.0 / (scale or 1.0)
        x = float(data.get("x", 0.0)) * inv
        y = float(data.get("y", 0.0)) * inv
        reason = str(data.get("reason", ""))[:80]
        history.append(f"step {step}: {act} ({x:.0f},{y:.0f}) {reason}")

        if act == "done":
            break
        elif act == "click":
            screen.click(x, y)
            screen.wait(0.8)
        elif act == "double_click":
            screen.double_click(x, y)
            screen.wait(0.8)
        elif act == "drag":
            x1 = float(data.get("x1", x)) * inv
            y1 = float(data.get("y1", y)) * inv
            screen.drag(x, y, x1, y1, steps=12)
            screen.wait(0.6)
        elif act == "scroll":
            screen.scroll(x, y, dy=float(data.get("dy", 450.0)))
            screen.wait(0.5)
        elif act == "type":
            screen.key("Control+a")
            screen.wait(0.1)
            screen.key("BackSpace")
            screen.wait(0.1)
            screen.type(str(data.get("text", "")))
            screen.wait(0.15)
            screen.key("Enter")
            screen.wait(0.8)
        elif act == "key":
            screen.key(str(data.get("key", "Escape")))
            screen.wait(0.4)
        elif act == "wait":
            screen.wait(min(8.0, max(0.3, float(data.get("seconds", 1.5)))))
        else:
            break
    return last_data


def parse_gui(screen, info):
    """Pure VLM GUI parser (no YOLOv11m, no RapidOCR)."""
    rgb = screen.screenshot()
    prompt = (
        "Detect ALL visible interactive GUI elements on this microscope screenshot.\n"
        "Allowed types: title_bar, menu_item, button, text_field, dropdown, tab, slider, checkbox, radio, image.\n"
        "Return ONLY valid JSON: {\"elements\": [{\"bbox\": [x0, y0, x1, y1], \"type\": \"button\", \"label\": \"...\"}, ...]}\n"
        "Coordinates must be pixel coordinates in the provided resized image."
    )
    try:
        data, scale = _llm().ask_vision_json(rgb, prompt, max_tokens=2048, purpose="cua_parse_gui", max_width=1280, quality=82)
    except Exception:
        return []
    inv = 1.0 / (scale or 1.0)
    out = []
    for e in (data.get("elements") or []) if isinstance(data, dict) else []:
        try:
            b = [round(float(v) * inv, 1) for v in e["bbox"]]
            if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                out.append({"bbox": b, "type": str(e["type"]), "label": str(e.get("label", ""))})
        except Exception:
            continue
    return out


def open_gun_valve(screen, info):
    _run_cua_loop(
        screen,
        info,
        "Open the microscope column/gun valve so the electron beam illuminates the live view. "
        "Note: bottom status bar pills are read-only; use the Column/Beam/Gun control panel.",
        max_steps=8,
        purpose="cua_valve",
    )


def acquire_image(screen, info):
    _run_cua_loop(
        screen,
        info,
        "Acquire/capture a micrograph image into the gallery (click Acquire/Grab/Save/Photo, then wait for acquisition to finish).",
        max_steps=8,
        purpose="cua_acquire",
    )
    screen.wait(5.0)
    screen.key("Escape")


def find_feature(screen, info):
    _run_cua_loop(
        screen,
        info,
        "Inspect the live micrograph. Move the stage if needed so a nanoparticle / tin-ball feature is clearly centered in the field of view.",
        max_steps=10,
        purpose="cua_feature",
    )


def change_magnification(screen, info, factor):
    _run_cua_loop(
        screen,
        info,
        f"Change the microscope magnification by a factor of {factor:g}x relative to its current value.",
        max_steps=12,
        purpose="cua_mag",
    )


def change_beam_diameter(screen, info, factor):
    if info.get("instrument") != "TEM":
        return
    _run_cua_loop(
        screen,
        info,
        f"Change the TEM illuminated beam diameter (C2 / Intensity / Brightness, NOT Spot size) by a factor of {factor:g}x.",
        max_steps=12,
        purpose="cua_beam",
    )


def maximize_focus(screen, info):
    _run_cua_loop(
        screen,
        info,
        "Bring the microscope to optimal focus (zero defocus) by adjusting Focus / WD while observing the live micrograph.",
        max_steps=14,
        purpose="cua_focus",
    )


def store_image(screen, info, folder):
    data = _run_cua_loop(
        screen,
        info,
        "Read the current HT/EHT voltage (in kV) and stage X, Y coordinates (in micrometers, um — note SEM displays mm, convert mm*1000 to um!). "
        "When you can read them, return action='done' with meta={'ht_kv': <float>, 'stage_x_um': <float>, 'stage_y_um': <float>}.",
        max_steps=6,
        purpose="cua_store",
    )
    meta = data.get("meta") if isinstance(data, dict) else {}
    if not isinstance(meta, dict):
        meta = {}
    ht = float(meta.get("ht_kv") or (300.0 if info.get("instrument") == "TEM" else 5.0))
    sx = float(meta.get("stage_x_um") or 0.0)
    sy = float(meta.get("stage_y_um") or 0.0)
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cua_HT{ht:g}kV_X{sx:.3f}um_Y{sy:.3f}um.png"
    Image.fromarray(screen.screenshot()).save(out_path)
    return str(out_path)


def run_api_sequence(screen, info, calls):
    seq = "\n".join(f"{i+1}. {c}" for i, c in enumerate(calls))
    _run_cua_loop(
        screen,
        info,
        f"Execute this sequence of microscope operations strictly via the GUI controls (in order):\n{seq}",
        max_steps=18,
        purpose="cua_seq",
    )
    screen.wait(2.0)
