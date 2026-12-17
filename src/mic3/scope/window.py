"""Window & workspace management for SCOPE (maximizing window, clearing Level 2 floating obstructions, opening panels).

Strictly uses public Screen actions and screenshots only.
"""

from __future__ import annotations

import numpy as np

from mic3.scope.perception import (
    OCRSpan,
    detect_desktop_title_bar,
    find_ocr_matches,
    run_ocr,
)


def ensure_maximized(screen, max_attempts: int = 3) -> np.ndarray:
    """Ensure the desktop twin window is maximized to fill the 1600x1000 virtual screen.

    Uses pixel-based detection of the desktop title bar (#bar) and double-clicks it.
    Returns the latest RGB screenshot.
    """
    rgb = screen.screenshot()
    for _ in range(max_attempts):
        bar = detect_desktop_title_bar(rgb)
        if bar is None:
            return rgb
        if bar["maximized"]:
            return rgb
        x0, y0, x1, y1 = bar["bbox"]
        # Pick a safe point on the title bar well away from the right-hand 3 control dots
        click_x = min(max(x0 + 120.0, 60.0), max(60.0, x1 - 100.0))
        click_y = 0.5 * (y0 + y1)
        screen.double_click(click_x, click_y)
        screen.wait(0.6)
        rgb = screen.screenshot()
    return rgb


def find_menu_bar_y(rgb: np.ndarray) -> tuple[float, float]:
    """Return approximate [y0, y1] vertical band of the classic menu bar just below the title bar."""
    bar = detect_desktop_title_bar(rgb)
    if bar is not None:
        by1 = bar["bbox"][3]
        return by1, by1 + 36.0
    return 24.0, 64.0


def click_menu_item(
    screen,
    top_label: str,
    item_patterns: list[str],
    wait_after: float = 0.4,
    *,
    llm=None,
    semantic_goal: str | None = None,
) -> bool:
    """Open a top menu (e.g. 'View' or 'Window') and click a dropdown item matching item_patterns.

    If regex patterns do not match an unfamiliar vendor menu name (e.g. 'CompuStage', 'Probe', 'Optics'),
    falls back to a fast, ultra-cheap text-only LLM semantic pick over the visible OCR menu items.
    Returns True if clicked.
    """
    rgb = screen.screenshot()
    my0, my1 = find_menu_bar_y(rgb)
    # OCR the menu bar strip
    bar_spans = run_ocr(rgb, roi=(0, int(max(0, my0 - 4)), rgb.shape[1], int(min(rgb.shape[0], my1 + 6))), min_score=0.35)
    top_hits = find_ocr_matches(bar_spans, [top_label], exact=True)
    if not top_hits:
        top_hits = find_ocr_matches(bar_spans, [rf"\b{top_label}\b"])
    if not top_hits:
        return False

    top_sp = top_hits[0]
    screen.click(top_sp.cx, top_sp.cy)
    screen.wait(0.35)

    rgb_open = screen.screenshot()
    # Restrict dropdown OCR strictly to the menu column starting at top_sp.bbox[0]
    # so docked panel labels to the left or page headers to the right cannot bleed in.
    dx0 = int(max(0, top_sp.bbox[0] - 8))
    dx1 = int(min(rgb_open.shape[1], top_sp.bbox[0] + 245))
    dy0 = int(max(0, top_sp.bbox[3]))
    dy1 = int(min(rgb_open.shape[0], dy0 + 520))
    drop_spans = run_ocr(rgb_open, roi=(dx0, dy0, dx1, dy1), min_score=0.30)
    # Keep only spans starting near the dropdown's left margin
    drop_spans = [s for s in drop_spans if s.bbox[0] >= top_sp.bbox[0] - 12 and s.bbox[0] <= top_sp.bbox[0] + 65]

    hits = find_ocr_matches(drop_spans, item_patterns)
    target: OCRSpan | None = hits[0] if hits else None

    # Universal semantic fallback when a vendor skin uses unfamiliar menu terminology
    if target is None and drop_spans and llm is not None and semantic_goal and llm.available():
        import json as _json
        import re as _re

        listing = "\n".join(f"{i}: {s.text}" for i, s in enumerate(drop_spans))
        prompt = (
            f"Choose the single best menu item to open the control panel for: {semantic_goal}.\n"
            f"Menu items:\n{listing}\n"
            'Return ONLY valid JSON: {"index": <int or -1 if none match>}'
        )
        try:
            reply = llm.ask_text(prompt, max_tokens=48, purpose="menu_semantic_pick")
            m = _re.search(r"-?\d+", reply)
            if m:
                idx = int(m.group(0))
                if 0 <= idx < len(drop_spans):
                    target = drop_spans[idx]
        except Exception:
            target = None

    if target is None:
        screen.key("Escape")
        screen.wait(0.2)
        return False

    screen.click(target.cx, target.cy)
    screen.wait(wait_after)
    return True


def close_all_floating_panels(screen, llm=None) -> bool:
    """At Level 2, close obstructing floating panels via Window -> Close floating panels."""
    return click_menu_item(
        screen,
        "Window",
        [r"close\s*all", r"hide\s*all", r"close\s*float", r"close\s*panel"],
        wait_after=0.45,
        llm=llm,
        semantic_goal="close all floating control panels",
    )


def open_panel_from_view_menu(screen, panel_patterns: list[str], *, llm=None, semantic_goal: str | None = None) -> bool:
    """Open a hidden Level 2 floating panel from the View menu."""
    return click_menu_item(
        screen,
        "View",
        panel_patterns,
        wait_after=0.45,
        llm=llm,
        semantic_goal=semantic_goal,
    )
