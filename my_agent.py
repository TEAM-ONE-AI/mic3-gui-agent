"""SCOPE — Universal Agent for GUI Instrument Control (Challenge 3.12 official entry point).

Strictly uses only the public Screen interface (screenshots, mouse, keyboard, wait) and supplied arguments.
Zero DOM access, browser internals, hidden simulator state, or microscope API access.
"""

from __future__ import annotations

from typing import Any

from mic3.scope.controller import ScopeController
from mic3.scope.parser import parse_gui_screenshot

_CONTROLLER = ScopeController()


def parse_gui(screen, info: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse all visible GUI controls from the undisturbed initial screenshot."""
    rgb = screen.screenshot()
    return parse_gui_screenshot(rgb, info)


def open_gun_valve(screen, info: dict[str, Any]) -> None:
    """Open TEM column valves or SEM gun (column chamber) valve."""
    _CONTROLLER.open_gun_valve(screen, info)


def acquire_image(screen, info: dict[str, Any]) -> None:
    """Acquire an image into the GUI gallery."""
    _CONTROLLER.acquire_image(screen, info)


def find_feature(screen, info: dict[str, Any]) -> None:
    """Move stage until a nanoparticle (TEM) or tin ball (SEM) is in the field of view."""
    _CONTROLLER.find_feature(screen, info)


def change_magnification(screen, info: dict[str, Any], factor: float) -> None:
    """Change magnification by factor (2, 3, 5, or 0.5) to nearest step."""
    _CONTROLLER.change_magnification(screen, info, factor)


def change_beam_diameter(screen, info: dict[str, Any], factor: float) -> None:
    """TEM only: change illuminated area diameter by factor (2 or 0.5)."""
    _CONTROLLER.change_beam_diameter(screen, info, factor)


def maximize_focus(screen, info: dict[str, Any]) -> None:
    """Optimize microscope focus toward physical zero defocus using closed-loop image measurements."""
    _CONTROLLER.maximize_focus(screen, info)


def store_image(screen, info: dict[str, Any], folder: str) -> str:
    """Save current micrograph to folder with HT and stage position metadata in the filename."""
    return _CONTROLLER.store_image(screen, info, folder)


def run_api_sequence(screen, info: dict[str, Any], calls: list[str]) -> None:
    """Translate vendor API call strings into GUI actions."""
    _CONTROLLER.run_api_sequence(screen, info, calls)
