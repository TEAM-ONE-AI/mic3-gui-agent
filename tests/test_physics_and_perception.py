"""Known-answer synthetic tests for microscopy physics (particle detection, focus sharpness/phase-contrast) and GUI perception."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from mic3.scope.perception import detect_desktop_title_bar
from mic3.scope.physics import (
    compute_focus_metrics,
    detect_sem_particles,
    detect_tem_particles,
    is_tem_phosphor_screen,
)


def test_sem_particle_detector_recovers_known_synthetic_balls():
    rng = np.random.default_rng(123)
    img = rng.normal(95, 10, size=(600, 800)).clip(0, 255).astype(np.uint8)
    truth = [(250, 250, 18), (520, 340, 22), (400, 300, 14)]
    for cx, cy, r in truth:
        cv2.circle(img, (cx, cy), r, 235, -1)
    rgb = np.stack([img, img, img], axis=-1)

    feats = detect_sem_particles(rgb)
    assert len(feats) >= len(truth)
    for tx, ty, _ in truth:
        assert any(np.hypot(f.cx - tx, f.cy - ty) < 4.0 for f in feats)

    # Negative check: noisy blank carbon substrate must produce zero false positives
    blank = rng.normal(95, 22, size=(600, 800)).clip(0, 255).astype(np.uint8)
    assert len(detect_sem_particles(np.stack([blank, blank, blank], axis=-1))) == 0


def test_tem_particle_detector_recovers_known_dark_nanoparticles():
    rng = np.random.default_rng(456)
    img = rng.normal(210, 4, size=(600, 600)).clip(0, 255).astype(np.uint8)
    truth = [(220, 240, 10), (360, 320, 12)]
    for cx, cy, r in truth:
        cv2.circle(img, (cx, cy), r, 110, -1)
    rgb = np.stack([img, img, img], axis=-1)

    feats = detect_tem_particles(rgb)
    assert len(feats) >= len(truth)
    for tx, ty, _ in truth:
        assert any(np.hypot(f.cx - tx, f.cy - ty) < 4.0 for f in feats)

    blank = rng.normal(210, 4, size=(600, 600)).clip(0, 255).astype(np.uint8)
    assert not detect_tem_particles(np.stack([blank, blank, blank], axis=-1))


@pytest.mark.parametrize("noise_std", [0.0, 3.0, 8.0, 15.0])
def test_focus_recovers_sharp_plane_with_sensor_noise(noise_std):
    rng = np.random.default_rng(954)
    sample = np.full((400, 400), 90, dtype=np.float32)
    for x, y in rng.integers(60, 340, size=(35, 2)):
        cv2.circle(sample, (int(x), int(y)), 9, 225, -1)
    scores = []
    for sigma_px in (3.0, 1.5, 0.0, 1.5, 3.0):
        image = cv2.GaussianBlur(sample, (0, 0), sigma_px) if sigma_px else sample
        noisy = image + rng.normal(0, noise_std, image.shape)
        rgb = np.repeat(noisy.clip(0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        scores.append(compute_focus_metrics(rgb)["tenengrad"])
    assert np.argmax(scores) == 2


def test_focus_metrics_peak_monotonically_at_zero_blur():
    # Known-answer incoherent PSF blur sweep (SEM physics): sharpness maximizes at sigma=0
    rng = np.random.default_rng(789)
    base = rng.normal(100, 12, size=(400, 400)).astype(np.float32)
    for cx, cy, r in [(140, 160, 15), (260, 220, 18), (200, 280, 12)]:
        cv2.circle(base, (cx, cy), r, 230, -1)

    sigmas = [0.0, 1.5, 3.0, 5.0]
    ten_vals = []
    lap_vals = []
    for s in sigmas:
        blurred = cv2.GaussianBlur(base, (0, 0), s) if s > 0 else base
        u8 = np.clip(blurred, 0, 255).astype(np.uint8)
        m = compute_focus_metrics(np.stack([u8, u8, u8], axis=-1))
        ten_vals.append(m["tenengrad"])
        lap_vals.append(m["lap_var"])

    assert ten_vals[0] > ten_vals[1] > ten_vals[2] > ten_vals[3]
    assert lap_vals[0] > lap_vals[1] > lap_vals[2] > lap_vals[3]


def test_tem_circular_beam_mask_excludes_black_surround():
    # Synthetic TEM circular green phosphor beam on pitch-black surround (with wide side margins)
    img = np.zeros((700, 1100, 3), dtype=np.uint8)
    cv2.circle(img, (620, 350), 260, (185, 225, 185), -1)
    # Without eroded circular mask, black corners would cause std > 80; with mask, interior is flat (std < 1)
    m_flat = compute_focus_metrics(img)
    assert m_flat["mean"] > 190.0
    assert m_flat["std"] < 1.0

    # Adding dark Fresnel rings inside the circular beam must cleanly increase Weber relative contrast (std/mean)
    img_fringe = img.copy()
    cv2.circle(img_fringe, (580, 320), 14, (90, 140, 90), 3)
    cv2.circle(img_fringe, (580, 320), 9, (250, 255, 250), -1)
    m_fringe = compute_focus_metrics(img_fringe)
    assert (m_fringe["std"] / m_fringe["mean"]) > (m_flat["std"] / m_flat["mean"]) + 0.005

    # Green phosphor screen vs monochrome grayscale CETA camera discrimination
    assert is_tem_phosphor_screen(img)
    ceta_gray = np.full((600, 600, 3), 120, dtype=np.uint8)
    assert not is_tem_phosphor_screen(ceta_gray)


def test_desktop_title_bar_detection_on_synthetic_window():
    # Build synthetic 1600x1000 desktop (#2c3e50) with shifted window title bar at y=60..88
    rgb = np.full((1000, 1600, 3), [44, 62, 80], dtype=np.uint8)
    grad = np.linspace(232, 200, 28).astype(np.uint8)[:, None, None]
    rgb[60:88, 120:1600, :] = grad
    bar = detect_desktop_title_bar(rgb)
    assert bar is not None
    assert not bar["maximized"]
    assert abs(bar["bbox"][1] - 60.0) <= 1.0
    assert abs(bar["bbox"][3] - 88.0) <= 1.0

    # Maximized bar at y=0..28
    rgb2 = np.zeros((1000, 1600, 3), dtype=np.uint8)
    rgb2[0:28, 0:1600, :] = grad
    bar2 = detect_desktop_title_bar(rgb2)
    assert bar2 is not None
    assert bar2["maximized"]
    assert bar2["bbox"] == [0.0, 0.0, 1600.0, 28.0]
