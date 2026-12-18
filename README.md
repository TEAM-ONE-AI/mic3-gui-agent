# SCOPE · Universal Agent for GUI Instrument Control

Submission for **MIC Hackathon 3, Challenge 3.12** (*Universal Agent for GUI Instrument Control*).  
See [SPEC.md](SPEC.md) for the scientific objective, evaluation rules, and competition boundaries.

## Overview

**SCOPE** (`my_agent.py`, backed by `src/mic3/scope/`) is a single universal hybrid GUI agent that operates **three distinct electron microscopes** (`tem300`, `tem200`, `sem`) across randomized vendor-style interfaces (Level 1 docked/scrolled layouts and Level 2 obstructed floating/hidden-panel layouts) using **strictly the public `Screen` interface** (RGB screenshots + mouse/keyboard actions + task arguments — zero DOM, browser internals, twin APIs, or evaluation ground truth).

### Architecture (`src/mic3/scope/`)
- **Semantic Vision Reasoning (`llm.py`)**: `claude-sonnet-5-5` with automatic `claude-opus-5-5` escalation on retries, guarded by a persistent file-locked API spend ledger (`runs/api_cost_ledger.jsonl`, `$125.00` hard cap reserving `$25` of the `$150` budget).
- **Learned GUI Parser (`parser.py`)**: Custom **YOLOv11m** widget detector (`checkpoints/gui_detector/best.pt`, trained on 180 train / 30 val strictly disjoint practice layouts `seeds 10000..10929`; `mAP@50 = 0.977`, `mAP@50-95 = 0.947`) paired with RapidOCR + CRNN label extraction. Lifted held-out `score_parse` from `0.593` (heuristic) to **`0.889`** (`+0.296`).
- **Workspace & Panel Manager (`window.py`, `controller.py`)**: Maximizes clipped desktop windows, clears obstructing floating panels via `Window -> Close floating panels`, opens hidden vendor panels via `View` menu semantic matching, navigates multi-column docked sidebars with decoy-rejection and scroll-progression guards, and snaps VLM coordinates onto exact YOLOv11m widget centers.
- **Physics-Informed Closed-Loop Control (`physics.py`, `readouts.py`, `controller.py`)**:
  - **SEM autofocus (incoherent SE)**: Multi-stage sharpness sweep maximizing unnormalized Tenengrad + Laplacian variance with quadratic peak interpolation (routinely achieving **1–175 nm** defocus vs `< 5,000 nm` criterion).
  - **TEM autofocus (coherent BF phase contrast)**: Three-regime detection distinguishing (a) unstretched green phosphor (`SMARTCAM NATURAL` -> minimize Weber contrast `std / mean` inside eroded beam mask), (b) auto-gain-stretched mid-gray `CETA` (`mean < 175, std > 14` -> maximize Tenengrad), and (c) bright-beam `CETA` (`mean >= 175` or `std <= 14` -> minimize Tenengrad), with live polarity self-correction and runaway bounds (routinely achieving **2–57 nm** defocus vs `< 300 nm` criterion).
  - **Self-calibrating stage, magnification, and beam-diameter loops**: Measure physical response on click 1 (including live-image beam area/intensity calibration when high-mag illumination washes out HUD text) and support vendor API translation (`run_api_sequence`).

## Multi-Seed Benchmark Results (Official Randomized Suite, `seeds 2026–2031`)

Evaluated across **6 independent random seeds** (276 control tasks + 36 `parse_gui` layouts per level across `tem300`, `tem200`, and `sem`; seeds `2029–2031` held out untouched):

| Difficulty | Mean Score (± SD) | Range | Parse Score | `tem300` | `tem200` | `sem` | Control Pass Rate | Mean Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Level 2** (target `0.80`) | **`0.947 ± 0.017`** | `0.928 – 0.975` | `0.892` | `0.926` | `0.934` | `0.981` | **263 / 276 (95.3%)** | `1848 s` |
| **Level 1** | **`0.818 ± 0.038`** | `0.769 – 0.881` | `0.886` | `0.714` | `0.821` | `0.918` | **222 / 276 (80.4%)** | `2514 s` |

Level 2 per-task pass rates across all 6 seeds: `open_gun_valve` **36/36 (100%)**, `acquire_image` **36/36 (100%)**, `find_feature` **36/36 (100%)**, `change_magnification` **36/36 (100%)**, `store_image` **36/36 (100%)**, `run_api_sequence` **33/36 (91.7%)**, `maximize_focus` **31/36 (86.1%)**, `change_beam_diameter` **19/24 (79.2%)**.

## Reproduction

```sh
# 1. Environment & unit tests
make setup
make test   # runs .venv/bin/pytest -q (14 tests)

# 2. Official randomized benchmarks (run sequentially; twins bind fixed ports)
make eval LEVEL=1 SEED=2026
make eval LEVEL=2 SEED=2026

# 3. Optional: retrain YOLOv11m GUI widget detector on disjoint practice seeds (10000..10929)
source scripts/env.sh
.venv/bin/python scripts/collect_gui_dataset.py
labcl-gpu-run --wait 600 .venv/bin/python scripts/train_gui_detector.py

# 4. Summarize evaluation outputs & plot focus physics
.venv/bin/python scripts/summarize_eval.py runs/eval-l1-2026-final/result.json runs/eval-l2-2026-final/result.json
.venv/bin/python scripts/plot_focus_physics.py
```

Ensure `CLAUDE_API_KEY` is present in `.env` (or exported in the environment). Total cumulative API spend across the full development cycle and all 12 multi-seed evaluations was **`$47.58 / $125.00`** (`runs/api_cost_ledger.jsonl`).
