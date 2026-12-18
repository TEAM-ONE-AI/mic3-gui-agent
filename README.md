# SCOPE · Universal Agent for GUI Instrument Control

Submission for **MIC Hackathon 3, Challenge 3.12** (*Universal Agent for GUI Instrument Control*).  
See [SPEC.md](SPEC.md) for the scientific objective, evaluation rules, and competition boundaries.

## Overview

**SCOPE** (`my_agent.py`, backed by `src/mic3/scope/`) is a single universal hybrid GUI agent that operates **three distinct electron microscopes** (`tem300`, `tem200`, `sem`) across randomized vendor-style interfaces (Level 1 docked/scrolled layouts and Level 2 obstructed floating/hidden-panel layouts) using **strictly the public `Screen` interface** (RGB screenshots + mouse/keyboard actions + task arguments — zero DOM, browser internals, twin APIs, or evaluation ground truth).

### Architecture (`src/mic3/scope/`)
- **Semantic Vision Reasoning (`llm.py`)**: `claude-sonnet-5-5` with automatic `claude-opus-5-5` escalation on retries, guarded by a persistent file-locked API spend ledger (`runs/api_cost_ledger.jsonl`, `$125.00` hard cap reserving `$25` of the `$150` budget).
- **Learned GUI Parser (`parser.py`)**: Custom **YOLOv11m** widget detector (`checkpoints/gui_detector/best.pt`, trained on 180 train / 30 val strictly disjoint practice layouts `seeds 10000..10929`; `mAP@50 = 0.977`, `mAP@50-95 = 0.947`) paired with RapidOCR + CRNN label extraction. On 30 paired validation screens, mean `score_parse` was 0.593 with the heuristic and 0.890 with the trained parser. See [per-screen scores](results/parser_validation.json).
- **Workspace & Panel Manager (`window.py`, `controller.py`)**: Maximizes clipped desktop windows, clears obstructing floating panels via `Window -> Close floating panels`, opens hidden vendor panels via `View` menu semantic matching, navigates multi-column docked sidebars with decoy-rejection and scroll-progression guards, and snaps VLM coordinates onto exact YOLOv11m widget centers.
- **Physics-Informed Closed-Loop Control (`physics.py`, `readouts.py`, `controller.py`)**:
  - **SEM autofocus (incoherent SE)**: Multi-stage sharpness sweep maximizing unnormalized Tenengrad + Laplacian variance with quadratic peak interpolation (pass threshold < 5,000 nm absolute defocus).
  - **TEM autofocus (coherent BF phase contrast)**: Three-regime detection distinguishing (a) unstretched green phosphor (`SMARTCAM NATURAL` -> minimize relative RMS contrast `std / mean` inside eroded beam mask), (b) auto-gain-stretched mid-gray `CETA` (`mean < 175, std > 14` -> maximize Tenengrad), and (c) bright-beam `CETA` (`mean >= 175` or `std <= 14` -> minimize Tenengrad), with live polarity self-correction and runaway bounds (pass threshold < 300 nm absolute defocus).
  - **Self-calibrating stage, magnification, and beam-diameter loops**: Measure physical response on click 1 (including live-image beam area/intensity calibration when high-mag illumination washes out HUD text) and support vendor API translation (`run_api_sequence`).

## Multi-Seed Benchmark Results (Official Randomized Suite, `seeds 2026–2031`)

These are **historical development results** from the official harness across multiple controller revisions. They include tuning seeds and cannot estimate the blind score of a single frozen release. Each level includes 276 control tasks and 36 parses. [Raw runs](results/benchmarks) and [recomputed aggregates](results/benchmark_summary.json) include failures. Runtime sums task times and excludes startup.

| Difficulty | Mean Score (± SD) | Range | Parse Score | `tem300` | `tem200` | `sem` | Control Pass Rate | Mean Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Level 2** (target `0.80`) | **`0.947 ± 0.017`** | `0.928 – 0.975` | `0.892` | `0.926` | `0.934` | `0.981` | **263 / 276 (95.3%)** | `1848 s` |
| **Level 1** | **`0.818 ± 0.038`** | `0.769 – 0.881` | `0.886` | `0.714` | `0.821` | `0.918` | **222 / 276 (80.4%)** | `2514 s` |

Level 2 per-task pass rates across all 6 seeds: `open_gun_valve` **36/36 (100%)**, `acquire_image` **36/36 (100%)**, `find_feature` **36/36 (100%)**, `change_magnification` **36/36 (100%)**, `store_image` **36/36 (100%)**, `run_api_sequence` **33/36 (91.7%)**, `maximize_focus` **31/36 (86.1%)**, `change_beam_diameter` **19/24 (79.2%)**.

## Reproduction

```sh
# 1. Environment & unit tests
make setup
make test
make verify-results  # recompute the recorded scores without API calls

# 2. The ZIP includes checkpoints/gui_detector/best.pt. In a source clone,
# copy it from the ZIP or train it with step 3 before evaluation.
# Set CLAUDE_API_KEY in .env or the environment. Benchmarks incur API charges.
make preflight
# Run sequentially because the twins bind fixed ports.
make eval LEVEL=1 SEED=2026
make eval LEVEL=2 SEED=2026

# 3. Optional: retrain YOLOv11m GUI widget detector on disjoint practice seeds (10000..10929)
source scripts/env.sh
.venv/bin/python scripts/collect_gui_dataset.py
labcl-gpu-run --wait 600 .venv/bin/python scripts/train_gui_detector.py

# 4. Summarize evaluation outputs & plot focus physics
.venv/bin/python scripts/summarize_eval.py results/benchmarks/eval-l1-2026-final.json results/benchmarks/eval-l2-2026-final.json --out-fig runs/seed2026.png
.venv/bin/python scripts/plot_focus_physics.py
```

Ensure `CLAUDE_API_KEY` is present in `.env` (or exported in the environment). Recorded development spend through the 12 reported runs was **`$47.58 / $125.00`** (`runs/api_cost_ledger.jsonl`).
