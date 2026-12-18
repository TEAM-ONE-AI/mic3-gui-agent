# SCOPE: one screenshot-driven agent for three electron-microscope interfaces

Team One's submission to **Microscopy Hackathon 3, Challenge 3.12** (*Universal Agent for GUI Instrument Control*).
SCOPE operates three simulated microscopes through their graphical user interfaces (GUIs), using only screenshots,
mouse and keyboard. It reads controls with a trained detector, asks a vision-language model (VLM) only when text
matching fails, and checks each action against the instrument's readouts or image physics.

The two-page report is in [`docs/SCOPE_Report.pdf`](docs/SCOPE_Report.pdf).

## The task

The challenge harness ([christophys/MLM3_Challenges](https://github.com/christophys/MLM3_Challenges), `gui_agent/`)
shows a randomized, vendor-style GUI for each of three digital twins: a 300 kV TEM (`tem300`), a 200 kV TEM
(`tem200`) and an SEM (`sem`). The twins come from **EDMORE** (Event-Driven Multi-agent Orchestration for Research
Microscopy), the hackathon's desktop app by M. Zhao, M. Kumar, T. Wagner, H. Çelik, A. Gladyshev, S. Shabih and
C. T. Koch ([ben-mengz/EDMORE](https://github.com/ben-mengz/EDMORE)). Its TEM twin simulates a Thermo Fisher Titan 300
or Talos F200X and its SEM twin a ZEISS GeminiSEM 500. `scripts/setup.sh` fetches both repositories at pinned commits.

In Level 1 all panels are docked. In Level 2 some panels float over other controls or open only from a menu. The
agent may not read the page's DOM, call the twin's API or see the scorer. It implements nine functions
(`my_agent.py`): `parse_gui` and eight control tasks (open the gun valve, acquire, find a particle, change
magnification, change the TEM beam diameter, focus, store the image with metadata in the filename, and reproduce a
short vendor API sequence through the GUI).

## How SCOPE works

The code lives in `src/mic3/scope/`.

- **Parsing (`parser.py`, `perception.py`).** A YOLOv11m detector finds buttons, fields, menus and panel title bars;
  RapidOCR reads their labels. We trained the detector on 180 practice screenshots (layout seeds 10000 to 10929,
  disjoint from the 30 validation screens and from all evaluation seeds). The saved checkpoint reaches validation
  mAP@50 0.977 and mAP@50:95 0.948. On the 30 validation screens the mean parse score rises from 0.593 with
  hand-written OpenCV rules to 0.890 ([per-screen scores](results/parser_validation.json)).
- **Finding a control (`controller.py`, `window.py`, `llm.py`).** SCOPE first tries a cached position, then an OCR
  match inside a detected button. If both fail, it sends a screenshot to `claude-sonnet-5-5` (`claude-opus-5-5` from
  the third attempt). The model returns a coordinate or asks to close a floating panel, scroll a column or open a
  panel from the View menu. SCOPE snaps the returned point to the nearest detected box.
- **Closed loops (`readouts.py`, `physics.py`).** Magnification, stage, beam and focus changes repeat until the
  readout or image metric confirms the change. The response is calibrated on the first click. Vendor API call
  strings are parsed into GUI targets and never executed.
- **Focus.** In the SEM, SCOPE maximizes image sharpness (Tenengrad plus Laplacian variance, refined with a quadratic
  fit). In TEM bright field a thin specimen has the least contrast near focus, so maximizing sharpness would leave the
  image microns out of focus. SCOPE therefore picks a metric from the display: relative contrast on the phosphor
  screen and Tenengrad on the camera image. The defocus sweeps behind this choice are in
  [`results/focus`](results/focus).

## Results

Six runs per level on the official randomized suite (seeds 2026 to 2031), each with 6 parses and 46 control tasks.
The runs span several controller revisions, and we fixed failures seen on these seeds, so the numbers describe
development performance rather than a blind score of one frozen release. The [raw runs](results/benchmarks) include
every failure; `make verify-results` recomputes the [summary](results/benchmark_summary.json) from them.

| Level | Score (mean ± SD) | Range | Parse | `tem300` | `tem200` | `sem` | Control tasks passed | Task time per run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2, floating panels (target 0.80) | 0.947 ± 0.017 | 0.928 to 0.975 | 0.892 | 0.926 | 0.934 | 0.981 | 263 / 276 | 1848 s |
| 1, docked panels (target 0.90) | 0.818 ± 0.038 | 0.769 to 0.881 | 0.886 | 0.714 | 0.821 | 0.918 | 222 / 276 | 2514 s |

Level 2 meets its target in every run; Level 1 misses its target in every run. The weakest tasks are the beam
diameter (10/24 on Level 1, 19/24 on Level 2), the API sequence (21/36 and 33/36) and focus (26/36 and 31/36).

## Known limits

- **New layouts.** A final check on one unseen layout per twin ([`results/submission_smoke.json`](results/submission_smoke.json))
  passed the valve, acquisition and storage tasks 9 of 9, but parse scores were 0.92, 0.96 and 0.36 (`tem200`,
  Level 1). One layout per twin is too few to estimate a score.
- **Docked layouts.** Long sidebars hide controls below the visible part of a column, and OCR sometimes matches decoy
  labels in other panels.
- **No completed baseline.** A pure computer-use VLM agent exists (`scripts/pure_cua_baseline.py`), but we stopped
  it early, so we cannot say how much the detector and the closed loops add over a VLM alone.
- **Simulation only.** The twins report true defocus and stage state to the checker. On a live microscope SCOPE's
  own readouts would be the only evidence, and it would need an allow-list of controls and value ranges, operator
  confirmation for valves and high tension, and a log of every action.

## Reproduce

Requires Linux, Python 3.12, [`uv`](https://docs.astral.sh/uv/) and a Claude API key for live runs.

```sh
make setup            # fetch the challenge harness and EDMORE, create .venv, install Chromium
make test             # unit tests, no API calls
make verify-results   # recompute the table above from results/benchmarks
```

The detector weights (`checkpoints/gui_detector/best.pt`) are not in the repository. Train them on practice layouts
(a GPU is recommended); `results/detector.sha256` records the hash of the checkpoint we evaluated.

```sh
source scripts/env.sh
.venv/bin/python scripts/collect_gui_dataset.py
.venv/bin/python scripts/train_gui_detector.py
make validate-parser  # heuristic vs. learned parser on the 30 validation screens
```

Live evaluation calls the Claude API and costs money. Set `CLAUDE_API_KEY` (or `ANTHROPIC_API_KEY`) in `.env` or
the environment. A file-locked ledger (`runs/api_cost_ledger.jsonl`) stops calls at US$125 by default
(`SCOPE_BUDGET_USD` changes it, up to a hard cap of US$150). All development used US$47.85 over 3,608 calls. Run levels one after another because
the twins bind fixed ports.

```sh
make preflight
make eval LEVEL=2 SEED=2026
.venv/bin/python scripts/summarize_eval.py results/benchmarks/*.json
.venv/bin/python scripts/plot_focus_physics.py
```

`scripts/make_report_figures.py` and `docs/report.tex` build the report; figure 1 needs a local demo recording that is
not part of the repository.

## Credits

Team One. The challenge, harness and scorer are by the Microscopy Hackathon 3 organizers; the digital twins are part
of EDMORE (see above). SCOPE uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
[RapidOCR](https://github.com/RapidAI/RapidOCR) and the Claude API.
