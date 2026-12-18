"""Figures for the 2-page report (docs/report.tex), in the Team One brand style.

Run from the repo root:  .venv/bin/python scripts/make_report_figures.py
Needs the local demo recording (video/demo/source, gitignored) for figure 1.
Writes docs/figures/report_fig1_demo.png and docs/figures/report_fig2_results.png and prints
every number drawn so the captions can be checked against them.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path("video/demo/source")

PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7"
GREEN, GREEN_TINT, GREEN_LIGHT, OCHRE, SLATE = "#1F5A3D", "#DDE7DF", "#5FAE82", "#9A5B12", "#35557A"

for f in list(Path.home().glob(".local/share/fonts/geist/*.otf")) + list(
        Path.home().glob(".local/share/fonts/newsreader/Newsreader16pt-*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": ["Geist", "Newsreader 16pt", "DejaVu Sans"], "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titleweight": "medium",
    "axes.labelcolor": MUTED, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.fontsize": 6.5,
})


def events(gui):
    return [json.loads(r) for r in (SRC / f"{gui}.jsonl").read_text().splitlines()]


def frames(gui, times):
    """Decode the 25 fps recording sequentially; frame i is recording time i / 25 s (as in video/render.py)."""
    want = {round(t * 25): t for t in times}
    cap, i, out = cv2.VideoCapture(str(SRC / f"{gui}.webm")), 0, {}
    while len(out) < len(want):
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"{gui}: missing frames {sorted(set(want) - set(out))}")
        if i in want:
            out[want[i]] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    return out


def corners(ax, box, color, arm=14, lw=0.9):
    x0, y0, x1, y1 = box
    ax_, ay_ = min(arm, (x1 - x0) / 3), min(arm, (y1 - y0) / 3)
    for x, sx in ((x0, 1), (x1, -1)):
        for y, sy in ((y0, 1), (y1, -1)):
            ax.plot([x + sx * ax_, x, x], [y, y, y + sy * ay_], color=color, lw=lw, solid_capstyle="butt")


def label(ax, s):
    ax.set_title(s, loc="left", fontsize=7.5, color=INK, fontweight="medium")


def img_axes(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True), sp.set_color(RULE), sp.set_linewidth(0.6)


# ======================================================================== figure 1: one SEM run
sem = events("sem")
boxes = next(e for e in sem if e["kind"] == "boxes")["boxes"]
hit = next(e for e in sem if e["kind"] == "particles" and e["circles"])
px, py, pr = hit["canvas"][0] + hit["circles"][0][0], hit["canvas"][1] + hit["circles"][0][1], hit["circles"][0][2]
metrics = [e for e in sem if e["kind"] == "metric"]
ends = {e["task"]: e for e in sem if e["kind"] == "end"}
fr = frames("sem", [13.0, 121.0, 165.5, 231.5])
print("fig1: boxes", len(boxes), "parse", round(ends["parse_gui"]["ok"], 3), "particle", round(px, 1), round(py, 1),
      round(pr, 1), "t", hit["t"], "probes", len(metrics), "focus", ends["maximize_focus"]["note"])

fig = plt.figure(figsize=(7.3, 1.3))
gs = fig.add_gridspec(1, 5, width_ratios=[1.6, 0.95, 1.05, 1.0, 1.0], wspace=0.3)
ax = fig.add_subplot(gs[0])
ax.imshow(fr[13.0])
for b in boxes:
    corners(ax, b["bbox"], GREEN_LIGHT, arm=22, lw=0.8)
img_axes(ax)
label(ax, f"(a) first screenshot, {len(boxes)} controls")

ax = fig.add_subplot(gs[1])
c = fr[121.0][round(py) - 60:round(py) + 60, round(px) - 75:round(px) + 75]
ax.imshow(c)
ax.add_patch(plt.Circle((75, 60), pr + 7, fill=False, color=GREEN_LIGHT, lw=1.2))
img_axes(ax)
label(ax, "(b) particle")

ax = fig.add_subplot(gs[2])
v = np.array([m["tenengrad"] for m in metrics])
rel = (v - v.min()) / (v.max() - v.min())
ax.plot(np.arange(1, len(v) + 1), rel, color=GREEN, lw=1.2, marker="o", ms=2.4)
ax.set_xlabel("probe")
ax.set_xticks([1, 5, 9, 13])
ax.set_ylim(-0.05, 1.08)
label(ax, "(c) relative sharpness")

x0, y0 = 620, 330
for k, (t, name, col) in enumerate(((165.5, "(d) before", OCHRE), (231.5, "(e) after", GREEN))):
    ax = fig.add_subplot(gs[3 + k])
    ax.imshow(fr[t][y0:y0 + 300, x0:x0 + 480], interpolation="nearest")
    img_axes(ax)
    label(ax, name)
    ax.text(8, 290, "|Δf| = 39.97 µm" if k == 0 else "|Δf| = 0.158 µm", color=PAPER, fontsize=6.5, va="bottom",
            bbox=dict(boxstyle="square,pad=0.25", fc=col, ec="none"))
fig.savefig(OUT / "report_fig1_demo.png")
plt.close(fig)

# ======================================================================== figure 2: physics + benchmark
semf = json.loads(Path("results/focus/sem.json").read_text())
temf = json.loads(Path("results/focus/tem36.json").read_text())
summ = json.loads(Path("results/benchmark_summary.json").read_text())["levels"]
runs = {lv: [json.loads((Path("results/benchmarks") / f).read_text())["score"] for f in summ[lv]["files"]] for lv in summ}
print("fig2: runs", {k: [round(x, 3) for x in v] for k, v in runs.items()})
print("fig2: means", {k: (round(summ[k]["mean"], 3), round(summ[k]["sample_sd"], 3)) for k in summ})

fig = plt.figure(figsize=(7.3, 1.42))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.05, 1.35], wspace=0.42)


def sweep(ax, x, y, band, xlabel, title, ylab):
    y = np.asarray(y, float)
    r = (y - y.min()) / (y.max() - y.min())
    ax.axvspan(-band, band, color=GREEN_TINT, lw=0)
    ax.axvline(0, color=GREEN, lw=0.6, ls=(0, (3, 2)))
    ax.plot(x, r, color=INK, lw=1.0, marker="o", ms=2.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylab)
    ax.set_ylim(-0.05, 1.08)
    label(ax, title)
    return r


ax = fig.add_subplot(gs[0])
sweep(ax, [e["true_defocus_nm"] / 1e3 for e in semf], [e["tenengrad"] for e in semf], 5, "defocus Δf (µm)",
      "(a) SEM", "sharpness, relative")
ax = fig.add_subplot(gs[1])
xs = np.array([e["true_nm"] / 1e3 for e in temf])
r = sweep(ax, xs, [e["raw_lap_var"] for e in temf], 0.3, "defocus Δf (µm)", "(b) TEM 300 kV, 36 kx", "contrast, relative")
i = int(np.argmin(r))
ax.plot(xs[i], r[i], "o", color=GREEN, ms=3.5)
ax.annotate(f"min. {temf[i]['true_nm']:.0f} nm".replace("-", "−"), (xs[i], r[i]), (xs[i] - 0.4, 0.42), fontsize=6,
            color=GREEN, ha="center", arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.5))
print("fig2: TEM minimum at", temf[i]["true_nm"], "nm")

ax = fig.add_subplot(gs[2])
for k, (lv, col, tgt) in enumerate((("2", GREEN, 0.80), ("1", SLATE, 0.90))):
    yv = 1 - k
    ax.scatter(runs[lv], [yv] * 6, s=12, facecolor=PAPER, edgecolor=col, lw=0.8, zorder=3)
    ax.plot([summ[lv]["mean"]] * 2, [yv - 0.22, yv + 0.22], color=col, lw=1.6)
    ax.plot([tgt] * 2, [yv - 0.3, yv + 0.3], color=OCHRE, lw=0.8, ls=(0, (2, 1.5)))
ax.text(0.80, 1.36, "target", color=OCHRE, fontsize=6, ha="center")
ax.text(0.90, 0.36, "target", color=OCHRE, fontsize=6, ha="center")
ax.set_yticks([1, 0], ["Level 2", "Level 1"])
ax.set_ylim(-0.5, 1.55)
ax.set_xlim(0.74, 1.0)
ax.set_xlabel("official score")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
label(ax, "(c) six runs per level")

ax = fig.add_subplot(gs[3])
tasks = ["open_gun_valve", "acquire_image", "find_feature", "change_magnification", "store_image",
         "run_api_sequence", "maximize_focus", "change_beam_diameter"]
names = ["valve", "acquire", "find feature", "magnification", "store", "API sequence", "focus", "beam diameter"]
yy = np.arange(len(tasks))[::-1]
for k, (lv, col) in enumerate((("2", GREEN), ("1", SLATE))):
    rate = [summ[lv]["controls"][t]["passed"] / summ[lv]["controls"][t]["total"] for t in tasks]
    ax.barh(yy + (0.2 if k == 0 else -0.2), rate, height=0.38, color=col, lw=0, label=f"Level {lv}")
    print(f"fig2: L{lv} pass", {t: f"{summ[lv]['controls'][t]['passed']}/{summ[lv]['controls'][t]['total']}" for t in tasks})
ax.set_yticks(yy, names)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1)
ax.set_xlabel("pass rate")
ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0.0), handlelength=0.8, borderaxespad=0.0)
label(ax, "(d) control tasks")
fig.savefig(OUT / "report_fig2_results.png")
plt.close(fig)
print("wrote", OUT / "report_fig1_demo.png", OUT / "report_fig2_results.png")
