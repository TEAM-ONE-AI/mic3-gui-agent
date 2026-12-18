"""Summarize official mlm3.gui_agent result.json files into clean markdown tables, stats, and benchmark charts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def summarize_result(res_path: Path) -> dict:
    data = json.loads(res_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    by_task = defaultdict(list)
    failures = []
    total_sec = 0.0

    for r in runs:
        if r["ok"] is None:
            continue
        val = float(r["ok"])
        by_task[r["task"]].append(val)
        total_sec += float(r.get("seconds", 0.0))
        if r["task"] != "parse_gui" and not r["ok"]:
            failures.append(
                {
                    "gui": r["gui"],
                    "placement": r["placement"],
                    "layout_seed": r["layout_seed"],
                    "task": r["task"],
                    "arg": r["arg"],
                    "note": r["note"],
                    "error": r["error"],
                }
            )

    return {
        "level": data["level"],
        "score": data["score"],
        "parse_score": round(data["parse_score"], 4),
        "per_gui": {k: v for k, v in data["per_gui"].items()},
        "per_task": {k: round(float(np.mean(v)), 4) for k, v in by_task.items()},
        "total_seconds": round(total_sec, 1),
        "n_rows": len(runs),
        "failures": failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_jsons", nargs="+", type=Path)
    ap.add_argument("--out-fig", type=Path, default=Path("results/figures/benchmark_summary.png"))
    args = ap.parse_args()

    summaries = []
    for p in args.result_jsons:
        s = summarize_result(p)
        s["path"] = str(p)
        summaries.append(s)
        print(f"\n=== {p} (Level {s['level']}) ===")
        print(f"Overall: {s['score']:.3f} | Parse: {s['parse_score']:.3f} | Runtime: {s['total_seconds']:.1f}s")
        print("Per GUI:", s["per_gui"])
        print("Per Task:", s["per_task"])
        if s["failures"]:
            print(f"Failures ({len(s['failures'])}):")
            for f in s["failures"]:
                print(" ", f)

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    levels = sorted({s["level"] for s in summaries})
    fig, axes = plt.subplots(1, len(levels), figsize=(5.6 * len(levels), 4.1), dpi=180, squeeze=False)
    for ax, level in zip(axes[0], levels):
        group = [s for s in summaries if s["level"] == level]
        categories = ["tem300", "tem200", "sem", "overall"]
        colors = ["#2563eb", "#7c3aed", "#059669", "#111827"]
        for i, (name, color) in enumerate(zip(categories, colors)):
            scores = [s["score"] if name == "overall" else s["per_gui"][name] for s in group]
            avg = np.mean(scores)
            ax.barh(i, avg, height=0.56, color=color, alpha=0.87)
            ax.text(1.16, i, f"{avg:.3f}", va="center", ha="right", fontsize=10, weight="bold")
            if len(scores) > 1:
                ax.scatter(scores, i + np.linspace(-0.18, 0.18, len(scores)), s=18,
                           color="white", edgecolor="#172554", linewidth=0.75, zorder=3)
        ax.set_yticks(range(4), ["TEM 300", "TEM 200", "SEM", "Overall"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.18)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_title(f"Level {level}  ·  {len(group)} {'run' if len(group) == 1 else 'runs'}", loc="left", weight="bold", pad=12)
    fig.suptitle("SCOPE   /   Randomized GUI benchmark", x=0.025, ha="left", weight="bold", fontsize=15)
    note = "Bars show the mean. Dots show individual runs across development revisions."
    fig.text(0.025, 0.025, note if len(summaries) > len(levels) else "Scores from the selected runs.", fontsize=9)
    fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.98))
    fig.savefig(args.out_fig, bbox_inches="tight")
    plt.close(fig)
    print("Saved benchmark chart to", args.out_fig)


if __name__ == "__main__":
    main()
