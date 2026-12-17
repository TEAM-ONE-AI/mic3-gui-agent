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
    by_gui_task = defaultdict(list)
    failures = []
    total_sec = 0.0

    for r in runs:
        if r["ok"] is None:
            continue
        val = float(r["ok"])
        by_task[r["task"]].append(val)
        by_gui_task[(r["gui"], r["task"])].append(val)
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
        "score": round(data["score"], 4),
        "parse_score": round(data["parse_score"], 4),
        "per_gui": {k: round(v, 4) for k, v in data["per_gui"].items()},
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

    if len(summaries) >= 1:
        args.out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
        labels = [f"Level {s['level']}\n({Path(s['path']).parent.name})" for s in summaries]
        x = np.arange(len(summaries))
        w = 0.18
        guis = ["tem300", "tem200", "sem"]
        colors = {"tem300": "#2563eb", "tem200": "#7c3aed", "sem": "#059669", "overall": "#111827"}
        for i, g in enumerate(guis):
            vals = [s["per_gui"].get(g, 0.0) for s in summaries]
            bars = ax.bar(x + (i - 1.5) * w, vals, w, label=g.upper(), color=colors[g], alpha=0.88)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ov = [s["score"] for s in summaries]
        bars = ax.bar(x + 1.5 * w, ov, w, label="Overall", color=colors["overall"], alpha=0.92)
        for b, v in zip(bars, ov):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.axhline(0.90, color="#2563eb", linestyle="--", linewidth=1.0, alpha=0.6, label="L1 target (0.90)")
        ax.axhline(0.80, color="#ea580c", linestyle=":", linewidth=1.2, alpha=0.75, label="L2 target (0.80)")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Official Challenge Score", fontsize=10)
        ax.set_title("SCOPE Official Benchmark Performance Across Three Digital Twins", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=3, fontsize=8, loc="lower right")
        plt.tight_layout()
        fig.savefig(args.out_fig, bbox_inches="tight")
        plt.close(fig)
        print("Saved benchmark chart to", args.out_fig)


if __name__ == "__main__":
    main()
