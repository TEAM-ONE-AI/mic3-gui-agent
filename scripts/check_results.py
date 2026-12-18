"""Recompute the official scores from complete random-layout benchmark records."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from mlm3.gui_agent import GUIS, PLACEMENTS, TASKS

ROOT = Path(__file__).resolve().parents[1] / "results"


def check(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = data["runs"]
    level = data["level"]
    seed = int(path.stem.split("-")[2])
    expected = {
        (gui, tuple(placement), 100 * seed + 10 * i + k, task)
        for i, gui in enumerate(GUIS)
        for k, placement in enumerate(PLACEMENTS[:2])
        for task in TASKS if not (gui == "sem" and task == "change_beam_diameter")
    }
    for r in rows:
        key = r["gui"], tuple(r["placement"]), r["layout_seed"], r["task"]
        if (key not in expected or r["layout"] != "random" or r["level"] != level
                or r["ok"] is None or not 0 <= r["ok"] <= 1):
            raise ValueError(f"{path}: unexpected or incomplete row {key}")
        expected.remove(key)
        if r["task"] == "parse_gui":
            m = r["parse"]
            score = m["f1"] * (1 + m["type_acc"] + m["label_acc"]) / 3
            if round(score, 4) != r["ok"]:
                raise ValueError(f"{path}: inconsistent parse score {key}")
    if expected:
        raise ValueError(f"{path}: missing {len(expected)} rows")
    by_gui = {g: mean(float(r["ok"]) for r in rows if r["gui"] == g) for g in GUIS}
    parse = mean(r["ok"] for r in rows if r["task"] == "parse_gui")
    for observed, recorded in [(mean(by_gui.values()), data["score"]), (parse, data["parse_score"]),
                               *((by_gui[g], data["per_gui"][g]) for g in GUIS)]:
        if not math.isclose(observed, recorded, abs_tol=1e-10):
            raise ValueError(f"{path}: expected {recorded}, got {observed}")
    return data


def aggregate(level: int) -> dict:
    paths = sorted((ROOT / "benchmarks").glob(f"eval-l{level}-*.json"))
    if [int(p.stem.split("-")[2]) for p in paths] != list(range(2026, 2032)):
        raise ValueError("Expected exactly one run for each of seeds 2026–2031")
    runs = [check(path) for path in paths]
    tasks = defaultdict(list)
    for result in runs:
        if result["level"] != level:
            raise ValueError("Level mismatch")
        for r in result["runs"]:
            if r["task"] != "parse_gui":
                tasks[r["task"]].append(int(r["ok"]))
    scores = [d["score"] for d in runs]
    return {
        "files": [p.name for p in paths],
        "mean": mean(scores), "sample_sd": stdev(scores),
        "parse_mean": mean(d["parse_score"] for d in runs),
        "mean_task_seconds_per_run": mean(sum(r["seconds"] for r in d["runs"]) for d in runs),
        "per_gui": {g: mean(d["per_gui"][g] for d in runs) for g in GUIS},
        "controls": {k: {"passed": sum(v), "total": len(v)} for k, v in tasks.items()},
    }


if __name__ == "__main__":
    report = {"scope": "Historical development runs across revisions, including tuning seeds",
              "levels": {level: aggregate(level) for level in (1, 2)}}
    print(json.dumps(report, indent=2))
