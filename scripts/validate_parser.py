"""Re-score the same practice screenshots with the classical and trained GUI parsers."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from mic3.data import resolve_data_dir
from mic3.scope.parser import _get_learned_detector, _parse_heuristic, parse_gui_screenshot
from mic3.scope.perception import run_ocr
from mlm3.gui_agent import score_parse


def main() -> None:
    dataset = resolve_data_dir() / "gui_detector_dataset"
    items = json.loads((dataset / "val_truth.json").read_text())
    train = {int(p.stem.rsplit("_s", 1)[1]) for p in (dataset / "images/train").glob("*.jpg")}
    val = {item["layout_seed"] for item in items}
    if len(train) != 180 or len(val) != len(items) or len(val) != 30 or train & val:
        raise ValueError("Expected 180 training and 30 distinct validation layouts without overlap")
    if _get_learned_detector() is None:
        raise RuntimeError("The paired comparison requires trained weights")
    rows = []
    for item in items:
        path = dataset / "images/val" / (item["stem"] + ".jpg")
        rgb = np.asarray(Image.open(path).convert("RGB"))
        info = {k: item[k] for k in ("instrument", "level")}
        baseline = _parse_heuristic(rgb, info, run_ocr(rgb, min_score=0.25))
        learned = parse_gui_screenshot(rgb, info)
        rows.append({
            "screen": item["stem"],
            "heuristic": score_parse(baseline, item["truth"])["score"],
            "learned": score_parse(learned, item["truth"])["score"],
        })
    report = {key: mean(r[key] for r in rows) for key in ("heuristic", "learned")}
    print(report)
    out = Path("results/parser_validation.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"mean": report, "screens": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
