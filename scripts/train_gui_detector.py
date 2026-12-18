"""Train YOLOv11m GUI widget detector on A100 GPU and run paired score_parse ablation on held-out val split."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from mic3.data import resolve_data_dir
from mlm3.gui_agent import score_parse
from mic3.scope.parser import _parse_heuristic, _parse_with_learned_detector
from mic3.scope.perception import run_ocr

DATA_YAML = resolve_data_dir() / "gui_detector_dataset/data.yaml"
VAL_TRUTH = DATA_YAML.with_name("val_truth.json")
CKPT_DIR = Path("checkpoints/gui_detector")
RUN_DIR = Path("runs/gui_detector_train")


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolo11m.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=60,
        imgsz=1280,
        batch=8,
        device=0,
        project=str(RUN_DIR.resolve()),
        name="yolo11m_1280",
        exist_ok=True,
        # GUI screenshots are axis-aligned and upright: disable flips, rotations, and mosaic
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        mosaic=0.0,
        mixup=0.0,
        translate=0.12,
        scale=0.18,
        hsv_h=0.015,
        hsv_s=0.25,
        hsv_v=0.25,
        patience=15,
        workers=4,
    )

    best_src = RUN_DIR / "yolo11m_1280" / "weights" / "best.pt"
    best_dst = CKPT_DIR / "best.pt"
    shutil.copy2(best_src, best_dst)
    print(f"\nCopied best detector checkpoint to {best_dst}")

    # Paired ablation on held-out 30 validation screens (disjoint seeds 10900..10929)
    val_items = json.loads(VAL_TRUTH.read_text(encoding="utf-8"))
    # Reload parser module's learned detector fresh
    import mic3.scope.parser as parser_mod

    parser_mod._LEARNED_MODEL = YOLO(str(best_dst))
    parser_mod._LEARNED_MODEL_CHECKED = True

    heur_scores, det_scores = [], []
    by_level = {1: ([], []), 2: ([], [])}
    by_gui = {g: ([], []) for g in ("tem300", "tem200", "sem")}

    for item in val_items:
        rgb = np.asarray(Image.open(item["image"]).convert("RGB"))
        spans = run_ocr(rgb, min_score=0.40)
        info = {"instrument": item["instrument"], "level": item["level"]}
        truth = item["truth"]

        p_h = _parse_heuristic(rgb, info, spans)
        m_h = score_parse(p_h, truth)

        p_d = _parse_with_learned_detector(rgb, spans)
        m_d = score_parse(p_d, truth)

        heur_scores.append(m_h["score"])
        det_scores.append(m_d["score"])
        by_level[item["level"]][0].append(m_h["score"])
        by_level[item["level"]][1].append(m_d["score"])
        by_gui[item["gui"]][0].append(m_h["score"])
        by_gui[item["gui"]][1].append(m_d["score"])

    report = {
        "n_val": len(val_items),
        "heuristic_mean_parse_score": round(float(np.mean(heur_scores)), 4),
        "yolo11m_ocr_mean_parse_score": round(float(np.mean(det_scores)), 4),
        "paired_delta": round(float(np.mean(det_scores) - np.mean(heur_scores)), 4),
        "by_level": {
            str(lv): {
                "heuristic": round(float(np.mean(hs)), 4),
                "yolo11m_ocr": round(float(np.mean(ds)), 4),
            }
            for lv, (hs, ds) in by_level.items()
        },
        "by_gui": {
            g: {
                "heuristic": round(float(np.mean(hs)), 4),
                "yolo11m_ocr": round(float(np.mean(ds)), 4),
            }
            for g, (hs, ds) in by_gui.items()
        },
    }
    (CKPT_DIR / "ablation_val.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Paired parse_gui Ablation (30 held-out val screens) ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
