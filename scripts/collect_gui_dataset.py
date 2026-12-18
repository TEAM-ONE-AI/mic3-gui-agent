"""Collect labeled GUI screenshot dataset for parse_gui detector training using official gui_elements(bench).

STRICT SPLIT INTEGRITY:
- Training layout_seeds: 10000..10179
- Validation layout_seeds: 10900..10929
- NEVER touches dev seeds (41, 42) or official benchmark evaluation seeds (2026, 7, 2027, etc.).
- Dataset is stored under data/gui_detector_dataset/ (gitignored).
"""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from mic3.data import resolve_data_dir
from mlm3 import gui_agent as ga

OUT_DIR = resolve_data_dir() / "gui_detector_dataset"
CLASS_NAMES = list(ga.ELEMENT_TYPES)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


class _FastBench:
    """Lightweight Bench wrapper reusing one Playwright browser and HTTP server across many layouts."""

    def __init__(self, page, httpd):
        self.page = page
        self.httpd = httpd
        self.screen = ga.Screen(page)
        self.gui = ""
        self.kind = ""

    def load(self, gui: str, placement: tuple[int, int], layout: str, layout_seed: int, level: int, wait_ms: int = 2400):
        self.gui = gui
        self.kind = ga.GUIS[gui]["kind"]
        title = {"tem300": "TEM twin (300 kV)", "tem200": "TEM twin (200 kV)", "sem": "SEM twin"}[gui]
        url = ga.gui_url(gui, layout, layout_seed, level)
        ga._Desktop.html = (
            ga.DESKTOP % (placement[0], placement[1], ga.WINDOW[0], ga.WINDOW[1], title, url)
        ).encode()
        self.page.goto("http://127.0.0.1:%d/" % self.httpd.server_address[1])
        self.page.wait_for_timeout(wait_ms)

    def frame(self):
        return self.page.frames[1]


def write_yolo_sample(split: str, stem: str, rgb: np.ndarray, elems: list[dict]) -> None:
    img_dir = OUT_DIR / "images" / split
    lbl_dir = OUT_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    h, w = rgb.shape[:2]
    Image.fromarray(rgb).save(img_dir / f"{stem}.jpg", quality=95)

    lines = []
    for e in elems:
        cls_id = CLASS_TO_ID.get(e["type"])
        if cls_id is None:
            continue
        x0, y0, x1, y1 = e["bbox"]
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        xc = (x0 + 0.5 * bw) / w
        yc = (y0 + 0.5 * bh) / h
        nw = bw / w
        nh = bh / h
        xc = min(1.0, max(0.0, xc))
        yc = min(1.0, max(0.0, yc))
        nw = min(1.0, max(0.0, nw))
        nh = min(1.0, max(0.0, nh))
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(10000)

    procs = ga.start_twins(["tem300", "tem200", "sem"])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ga._Desktop)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    val_meta = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": ga.SCREEN[0], "height": ga.SCREEN[1]})
            fb = _FastBench(page, httpd)

            # Warm up all 3 twins so specimens & beam are ready
            for gui in ["tem300", "tem200", "sem"]:
                fb.load(gui, (40, 20), "random", 9999, 1, wait_ms=6000)
                chk = ga.Checker(fb)
                ga.prepare(chk)
                page.wait_for_timeout(1500)
                print(f"Prepared {gui}")

            # Build collection schedule: 180 train (60/GUI) + 30 val (10/GUI)
            plan = []
            train_seed = 10000
            for gui in ["tem300", "tem200", "sem"]:
                vendor_skins = [s for s in ga.LAYOUTS[ga.GUIS[gui]["kind"]] if s != "random"]
                for i in range(60):
                    level = 1 if i < 30 else 2
                    layout = "random" if (i % 6 != 5) else vendor_skins[(i // 6) % len(vendor_skins)]
                    if i % 5 == 0:
                        pl = ga.PLACEMENTS[i % len(ga.PLACEMENTS)]
                    else:
                        pl = (int(rng.integers(-290, 70)), int(rng.integers(0, 75)))
                    plan.append(("train", gui, pl, layout, train_seed, level))
                    train_seed += 1

            val_seed = 10900
            for gui in ["tem300", "tem200", "sem"]:
                for i in range(10):
                    level = 1 if i < 5 else 2
                    pl = ga.PLACEMENTS[i % len(ga.PLACEMENTS)]
                    plan.append(("val", gui, pl, "random", val_seed, level))
                    val_seed += 1

            print(f"Collecting {len(plan)} labeled screenshots (180 train, 30 val)...")
            for idx, (split, gui, pl, layout, lseed, level) in enumerate(plan):
                fb.load(gui, pl, layout, lseed, level, wait_ms=2200)
                rgb = fb.screen.screenshot()
                elems = ga.gui_elements(fb)
                # Ensure iframe actually loaded elements (retry once with longer wait if empty)
                if len(elems) <= 4:
                    page.wait_for_timeout(3000)
                    rgb = fb.screen.screenshot()
                    elems = ga.gui_elements(fb)
                stem = f"{gui}_l{level}_{layout}_s{lseed}"
                write_yolo_sample(split, stem, rgb, elems)
                if split == "val":
                    val_meta.append(
                        {
                            "stem": stem,
                            "image": str((OUT_DIR / "images" / "val" / f"{stem}.jpg").resolve()),
                            "gui": gui,
                            "instrument": ga.GUIS[gui]["kind"],
                            "level": level,
                            "placement": list(pl),
                            "layout_seed": lseed,
                            "truth": elems,
                        }
                    )
                if (idx + 1) % 25 == 0 or idx == len(plan) - 1:
                    print(f"  [{idx + 1}/{len(plan)}] {split} {stem}: {len(elems)} elements")

            browser.close()

        # Write YOLO data.yaml
        yaml_lines = [
            f"path: {OUT_DIR.resolve()}",
            "train: images/train",
            "val: images/val",
            f"nc: {len(CLASS_NAMES)}",
            "names:",
        ]
        for i, nm in enumerate(CLASS_NAMES):
            yaml_lines.append(f"  {i}: {nm}")
        (OUT_DIR / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        (OUT_DIR / "val_truth.json").write_text(json.dumps(val_meta, indent=1), encoding="utf-8")
        print("Dataset collection complete ->", OUT_DIR)
    finally:
        httpd.shutdown()
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
