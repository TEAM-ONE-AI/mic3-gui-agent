"""Generate 3-panel publication-quality focus physics figure:
(A) SEM incoherent SE imaging (sharpness peak at 0 µm),
(B) TEM 300 kV Ceta coherent phase contrast at 36 kx (Fresnel-fringe minimum at 0 nm),
(C) TEM 300 kV high-magnification (190 kx) envelope damping of 3x3 Laplacian vs strictly monotonic Tenengrad/RMS contrast.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def norm01(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min() + 1e-12)


def main() -> None:
    sem_path = Path("runs/practice_explore/explore_summary.json")
    tem36_path = Path("runs/physics_study/tem300_ceta_physics.json")
    tem190_path = Path("runs/practice_l1_highmag/tem300_190kx_sweep.json")
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    sem_data = json.loads(sem_path.read_text(encoding="utf-8"))["focus_sweeps"]["sem"]
    tem36 = json.loads(tem36_path.read_text(encoding="utf-8"))
    tem190 = json.loads(tem190_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=200)

    # --- Panel A: SEM ---
    ax = axes[0]
    df_sem = np.array([r["true_defocus_nm"] / 1000.0 for r in sem_data])
    ax.axvspan(-5.0, 5.0, color="#10b981", alpha=0.14, label="Pass zone (|Δf| < 5 µm)")
    ax.axvline(0.0, color="#059669", linestyle="--", linewidth=1.2)
    ax.plot(df_sem, norm01(np.array([r["tenengrad"] for r in sem_data])), "o-", color="#2563eb", lw=2.0, ms=4.5, label="Tenengrad sharpness")
    ax.plot(df_sem, norm01(np.array([r["lap_var"] for r in sem_data])), "s-", color="#7c3aed", lw=1.7, ms=3.8, label="Laplacian variance")
    ax.plot(df_sem, norm01(np.array([r["fft_high"] for r in sem_data])), "^--", color="#0891b2", lw=1.4, ms=3.8, label="FFT high-freq power")
    ax.plot(df_sem, norm01(np.array([r["std"] for r in sem_data])), "x:", color="#dc2626", lw=1.4, ms=4.2, label="Global RMS std (misleading)")
    ax.set_title("(A) SEM · Incoherent SE Imaging\nSharpness Maximizes at Δf = 0 µm", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("True Defocus Δf (µm)", fontsize=9.5)
    ax.set_ylabel("Normalized Metric (0–1)", fontsize=9.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # --- Panel B: TEM 300 kV Ceta (36 kx) ---
    ax2 = axes[1]
    df_t36 = np.array([r["true_nm"] for r in tem36])
    lap36 = np.array([r["raw_lap_var"] for r in tem36]) / 1e8
    ax2.axvspan(-300.0, 300.0, color="#10b981", alpha=0.14, label="Pass zone (|Δf| < 300 nm)")
    ax2.axvline(0.0, color="#059669", linestyle="--", linewidth=1.2)
    ax2.plot(df_t36, lap36, "o-", color="#ea580c", lw=2.2, ms=4.5, label="Ceta Laplacian var (×10⁸)")
    ax2.annotate(
        "Fresnel fringes vanish\n(Gaussian focus ≈ 0 nm)",
        xy=(0, lap36[np.argmin(np.abs(df_t36))]),
        xytext=(-2700, 3.65),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color="#065f46",
    )
    ax2.annotate(
        "Max-contrast fails\n(Δf → ±3 µm)",
        xy=(2950, lap36[-1]),
        xytext=(500, 5.15),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8.0,
        color="#991b1b",
    )
    ax2.set_title("(B) TEM 300 kV (36 kx) · Coherent BF\nPhase Contrast Minimizes at Δf = 0 nm", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("True Defocus Δf (nm)", fontsize=9.5)
    ax2.set_ylabel("Raw Ceta Laplacian Variance (×10⁸)", fontsize=9.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    # --- Panel C: TEM 300 kV High-Mag (190 kx) Envelope Turnover ---
    ax3 = axes[2]
    df_t190 = np.array([r["true_nm"] for r in tem190])
    lap190 = norm01(np.array([r["lap_var"] for r in tem190]))
    ten190 = norm01(np.array([r["tenengrad"] for r in tem190]))
    std190 = norm01(np.array([r["std"] for r in tem190]))
    ax3.axvspan(-300.0, 300.0, color="#10b981", alpha=0.14, label="Pass zone (|Δf| < 300 nm)")
    ax3.axvline(0.0, color="#059669", linestyle="--", linewidth=1.2)
    ax3.plot(df_t190, ten190, "o-", color="#2563eb", lw=2.1, ms=4.5, label="Tenengrad (monotonic!)")
    ax3.plot(df_t190, std190, "s--", color="#059669", lw=1.8, ms=4.0, label="RMS std (monotonic!)")
    ax3.plot(df_t190, lap190, "^:", color="#dc2626", lw=1.9, ms=4.5, label="3×3 Laplacian (turns over >2 µm!)")
    ax3.annotate(
        "Envelope turnover\n(fools 3×3 Laplacian)",
        xy=(3003, lap190[-1]),
        xytext=(550, 0.52),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8.0,
        color="#991b1b",
    )
    ax3.set_title("(C) TEM 300 kV (190 kx) · Envelope Effect\nTenengrad + RMS Stay Monotonic to ±3 µm", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("True Defocus Δf (nm)", fontsize=9.5)
    ax3.set_ylabel("Normalized Contrast (0–1)", fontsize=9.5)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    plt.tight_layout()
    out_png = out_dir / "focus_physics_sem_vs_tem.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("Saved 3-panel physics figure to", out_png)


if __name__ == "__main__":
    main()
