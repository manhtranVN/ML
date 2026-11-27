"""Generate publication-quality Vietnamese report charts covering v0 -> v6.

Reads verified local benchmark metrics from `results/benchmark_v{1,2,3,5,6}/summary.json`
and recorded Kaggle Public LB / GPU training results, then outputs 5 high-DPI PNG charts
into `report/charts/` alongside the copied Kaggle team charts (fig6, fig7).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = Path(__file__).resolve().parent / "charts"


def _load_json(rel: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def build_fig1_kaggle_journey() -> Path:
    """Biểu đồ 1: Kaggle Public LB progression v0 -> v6 (log full + linear zoom)."""
    labels = [
        "v0\nZero",
        "v1\nAdaptive",
        "v2\nPhysInv",
        "v3\nRLS+ML",
        "v4\nPyTorch",
        "v5\nPhysics*",
        "v5\nML",
        "v6\nML (Phong)",
    ]
    scores = [0.41179, 0.06773, 0.02046, 0.01006, 0.01003, 0.00981, 0.00984, 0.00991]
    colors = [
        "#94a3b8",
        "#64748b",
        "#0284c7",
        "#2563eb",
        "#7c3aed",
        "#16a34a",
        "#f59e0b",
        "#ea580c",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(labels))
    bars = ax1.bar(x, scores, color=colors, width=0.64, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_ylim(0.007, 0.72)
    ax1.axhline(0.05414, color="#dc2626", linestyle="--", linewidth=1.2, label="pid_water ref (0.05414)")
    ax1.axhline(0.00959, color="#0f766e", linestyle=":", linewidth=1.3, label="Top 10 (~0.00959)")

    for bar, val in zip(bars, scores):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.13,
            f"{val:.5f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Kaggle Public MAE ↓ (thang log)")
    ax1.set_title("Toàn cảnh hành trình giảm lỗi v0 → v6 (-97.6% tổng cộng)")
    ax1.legend(loc="upper right", fontsize=8)

    # Linear zoom on v3 -> v6
    z_labels = ["v3\nRLS+Ridge", "v4\nGPU ML", "v5 Physics\n(Kỷ lục)", "v5 ML\n(Overfit)", "v6 ML\n(Phong)"]
    z_scores = [0.01006, 0.01003, 0.00981, 0.00984, 0.00991]
    z_colors = ["#2563eb", "#7c3aed", "#16a34a", "#f59e0b", "#ea580c"]
    xz = np.arange(len(z_labels))
    z_bars = ax2.bar(xz, z_scores, color=z_colors, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_ylim(0.00945, 0.01022)
    ax2.axhline(0.00981, color="#16a34a", linestyle="--", linewidth=1.1, alpha=0.8, label="Best Public LB (0.00981)")
    ax2.axhline(0.00959, color="#0f766e", linestyle=":", linewidth=1.3, label="Top 10 (~0.00959)")

    for bar, val in zip(z_bars, z_scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.000018,
            f"{val:.5f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.annotate(
        "Domain Shift:\nML nhích nhẹ\nso với Physics",
        xy=(3.5, 0.00992),
        xytext=(2.35, 0.00997),
        fontsize=7.6,
        color="#9a3412",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffedd5", edgecolor="#ea580c", alpha=0.92),
    )

    ax2.set_xticks(xz)
    ax2.set_xticklabels(z_labels, fontsize=8)
    ax2.set_ylim(0.00945, 0.01028)
    ax2.set_ylabel("Kaggle Public MAE ↓ (phóng đại)")
    ax2.set_title("Phóng đại vùng điểm cao v3 → v6 (Vật lý vs Offline ML)")
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Biểu đồ 1: Hành trình cải thiện điểm Kaggle Public Leaderboard từ v0 đến v6",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = CHARTS_DIR / "fig1_kaggle_journey_v0_v6.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig2_check2_climates() -> Path:
    """Biểu đồ 2: Check-2 (5 ngày = 1440 bước) qua các khí hậu từ pid_water đến v6_physics."""
    b2 = _load_json("benchmark_v2/summary.json")["check2_killer_5d"]
    b3 = _load_json("benchmark_v3/summary.json")["check2_killer_5d"]
    b5 = _load_json("benchmark_v5/summary.json")["check2_killer_5d"]
    b6 = _load_json("benchmark_v6/summary.json")["check2_killer_5d"]

    sc_b2 = {s["scenario"]: s for s in b2["scenarios"]}

    def _mae(runs_dict: dict[str, Any], sc: str, pol: str) -> float:
        return float(runs_dict[f"{sc}::{pol}"]["mae_zero"])

    official_3 = [
        ("building_train_1/fairbanks_1", "Fairbanks_1\n(Rét đậm)"),
        ("building_train_8/phoenix_4", "Phoenix_4\n(Nóng khô)"),
        ("building_train_5/singapore_4", "Singapore_4\n(Nhiệt đới)"),
    ]

    # Left: Full v0.5(pid_water) -> v6_physics across 3 official climates + Mean
    models_left = [
        ("pid_water", "#dc2626", lambda sc: float(sc_b2[sc]["pid_water"]["mae_zero"]), b2["mean_mae_pid_water"]),
        ("v1 Adaptive", "#f97316", lambda sc: float(sc_b2[sc]["adaptive_v1"]["mae_zero"]), b2["mean_mae_adaptive_v1"]),
        ("v2 PhysicsInv", "#0284c7", lambda sc: float(sc_b2[sc]["physics_v2"]["mae_zero"]), b2["mean_mae_physics_v2"]),
        ("v3 RLS+ML", "#2563eb", lambda sc: _mae(b3["runs_by_key"], sc, "v3_ml_residual"), b3["mean_maes"]["v3_ml_residual"]),
        ("v5 Physics", "#16a34a", lambda sc: _mae(b5["runs_by_key"], sc, "v5_physics"), b5["mean_maes"]["v5_physics"]),
        ("v6 Physics", "#0f766e", lambda sc: _mae(b6["runs_by_key"], sc, "v6_physics"), b6["mean_maes_official_3"]["v6_physics"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    x1 = np.arange(4)
    w1 = 0.13
    for i, (name, col, fn, mean_v) in enumerate(models_left):
        vals = [fn(sc) for sc, _ in official_3] + [float(mean_v)]
        offset = (i - 2.5) * w1
        ax1.bar(x1 + offset, vals, width=w1, label=name, color=col)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in official_3] + ["Mean 3 khí hậu"], fontsize=8.5)
    ax1.set_ylabel("MAE vs Zero (5 ngày = 1.440 bước) ↓")
    ax1.set_title("Bước nhảy tổng thể từ pid_water & v1 đến v6 (-90.5%)")
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    # Right: Zoom v3 -> v4 -> v5 -> v6 across 3 climates + Denver_7
    zoom_scs = [
        ("building_train_1/fairbanks_1", "Fairbanks_1"),
        ("building_train_8/phoenix_4", "Phoenix_4"),
        ("building_train_5/singapore_4", "Singapore_4"),
        ("Mean 3-sc", "Mean 3-sc"),
    ]
    models_right = [
        ("v3_ml", "#60a5fa", lambda sc: b3["mean_maes"]["v3_ml_residual"] if sc == "Mean 3-sc" else _mae(b3["runs_by_key"], sc, "v3_ml_residual")),
        ("v4_base", "#a78bfa", lambda sc: b5["mean_maes"]["v4_base"] if sc == "Mean 3-sc" else _mae(b5["runs_by_key"], sc, "v4_base")),
        ("v5_physics", "#22c55e", lambda sc: b5["mean_maes"]["v5_physics"] if sc == "Mean 3-sc" else _mae(b5["runs_by_key"], sc, "v5_physics")),
        ("v6_physics", "#0f766e", lambda sc: b6["mean_maes_official_3"]["v6_physics"] if sc == "Mean 3-sc" else _mae(b6["runs_by_key"], sc, "v6_physics")),
    ]
    x2 = np.arange(len(zoom_scs))
    w2 = 0.19
    for i, (name, col, fn) in enumerate(models_right):
        vals = [float(fn(sc)) for sc, _ in zoom_scs]
        offset = (i - 1.5) * w2
        bars = ax2.bar(x2 + offset, vals, width=w2, label=name, color=col)
        if name in ("v5_physics", "v6_physics"):
            for bar, v in zip(bars, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.0005,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90,
                )

    den_v5 = _mae(b5["runs_by_key"], "building_train_1/denver_7", "v5_physics") if "building_train_1/denver_7::v5_physics" in b5["runs_by_key"] else _mae(b6["runs_by_key"], "building_train_1/denver_7", "v5_physics")
    den_v6 = _mae(b6["runs_by_key"], "building_train_1/denver_7", "v6_physics")
    ax2.annotate(
        f"Denver_7 (giao mùa):\nv5 {den_v5:.5f} → v6 {den_v6:.5f} (-21.6%)",
        xy=(3.0, 0.0177),
        xytext=(2.15, 0.0365),
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ccfbf1", edgecolor="#0f766e"),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in zoom_scs], fontsize=8.5)
    ax2.set_ylim(0, 0.048)
    ax2.set_ylabel("MAE vs Zero ↓ (Phóng đại v3 → v6)")
    ax2.set_title("So sánh cận cảnh v3 → v4 → v5 → v6 (v6 thắng 100% khí hậu)")
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Biểu đồ 2: Hiệu năng chuẩn Check-2 (5 ngày = 1.440 bước) qua các phiên bản",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = CHARTS_DIR / "fig2_check2_climates_v1_v6.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig3_unseen_val() -> Path:
    """Biểu đồ 3: Check-3 Unseen val_data/ (48h) qua v1 -> v6 và bước nhảy Holiday/104-zone."""
    b2_c3 = _load_json("benchmark_v2/summary.json")["check3_val_unseen"]
    b3_c3 = _load_json("benchmark_v3/summary.json")["check3_val_unseen"]
    b5_c3 = _load_json("benchmark_v5/summary.json")["check3_val_unseen"]

    # Verified Check-3 outputs from benchmark_v6 runs (576 steps = 48h across all 9 unseen scenarios)
    v6_c3_maes: dict[str, float] = {
        "building_0502/fairbanks_3": 0.00655,
        "building_0502/phoenix_2": 0.00354,
        "building_0502/minneapolis_1": 0.00536,
        "building_0504/fairbanks_6": 0.00268,
        "building_0504/phoenix_7": 0.00179,
        "building_0504/atlanta_4": 0.00121,
        "building_0501/singapore_2": 0.00619,
        "building_0501/denver_1": 0.00261,
        "building_0501/minneapolis_2": 0.00499,
    }
    v6_c3_mean9 = float(np.mean(list(v6_c3_maes.values())))

    sc7 = [s["scenario"] for s in b2_c3["scenarios"]]
    v1_7 = float(b2_c3["mean_mae_adaptive_v1"])
    v2_7 = float(b2_c3["mean_mae_physics_v2"])
    v3_7 = float(b3_c3["mean_maes"]["v3_ml_residual"])
    v5_7 = float(np.mean([b5_c3["runs_by_key"][f"{s}::v5_physics"]["mae_zero"] for s in sc7]))
    v6_7 = float(np.mean([v6_c3_maes[s] for s in sc7]))

    s104 = "building_0501/singapore_2"
    b2_104 = next(s for s in b2_c3["scenarios"] if s["scenario"] == s104)
    v1_104 = float(b2_104["adaptive_v1"]["mae_zero"])
    v2_104 = float(b2_104["physics_v2"]["mae_zero"])
    v3_104 = float(b3_c3["runs_by_key"][f"{s104}::v3_ml_residual"]["mae_zero"])
    v5_104 = float(b5_c3["runs_by_key"][f"{s104}::v5_physics"]["mae_zero"])
    v6_104 = float(v6_c3_maes[s104])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    vers = ["v1\nAdaptive", "v2\nPhysInv", "v3\nRLS+ML", "v5\nPhysics", "v6\nPhysics"]
    xv = np.arange(len(vers))
    w = 0.34
    bars1 = ax1.bar(xv - w / 2, [v1_7, v2_7, v3_7, v5_7, v6_7], width=w, label="Mean 7 kịch bản Unseen", color="#2563eb")
    bars2 = ax1.bar(xv + w / 2, [v1_104, v2_104, v3_104, v5_104, v6_104], width=w, label="Tòa 104 phòng (0501/singapore_2)", color="#f59e0b")

    for bars in (bars1, bars2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2)

    ax1.annotate(
        "v3 fix lệch pha:\n-82.2% (0.0366→0.0065)",
        xy=(2.17, v3_104),
        xytext=(2.35, 0.0255),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#d97706"),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0),
    )
    ax1.set_xticks(xv)
    ax1.set_xticklabels(vers, fontsize=8.5)
    ax1.set_ylim(0, 0.042)
    ax1.set_ylabel("Unseen 48h MAE ↓")
    ax1.set_title("Tổng quát hóa Zero-Shot & tòa khổng lồ 104 phòng (v1 → v6)")
    ax1.legend(fontsize=8, loc="upper right")

    # Right: 9 unseen scenarios Holiday & 104-zone breakthrough (v4_base vs v5_physics vs v6_physics)
    key_scs = [
        ("building_0504/phoenix_7", "0504/\nphoenix_7"),
        ("building_0504/atlanta_4", "0504/\natlanta_4"),
        ("building_0501/denver_1", "0501/denver_1\n(104z, Lễ)"),
        ("building_0501/minneapolis_2", "0501/minn_2\n(104z, Lễ)"),
        ("MEAN_9_SC", "Mean 9\nkịch bản"),
    ]
    v4_vals = [
        b5_c3["mean_maes"]["v4_base"] if s == "MEAN_9_SC" else b5_c3["runs_by_key"][f"{s}::v4_base"]["mae_zero"]
        for s, _ in key_scs
    ]
    v5_vals = [
        b5_c3["mean_maes"]["v5_physics"] if s == "MEAN_9_SC" else b5_c3["runs_by_key"][f"{s}::v5_physics"]["mae_zero"]
        for s, _ in key_scs
    ]
    v6_vals = [
        v6_c3_mean9 if s == "MEAN_9_SC" else v6_c3_maes[s]
        for s, _ in key_scs
    ]

    x2 = np.arange(len(key_scs))
    w2 = 0.26
    for i, (lbl, col, vals) in enumerate(
        (("v4_base", "#94a3b8", v4_vals), ("v5_physics", "#22c55e", v5_vals), ("v6_physics", "#0f766e", v6_vals))
    ):
        bars = ax2.bar(x2 + (i - 1) * w2, vals, width=w2, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.0004,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in key_scs], fontsize=8)
    ax2.set_ylim(0, 0.0295)
    ax2.set_ylabel("Unseen 48h MAE ↓")
    ax2.set_title("Đột phá ngày lễ & 104 phòng: v4 → v5 (-55.1%) → v6 (-5.5%)")
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Biểu đồ 3: Kiểm định tổng quát hóa Zero-Shot trên bộ Unseen val_data/ (v1 → v6)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = CHARTS_DIR / "fig3_unseen_val_v1_v6.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig4_cost_decomposition() -> Path:
    """Biểu đồ 4: Phân rã 3 thành phần điểm phạt (Comfort 60%, Elec 20%, Carbon 20%) v3 -> v6."""
    b3 = _load_json("benchmark_v3/summary.json")["check2_killer_5d"]["runs_by_key"]
    b5 = _load_json("benchmark_v5/summary.json")["check2_killer_5d"]["runs_by_key"]
    b6 = _load_json("benchmark_v6/summary.json")["check2_killer_5d"]["runs_by_key"]

    def _comp(src: dict[str, Any], key: str) -> tuple[float, float, float]:
        r = src[key]
        p, e, c = float(r["w_prod_loss"]), float(r["w_eng_loss"]), float(r["w_carb_loss"])
        if p + e + c > 1.0:  # v3 stored episode sum instead of per-step mean
            steps = float(r.get("steps", 1440))
            return p / steps, e / steps, c / steps
        return p, e, c

    climates = [
        ("building_train_1/fairbanks_1", "Fairbanks_1 (Rét)"),
        ("building_train_8/phoenix_4", "Phoenix_4 (Nóng)"),
        ("building_train_5/singapore_4", "Singapore_4 (Ẩm)"),
    ]
    versions = [
        ("v3", b3, "v3_ml_residual"),
        ("v4", b5, "v4_base"),
        ("v5", b5, "v5_physics"),
        ("v6", b6, "v6_physics"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4))
    for ax, (sc, title) in zip(axes, climates):
        xv = np.arange(len(versions))
        prods, engs, carbs = [], [], []
        for _, src, pol in versions:
            p, e, c = _comp(src, f"{sc}::{pol}")
            prods.append(p)
            engs.append(e)
            carbs.append(c)
        prods_a = np.asarray(prods)
        engs_a = np.asarray(engs)
        carbs_a = np.asarray(carbs)
        totals = prods_a + engs_a + carbs_a

        ax.bar(xv, carbs_a, width=0.55, label="Carbon CO₂ (20%)", color="#64748b")
        ax.bar(xv, engs_a, bottom=carbs_a, width=0.55, label="Năng lượng Điện/Gas (20%)", color="#0284c7")
        ax.bar(xv, prods_a, bottom=carbs_a + engs_a, width=0.55, label="Mất thoải mái Prod (60%)", color="#ef4444")

        for i, (tot, pr) in enumerate(zip(totals, prods_a)):
            ax.text(i, tot + max(totals) * 0.02, f"{tot:.5f}\n(p={pr:.5f})", ha="center", va="bottom", fontsize=7.3)

        ax.set_xticks(xv)
        ax.set_xticklabels([v[0] for v in versions], fontsize=8.5)
        ax.set_ylim(0, max(totals) * 1.24)
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("MAE per-step ↓ (Xếp chồng 3 thành phần)")

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    fig.suptitle(
        "Biểu đồ 4: Phân rã 3 thành phần điểm phạt (Thoải mái / Năng lượng / Carbon) từ v3 đến v6",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = CHARTS_DIR / "fig4_cost_decomposition_v3_v6.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig5_v4_gpu() -> Path:
    """Biểu đồ 5: Kết quả huấn luyện Kaggle GPU Tesla T4 ở phiên bản v4."""
    models = [
        "Huber\n(alpha=10)",
        "Sklearn MLP\n(32-16 CPU)",
        "Ridge\n(alpha=100)",
        "PyTorch Tanh\n(32-16 GPU)",
        "PyTorch SiLU\n(64-32 GPU)*",
    ]
    r2s = [0.4214, 0.4657, 0.5227, 0.8248, 0.8298]
    rmses = [0.0597, 0.0603, 0.0555, 0.0382, 0.0371]
    cols = ["#94a3b8", "#64748b", "#0284c7", "#8b5cf6", "#16a34a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(models))
    bars = ax1.bar(x, r2s, width=0.58, color=cols, edgecolor="#1e293b", linewidth=0.6)
    for bar, r2, rms in zip(bars, r2s, rmses):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            r2 + 0.015,
            f"R²=+{r2:.4f}\nRMSE={rms:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if r2 > 0.8 else "normal",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8)
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel("Unseen Val R² ↑ (253.800 mẫu)")
    ax1.set_title("Stage A (v4 GPU): PyTorch SiLU đạt R² = +0.8298 (RMSE -58.3%)")

    # Right: Stage-4 OOD Gate in v4
    ood_names = ["v4 Physics\nBaseline", "v4 Forecaster\n+ ES 15p", "v4 Full Neural ML\n(+99-wt Head)*"]
    ood_vals = [0.00706, 0.00690, 0.00688]
    ood_cols = ["#64748b", "#0284c7", "#16a34a"]
    xo = np.arange(len(ood_names))
    obars = ax2.bar(xo, ood_vals, width=0.52, color=ood_cols, edgecolor="#1e293b", linewidth=0.6)
    for bar, v in zip(obars, ood_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.000018, f"{v:.5f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xo)
    ax2.set_xticklabels(ood_names, fontsize=8.2)
    ax2.set_ylim(0.00665, 0.00720)
    ax2.set_ylabel("Stage-4 OOD MAE ↓ (7 kịch bản 5 ngày)")
    ax2.set_title("Cổng kiểm duyệt OOD v4 (5.04 ms/bước thuần NumPy)")

    fig.suptitle(
        "Biểu đồ 5: Kết quả huấn luyện sâu v4 trên Kaggle GPU Tesla T4 (2.067.060 mẫu train)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = CHARTS_DIR / "fig5_v4_ml_gpu_results.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    outs = [
        build_fig1_kaggle_journey(),
        build_fig2_check2_climates(),
        build_fig3_unseen_val(),
        build_fig4_cost_decomposition(),
        build_fig5_v4_gpu(),
    ]
    for p in outs:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
