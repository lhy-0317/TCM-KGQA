"""Generate publication-quality Chinese evaluation & ablation figures."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_ablation_bar(summary: dict[str, Any], out_path: Path) -> Path:
    configs = summary["configs"]
    labels = [c["label"].replace(" (", "\n(") for c in configs]
    acc = [c["metrics"]["accuracy"] for c in configs]
    contra = [c["metrics"]["contraindication_accuracy"] for c in configs]
    cit_f1 = [c["metrics"]["citation_f1"] for c in configs]
    halluc = [c["metrics"]["hallucination_rate"] for c in configs]

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
    b1 = ax.bar(x - 1.5 * width, acc, width, label="综合准确率 (%)", color="#2b6cb0")
    b2 = ax.bar(x - 0.5 * width, contra, width, label="禁忌多跳准确率 (%)", color="#2f855a")
    b3 = ax.bar(x + 0.5 * width, cit_f1, width, label="引用 F1 (%)", color="#d69e2e")
    b4 = ax.bar(x + 1.5 * width, halluc, width, label="幻觉率 (% ↓)", color="#c53030")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("百分比 (%)", fontsize=11)
    ax.set_title("TCM-GraphRAG 各阶段消融实验核心指标对比", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_ablation_radar(summary: dict[str, Any], out_path: Path) -> Path:
    configs = summary["configs"]
    axes_names = ["综合准确率", "禁忌多跳", "OOD 拒识", "引用 F1", "忠实度(100-幻觉)"]
    n_vars = len(axes_names)
    angles = np.linspace(0, 2 * math.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"polar": True}, dpi=200)
    colors = ["#718096", "#3182ce", "#805ad5", "#dd6b20", "#2f855a", "#d53f8c"]

    for idx, cfg in enumerate(configs):
        m = cfg["metrics"]
        vals = [
            m["accuracy"],
            m["contraindication_accuracy"],
            m["refusal_accuracy"],
            m["citation_f1"],
            max(0.0, 100.0 - m["hallucination_rate"]),
        ]
        vals += vals[:1]
        col = colors[idx % len(colors)]
        ax.plot(angles, vals, linewidth=2, label=cfg["label"], color=col)
        ax.fill(angles, vals, alpha=0.08, color=col)

    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), axes_names, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("多维度能力雷达图对比", fontsize=13, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_recall_curve(curve_data: dict[str, dict[str, float]], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    styles = {
        "Vector": ("o--", "#3182ce", "纯向量检索 (Dense Vector)"),
        "BM25": ("s:", "#dd6b20", "中医词典 BM25 检索"),
        "Hybrid": ("^-", "#2f855a", "Hybrid GraphRAG (RRF + KG + Rerank)"),
    }
    for key, (fmt, color, label) in styles.items():
        if key not in curve_data:
            continue
        ks = sorted((int(k) for k in curve_data[key].keys()))
        vals = [curve_data[key][str(k)] for k in ks]
        ax.plot(ks, vals, fmt, color=color, linewidth=2.2, markersize=6, label=label)

    ax.set_xlabel("Top-K", fontsize=11)
    ax.set_ylabel("文档召回率 Recall@K (%)", fontsize=11)
    ax.set_title("不同检索策略在 Top-K 下的召回率曲线对比", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_training_loss(train_log: dict[str, Any], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=200)
    steps = train_log.get("steps", [])
    epochs = train_log.get("epochs_summary", [])

    if steps:
        sx = [s["step"] for s in steps]
        sy = [s["train_loss"] for s in steps]
        ax.plot(sx, sy, "-", color="#3182ce", alpha=0.7, label="Train Loss (Step)")

    if epochs:
        # Plot epoch validation loss aligned to steps if steps exist, else epoch axis
        if steps:
            step_max = steps[-1]["step"]
            n_ep = len(epochs)
            ex = [e["epoch"] * (step_max / max(1, n_ep)) for e in epochs]
        else:
            ex = [e["epoch"] for e in epochs]
        ey = [e["val_loss"] for e in epochs]
        ax.plot(ex, ey, "o-", color="#e53e3e", linewidth=2, markersize=7, label="Validation Loss (Epoch)")

    raw_model = str(train_log.get("model_name", "Qwen3.5"))
    display_model = (
        Path(raw_model).name
        if ("/" in raw_model or "\\" in raw_model) and not raw_model.startswith("Qwen/")
        else raw_model
    )
    ax.set_xlabel("训练步数 / 轮次", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title(f"QLoRA 微调损失曲线 ({display_model})", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path) -> list[Path]:
    """Generate all available charts from JSON artifacts in `results_dir`."""
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    summary_file = results_dir / "ablation_summary.json"
    if summary_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = json.load(f)
        generated.append(plot_ablation_bar(summary, fig_dir / "ablation_metrics_bar.png"))
        generated.append(plot_ablation_radar(summary, fig_dir / "ablation_radar.png"))

    curve_file = results_dir / "retrieval_recall_curve.json"
    if curve_file.exists():
        with open(curve_file, "r", encoding="utf-8") as f:
            curve = json.load(f)
        generated.append(plot_recall_curve(curve, fig_dir / "retrieval_recall_curve.png"))

    train_log_file = results_dir / "train_log.json"
    if train_log_file.exists():
        with open(train_log_file, "r", encoding="utf-8") as f:
            tlog = json.load(f)
        generated.append(plot_training_loss(tlog, fig_dir / "training_loss_curve.png"))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot evaluation and training curves.")
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()

    settings = load_settings()
    rdir = Path(args.results_dir) if args.results_dir else settings.paths.results_dir
    figs = generate_all_figures(rdir)
    print(f"[Plot] Generated {len(figs)} figures:")
    for p in figs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
