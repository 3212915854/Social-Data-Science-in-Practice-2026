"""Generate three ICML-style figures for the FINd report.

Run from project root: python scripts/generate_figures.py
Outputs:
  bench/results/figures/length_ablation.png
  bench/results/figures/confusion_matrix.png
  bench/results/figures/robustness.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Journal-style defaults keep all regenerated figures visually consistent.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.3,
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

# Colorblind-friendly palette used across all generated figures.
COLOR_FIND = "#4C72B0"
COLOR_PHASH = "#DD8452"
COLOR_FIND_DARK = "#2F4D7A"
COLOR_PHASH_DARK = "#9C5733"

OUTPUT_DIR = Path("bench/results/figures")
LENGTH_JSON = Path("bench/results/length_ablation/length_ablation.json")
ACCURACY_JSON = Path("bench/results/accuracy_v2/accuracy.json")
ROBUSTNESS_JSON = Path("bench/results/robustness/robustness.json")


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def figure_length_ablation() -> None:
    data = load_json(LENGTH_JSON)

    bits = np.array(sorted(int(k) for k in data["find_bit_lengths"]))
    find_rows = [data["find_bit_lengths"][str(bit)] for bit in bits]
    find_auc = np.array([row["auc"] for row in find_rows])
    find_f1 = np.array([row["best_f1"]["f1"] for row in find_rows])

    phash = data["imagehash_phash_64"]
    phash_auc_64 = phash["auc"]
    phash_f1_64 = phash["best_f1"]["f1"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    ax1 = axes[0]
    ax1.plot(
        bits,
        find_auc,
        marker="o",
        color=COLOR_FIND,
        lw=1.6,
        ms=6,
        label="FINd-fast (truncated)",
    )
    ax1.axhline(
        y=phash_auc_64,
        color=COLOR_PHASH,
        lw=1.4,
        ls="--",
        label="pHash 64-bit reference",
    )
    ax1.set_xticks(bits)
    ax1.set_xlabel("FINd hash length (bits)")
    ax1.set_ylabel("AUC")
    ax1.set_title("(a) Ranking quality (AUC)")
    ax1.set_ylim(0.965, 0.995)
    ax1.legend(loc="lower right", frameon=False)

    ax2 = axes[1]
    ax2.plot(
        bits,
        find_f1,
        marker="o",
        color=COLOR_FIND,
        lw=1.6,
        ms=6,
        label="FINd-fast (truncated)",
    )
    ax2.axhline(
        y=phash_f1_64,
        color=COLOR_PHASH,
        lw=1.4,
        ls="--",
        label="pHash 64-bit reference",
    )
    ax2.set_xticks(bits)
    ax2.set_xlabel("FINd hash length (bits)")
    ax2.set_ylabel("Best F1")
    ax2.set_title("(b) Operating-point quality (best F1)")
    ax2.set_ylim(0.92, 0.995)
    ax2.legend(loc="lower right", frameon=False)

    # Annotate marginal-gain finding between adjacent FINd prefixes.
    for ax, vals in [(ax1, find_auc), (ax2, find_f1)]:
        for left, right, left_val, right_val in zip(
            bits[:-1], bits[1:], vals[:-1], vals[1:], strict=True
        ):
            gain = right_val - left_val
            ax.annotate(
                f"+{gain:.3f}",
                xy=((left + right) / 2, (left_val + right_val) / 2),
                xytext=(0, 0),
                textcoords="offset points",
                fontsize=7.5,
                color=COLOR_FIND_DARK,
                ha="center",
            )

    fig.tight_layout()
    out = OUTPUT_DIR / "length_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Figure 2: Confusion matrix as grouped bars
# ---------------------------------------------------------------------------


def figure_confusion_matrix() -> None:
    data = load_json(ACCURACY_JSON)["algorithms"]

    categories = ["TP", "FP", "TN", "FN"]
    find_cm = data["find_fast"]["best_f1"]["confusion_matrix"]
    phash_cm = data["imagehash_phash"]["best_f1"]["confusion_matrix"]
    find = [find_cm[key.lower()] for key in categories]
    phash = [phash_cm[key.lower()] for key in categories]

    error_categories = ["False positives", "False negatives"]
    find_errors = [find_cm["fp"], find_cm["fn"]]
    phash_errors = [phash_cm["fp"], phash_cm["fn"]]
    n_pairs = sum(find_cm.values())

    x = np.arange(len(categories))
    x_err = np.arange(len(error_categories))
    width = 0.36

    fig, axes = plt.subplots(
        1, 2, figsize=(7.5, 2.8), gridspec_kw={"width_ratios": [1.4, 1.0]}
    )

    # --- Subplot (a): all four categories on log scale ---
    ax1 = axes[0]
    bars1 = ax1.bar(
        x - width / 2,
        find,
        width,
        label="FINd-fast",
        color=COLOR_FIND,
        edgecolor=COLOR_FIND_DARK,
        linewidth=0.6,
    )
    bars2 = ax1.bar(
        x + width / 2,
        phash,
        width,
        label="pHash",
        color=COLOR_PHASH,
        edgecolor=COLOR_PHASH_DARK,
        linewidth=0.6,
    )

    # Numeric labels with horizontal offset to avoid overlap on tall bars.
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(-2, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=7.5,
        )
    for bar in bars2:
        h = bar.get_height()
        ax1.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(2, 2),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=7.5,
        )

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.set_ylabel("Pair count (log scale)")
    ax1.set_title("(a) All categories")
    ax1.set_ylim(1, 3000)

    # --- Subplot (b): error counts only (linear scale; visual zoom) ---
    ax2 = axes[1]
    bars3 = ax2.bar(
        x_err - width / 2,
        find_errors,
        width,
        color=COLOR_FIND,
        edgecolor=COLOR_FIND_DARK,
        linewidth=0.6,
        label="FINd-fast",
    )
    bars4 = ax2.bar(
        x_err + width / 2,
        phash_errors,
        width,
        color=COLOR_PHASH,
        edgecolor=COLOR_PHASH_DARK,
        linewidth=0.6,
        label="pHash",
    )

    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        ax2.annotate(
            f"{int(h):,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax2.set_xticks(x_err)
    ax2.set_xticklabels(error_categories)
    ax2.set_ylabel("Pair count")
    ax2.set_title("(b) Errors only (zoom)")
    ax2.set_ylim(0, 50)

    # Shared legend below both subplots.
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    fig.suptitle(
        f"Confusion matrix at each algorithm's best-F1 threshold (n = {n_pairs:,})",
        y=1.02,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = OUTPUT_DIR / "confusion_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Figure 3: Robustness grouped bar chart
# ---------------------------------------------------------------------------


def figure_robustness() -> None:
    data = load_json(ROBUSTNESS_JSON)

    perturbation_labels = {
        "jpeg_q50": "JPEG q=50",
        "resize_80": "Resize 80%",
        "rotate_5": "Rotate 5 deg",
        "brightness_120": "Brightness 120%",
    }
    perturbations = data["perturbations"]

    medians = data["summary"]["median_normalized_distance"]
    find = [medians["find_fast"][p] for p in perturbations]
    phash = [medians["imagehash_phash"][p] for p in perturbations]
    labels = [perturbation_labels[p] for p in perturbations]

    x = np.arange(len(perturbations))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.5, 2.8))

    bars1 = ax.bar(
        x - width / 2,
        find,
        width,
        label="FINd-fast",
        color=COLOR_FIND,
        edgecolor=COLOR_FIND_DARK,
        linewidth=0.6,
    )
    bars2 = ax.bar(
        x + width / 2,
        phash,
        width,
        label="pHash",
        color=COLOR_PHASH,
        edgecolor=COLOR_PHASH_DARK,
        linewidth=0.6,
    )

    # Numeric labels.
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Median normalized Hamming distance")
    ax.set_title("Robustness to perturbations (n = 100)")
    ax.legend(loc="upper left", frameon=False)
    ax.set_ylim(0, 0.32)

    fig.tight_layout()
    out = OUTPUT_DIR / "robustness.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_length_ablation()
    figure_confusion_matrix()
    figure_robustness()
    print("All report figures generated.")


if __name__ == "__main__":
    main()
