"""
Visualization script:
  - Figure 1: Architecture diagram (schematic)
  - Figure 2: Bar chart of method comparison
  - Figure 3: Ablation study bar chart
  - Figure 4: Parameter sensitivity line plots
  - Figure 5 (optional): Feature attention heatmap or t-SNE
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

from config import PLOTS_DIR, METRICS

sns.set_style("whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 300


def save_fig(name):
    path = os.path.join(PLOTS_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=300, format="png")
    plt.close()
    print(f"Saved plot: {path}")


# =============================================================================
# Figure 1: AFS-GN Architecture Diagram
# =============================================================================

def draw_architecture():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Helper to draw boxes
    def box(x, y, w, h, text, color="#E8F4FD"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                              facecolor=color, edgecolor="#333", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, wrap=True)

    # Input
    box(0.2, 2.2, 1.4, 1.6, "Raw Network\nFeatures", "#FFF2CC")

    # Arrow
    ax.annotate("", xy=(1.8, 3.0), xytext=(1.6, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # Feature Projection
    box(1.8, 2.2, 1.6, 1.6, "Feature\nProjection\n(1 -> hidden)", "#E8F4FD")

    # Arrow
    ax.annotate("", xy=(3.6, 3.0), xytext=(3.4, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # Adaptive Feature Selection (Attention)
    box(3.6, 2.2, 1.8, 1.6, "Adaptive Feature\nSelection\n(Multi-Head Attn)", "#D5E8D4")

    # Arrow
    ax.annotate("", xy=(5.6, 3.0), xytext=(5.4, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # GCN Layers
    box(5.6, 2.2, 1.6, 1.6, "GCN Layers\n(Graph Conv)", "#F8CECC")

    # Arrow
    ax.annotate("", xy=(7.4, 3.0), xytext=(7.2, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # Global Pooling
    box(7.4, 2.2, 1.4, 1.6, "Global\nMean Pooling", "#E1D5E7")

    # Arrow
    ax.annotate("", xy=(9.0, 3.0), xytext=(8.8, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # Classifier
    box(9.0, 2.2, 1.6, 1.6, "MLP\nClassifier", "#FFE6CC")

    # Arrow
    ax.annotate("", xy=(10.8, 3.0), xytext=(10.6, 3.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    # Output
    box(10.8, 2.2, 1.0, 1.6, "Output\n(Normal/\nAttack)", "#F5F5F5")

    # Feature Graph (side annotation)
    ax.text(6.4, 4.3, "Feature Correlation Graph (D x D)", ha="center", fontsize=9, color="#555")
    ax.annotate("", xy=(6.4, 4.1), xytext=(6.4, 3.9),
                arrowprops=dict(arrowstyle="->", color="#666", lw=1.0, ls="--"))

    ax.set_title("Figure 1: AFS-GN Architecture Overview", fontsize=13, fontweight="bold", pad=15)
    save_fig("figure1_architecture.png")


# =============================================================================
# Figure 2: Comparison Bar Chart
# =============================================================================

def draw_comparison(results_summary, dataset_name, metric="Accuracy"):
    """
    results_summary: dict {model_name: {"mean": v, "ci_lower": l, "ci_upper": u, "std": s}}
    """
    models = list(results_summary.keys())
    means = [results_summary[m]["mean"] for m in models]
    stds = [results_summary[m]["std"] for m in models]

    colors = sns.color_palette("husl", len(models))
    # Highlight AFS-GN
    bar_colors = ["#E74C3C" if m == "AFS-GN" else colors[i] for i, m in enumerate(models)]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors, edgecolor="#333", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f"Figure 2: Method Comparison on {dataset_name} ({metric})", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)

    # Add value labels on bars
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_fig(f"figure2_comparison_{dataset_name}_{metric}.png")


# =============================================================================
# Figure 3: Ablation Study
# =============================================================================

def draw_ablation(ablation_summary, dataset_name, metric="Accuracy"):
    """
    ablation_summary: dict {config_name: {"mean": v, "std": s}}
    """
    configs = list(ablation_summary.keys())
    means = [ablation_summary[c]["mean"] for c in configs]
    stds = [ablation_summary[c]["std"] for c in configs]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(configs))
    colors = ["#27AE60" if c == "full" else "#3498DB" for c in configs]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#333", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f"Figure 3: Ablation Study on {dataset_name} ({metric})", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_fig(f"figure3_ablation_{dataset_name}_{metric}.png")


# =============================================================================
# Figure 4: Parameter Sensitivity
# =============================================================================

def draw_sensitivity(sensitivity_results, param_name, dataset_name, metric="Accuracy"):
    """
    sensitivity_results: list of dicts with "param_value" and metrics
    """
    values = sorted({r["param_value"] for r in sensitivity_results})
    means = []
    stds = []
    for v in values:
        # Group by param value (though usually one per value)
        subset = [r[metric] for r in sensitivity_results if r["param_value"] == v]
        means.append(np.mean(subset))
        stds.append(np.std(subset, ddof=1) if len(subset) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(values, means, marker="o", color="#E74C3C", linewidth=2, markersize=7, label="Mean")
    ax.fill_between(values, np.array(means) - np.array(stds), np.array(means) + np.array(stds),
                    alpha=0.2, color="#E74C3C")

    ax.set_xlabel(param_name, fontsize=11)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f"Figure 4: Sensitivity of {param_name} on {dataset_name} ({metric})", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(f"figure4_sensitivity_{dataset_name}_{param_name}_{metric}.png")


# =============================================================================
# Figure 5 (Optional): Multi-metric Radar or Heatmap
# =============================================================================

def draw_multi_metric_radar(results_summary, dataset_name):
    """
    results_summary: {model_name: {metric: {"mean": v, ...}}}
    Draw radar chart comparing models across metrics.
    """
    metrics = ["Accuracy", "F1-Macro", "Precision", "Recall", "AUC"]
    models = list(results_summary.keys())
    # Ensure we only include models present for all metrics

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = sns.color_palette("tab10", len(models))

    for idx, model in enumerate(models):
        values = []
        for m in metrics:
            if model in results_summary and m in results_summary[model]:
                values.append(results_summary[model][m]["mean"])
            else:
                values.append(0)
        values += values[:1]
        ax.plot(angles, values, color=colors[idx], linewidth=1.5, label=model, marker="o")
        ax.fill(angles, values, color=colors[idx], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Figure 5: Multi-Metric Comparison on {dataset_name}", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    save_fig(f"figure5_radar_{dataset_name}.png")


if __name__ == "__main__":
    print("Use main_experiment.py to generate plots from experiment results.")
