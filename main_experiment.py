"""
Main experiment orchestrator:
  1. Multi-seed comparison experiments (AFS-GN + 7 baselines)
  2. Ablation studies (component-level)
  3. Parameter sensitivity analysis
  4. Statistical tests
  5. Save all results to CSV/JSON
  6. Generate all required plots
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

from config import (
    DEVICE, SEEDS, RESULTS_DIR, PLOTS_DIR, METRICS,
    COMMON_HYPERPARAMS, AFSGN_CONFIG, SENSITIVITY_PARAMS
)
from train import run_experiment_for_seed, run_sensitivity
from evaluate import (
    paired_ttest, confidence_interval, cohens_d, elasticity,
    summarize_multi_seed
)
from visualize import (
    draw_architecture, draw_comparison, draw_ablation,
    draw_sensitivity, draw_multi_metric_radar
)

# ------------------------------------------------------------------
# Run-time overrides for efficiency (keep high quality but faster)
# ------------------------------------------------------------------
COMMON_HYPERPARAMS["epochs"] = 20
COMMON_HYPERPARAMS["early_stopping_patience"] = 6
COMMON_HYPERPARAMS["batch_size"] = 1024

DATASETS = ["NSL-KDD", "UNSW-NB15"]
ALL_MODELS = ["AFS-GN", "DNN", "CNN", "GCN", "Autoencoder",
              "LogisticRegression", "RandomForest", "XGBoost"]
ABLATION_NAMES = ["full", "no_feature_selection", "no_graph_conv",
                  "no_attention", "only_fc"]


def save_json(data, filename):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON: {path}")


def save_csv(df, filename):
    path = os.path.join(RESULTS_DIR, filename)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved CSV: {path}")


# =============================================================================
# Phase 1: Main Comparison Experiments (multi-seed)
# =============================================================================

def run_main_experiments():
    all_results = {}
    for dataset in DATASETS:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"{'='*60}")
        dataset_results = {m: [] for m in ALL_MODELS}

        for seed in SEEDS:
            print(f"\n--- Seed {seed} ---")
            seed_results = run_experiment_for_seed(dataset, seed, ablation_name="full")
            for model_name, metrics in seed_results.items():
                dataset_results[model_name].append(metrics)

        all_results[dataset] = dataset_results
    return all_results


# =============================================================================
# Phase 2: Ablation Study (single seed for speed)
# =============================================================================

def run_ablation_studies():
    ablation_results = {}
    for dataset in DATASETS:
        print(f"\n{'='*60}")
        print(f"Ablation Study: {dataset}")
        print(f"{'='*60}")
        dataset_ablation = {}
        for abl_name in ABLATION_NAMES:
            print(f"\n--- Ablation: {abl_name} ---")
            res = run_experiment_for_seed(dataset, seed=42, ablation_name=abl_name)
            # Only keep AFS-GN result (others are same across ablations)
            dataset_ablation[abl_name] = res.get("AFS-GN", {})
        ablation_results[dataset] = dataset_ablation
    return ablation_results


# =============================================================================
# Phase 3: Sensitivity Analysis (single seed, subset of params)
# =============================================================================

def run_sensitivity_analysis():
    sensitivity_results = {}
    # Run 3 most interesting parameters
    params_to_test = {
        "lr": SENSITIVITY_PARAMS["lr"],
        "hidden_dim": SENSITIVITY_PARAMS["hidden_dim"],
        "feature_graph_threshold": SENSITIVITY_PARAMS["feature_graph_threshold"],
    }
    for dataset in DATASETS:
        print(f"\n{'='*60}")
        print(f"Sensitivity Analysis: {dataset}")
        print(f"{'='*60}")
        dataset_sens = {}
        for param_name, values in params_to_test.items():
            print(f"\n--- Parameter: {param_name} ---")
            res = run_sensitivity(dataset, param_name, values, seed=42)
            dataset_sens[param_name] = res
        sensitivity_results[dataset] = dataset_sens
    return sensitivity_results


# =============================================================================
# Result aggregation and table generation
# =============================================================================

def build_comparison_tables(all_results):
    tables = {}
    for dataset in DATASETS:
        rows = []
        for model in ALL_MODELS:
            if model not in all_results[dataset]:
                continue
            runs = all_results[dataset][model]
            row = {"Model": model, "Runs": len(runs)}
            for metric in METRICS:
                values = [r[metric] for r in runs]
                ci = confidence_interval(values)
                row[f"{metric}_mean"] = round(ci["mean"], 4)
                row[f"{metric}_std"] = round(ci["std"], 4)
                row[f"{metric}_ci_lower"] = round(ci["ci_lower"], 4)
                row[f"{metric}_ci_upper"] = round(ci["ci_upper"], 4)
            rows.append(row)
        df = pd.DataFrame(rows)
        tables[dataset] = df
        save_csv(df, f"comparison_{dataset}.csv")
    return tables


def build_ablation_tables(ablation_results):
    tables = {}
    for dataset in DATASETS:
        rows = []
        for abl_name in ABLATION_NAMES:
            metrics = ablation_results[dataset].get(abl_name, {})
            if not metrics:
                continue
            row = {"Configuration": abl_name}
            for metric in METRICS:
                row[metric] = round(metrics.get(metric, 0), 4)
            rows.append(row)
        df = pd.DataFrame(rows)
        tables[dataset] = df
        save_csv(df, f"ablation_{dataset}.csv")
    return tables


def build_sensitivity_tables(sensitivity_results):
    tables = {}
    for dataset in DATASETS:
        for param_name, results in sensitivity_results[dataset].items():
            rows = []
            for r in results:
                row = {"param_value": r["param_value"]}
                for metric in METRICS:
                    row[metric] = round(r.get(metric, 0), 4)
                rows.append(row)
            df = pd.DataFrame(rows)
            tables[f"{dataset}_{param_name}"] = df
            save_csv(df, f"sensitivity_{dataset}_{param_name}.csv")
    return tables


def build_statistical_tests(all_results):
    """Paired t-test and effect size: AFS-GN vs each baseline."""
    test_results = {}
    for dataset in DATASETS:
        afs_runs = all_results[dataset].get("AFS-GN", [])
        if not afs_runs:
            continue
        rows = []
        for model in ALL_MODELS:
            if model == "AFS-GN":
                continue
            baseline_runs = all_results[dataset].get(model, [])
            if not baseline_runs:
                continue
            for metric in ["Accuracy", "F1-Macro", "AUC"]:
                afs_vals = [r[metric] for r in afs_runs]
                base_vals = [r[metric] for r in baseline_runs]
                tt = paired_ttest(afs_vals, base_vals)
                d = cohens_d(afs_vals, base_vals)
                rows.append({
                    "Dataset": dataset,
                    "Baseline": model,
                    "Metric": metric,
                    "AFS-GN_mean": round(np.mean(afs_vals), 4),
                    "Baseline_mean": round(np.mean(base_vals), 4),
                    "t_stat": round(tt["t_stat"], 4),
                    "df": tt["df"],
                    "p_value": round(tt["p_value"], 4),
                    "significant": tt["significant"],
                    "cohens_d": round(d, 4),
                })
        df = pd.DataFrame(rows)
        test_results[dataset] = df
        save_csv(df, f"statistical_tests_{dataset}.csv")
    return test_results


def build_sensitivity_analysis_table(sensitivity_results):
    """Compute elasticity and sensitivity grade for each parameter."""
    rows = []
    for dataset in DATASETS:
        for param_name, results in sensitivity_results[dataset].items():
            acc_values = [r["Accuracy"] for r in results]
            param_vals = [r["param_value"] for r in results]
            best_acc = max(acc_values)
            worst_acc = min(acc_values)
            best_idx = acc_values.index(best_acc)
            worst_idx = acc_values.index(worst_acc)
            best_param = param_vals[best_idx]

            # Simple elasticity approximation
            param_range = max(param_vals) - min(param_vals)
            if param_range == 0:
                el = 0.0
            else:
                el = abs(best_acc - worst_acc) / param_range

            if el > 0.5:
                grade = "High"
            elif el > 0.2:
                grade = "Medium"
            else:
                grade = "Low"

            rows.append({
                "Dataset": dataset,
                "Parameter": param_name,
                "Range": f"{min(param_vals)}-{max(param_vals)}",
                "BestValue": best_param,
                "BestAccuracy": round(best_acc, 4),
                "WorstAccuracy": round(worst_acc, 4),
                "Elasticity": round(el, 4),
                "SensitivityGrade": grade,
            })
    df = pd.DataFrame(rows)
    save_csv(df, "sensitivity_analysis_summary.csv")
    return df


# =============================================================================
# Plot generation
# =============================================================================

def generate_plots(all_results, ablation_results, sensitivity_results):
    # Architecture
    draw_architecture()

    for dataset in DATASETS:
        # Comparison plots for key metrics
        for metric in ["Accuracy", "F1-Macro", "AUC", "DetectionRate"]:
            summary = summarize_multi_seed(all_results[dataset], metric=metric)
            draw_comparison(summary, dataset, metric=metric)

        # Ablation plots
        abl_summary = {}
        for abl_name in ABLATION_NAMES:
            m = ablation_results[dataset].get(abl_name, {})
            if m:
                abl_summary[abl_name] = {"mean": m.get("Accuracy", 0), "std": 0}
        if abl_summary:
            draw_ablation(abl_summary, dataset, metric="Accuracy")

        # Sensitivity plots
        for param_name, results in sensitivity_results[dataset].items():
            draw_sensitivity(results, param_name, dataset, metric="Accuracy")
            draw_sensitivity(results, param_name, dataset, metric="F1-Macro")

        # Radar chart
        radar_summary = {}
        for model in ALL_MODELS:
            if model not in all_results[dataset]:
                continue
            radar_summary[model] = {}
            for metric in ["Accuracy", "F1-Macro", "Precision", "Recall", "AUC"]:
                vals = [r[metric] for r in all_results[dataset][model]]
                radar_summary[model][metric] = confidence_interval(vals)
        draw_multi_metric_radar(radar_summary, dataset)


# =============================================================================
# Master run
# =============================================================================

def main():
    print(f"Device: {DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    start = time.time()

    # 1. Main experiments
    print("\n" + "=" * 70)
    print("PHASE 1: Main Comparison Experiments (Multi-Seed)")
    print("=" * 70)
    all_results = run_main_experiments()
    save_json(all_results, "main_experiments_raw.json")

    # 2. Ablation
    print("\n" + "=" * 70)
    print("PHASE 2: Ablation Study")
    print("=" * 70)
    ablation_results = run_ablation_studies()
    save_json(ablation_results, "ablation_raw.json")

    # 3. Sensitivity
    print("\n" + "=" * 70)
    print("PHASE 3: Sensitivity Analysis")
    print("=" * 70)
    sensitivity_results = run_sensitivity_analysis()
    save_json(sensitivity_results, "sensitivity_raw.json")

    # 4. Tables
    print("\n" + "=" * 70)
    print("PHASE 4: Building Result Tables")
    print("=" * 70)
    build_comparison_tables(all_results)
    build_ablation_tables(ablation_results)
    build_sensitivity_tables(sensitivity_results)
    build_statistical_tests(all_results)
    build_sensitivity_analysis_table(sensitivity_results)

    # 5. Plots
    print("\n" + "=" * 70)
    print("PHASE 5: Generating Plots")
    print("=" * 70)
    generate_plots(all_results, ablation_results, sensitivity_results)

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"All experiments completed in {elapsed/60:.1f} minutes.")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
