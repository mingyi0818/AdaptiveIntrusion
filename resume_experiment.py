"""
Resume experiment from existing Phase 1 results.
Runs Phase 2 (Ablation), Phase 3 (Sensitivity), Phase 4 (Tables), Phase 5 (Plots).
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

from config import RESULTS_DIR, PLOTS_DIR, SEEDS, METRICS
from train import run_experiment_for_seed, run_sensitivity
from evaluate import (
    paired_ttest, confidence_interval, cohens_d, elasticity,
    summarize_multi_seed
)
from visualize import (
    draw_architecture, draw_comparison, draw_ablation,
    draw_sensitivity, draw_multi_metric_radar
)
from main_experiment import (
    save_json, save_csv,
    build_comparison_tables, build_ablation_tables,
    build_sensitivity_tables, build_statistical_tests,
    build_sensitivity_analysis_table, generate_plots,
    ABLATION_NAMES, ALL_MODELS, DATASETS
)


def main():
    # Load existing Phase 1 results
    main_json = os.path.join(RESULTS_DIR, "main_experiments_raw.json")
    if not os.path.exists(main_json):
        print(f"Phase 1 results not found at {main_json}. Run main_experiment.py first.")
        return
    with open(main_json, "r", encoding="utf-8") as f:
        all_results = json.load(f)
    print("Loaded Phase 1 results.")

    # Phase 2: Ablation
    print("\n" + "=" * 70)
    print("PHASE 2: Ablation Study")
    print("=" * 70)
    ablation_results = {}
    for dataset in DATASETS:
        print(f"\n{'='*60}")
        print(f"Ablation Study: {dataset}")
        print(f"{'='*60}")
        dataset_ablation = {}
        for abl_name in ABLATION_NAMES:
            print(f"\n--- Ablation: {abl_name} ---")
            res = run_experiment_for_seed(dataset, seed=42, ablation_name=abl_name)
            dataset_ablation[abl_name] = res.get("AFS-GN", {})
        ablation_results[dataset] = dataset_ablation
    save_json(ablation_results, "ablation_raw.json")

    # Phase 3: Sensitivity
    print("\n" + "=" * 70)
    print("PHASE 3: Sensitivity Analysis")
    print("=" * 70)
    from config import SENSITIVITY_PARAMS
    sensitivity_results = {}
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
    save_json(sensitivity_results, "sensitivity_raw.json")

    # Phase 4: Tables
    print("\n" + "=" * 70)
    print("PHASE 4: Building Result Tables")
    print("=" * 70)
    build_comparison_tables(all_results)
    build_ablation_tables(ablation_results)
    build_sensitivity_tables(sensitivity_results)
    build_statistical_tests(all_results)
    build_sensitivity_analysis_table(sensitivity_results)

    # Phase 5: Plots
    print("\n" + "=" * 70)
    print("PHASE 5: Generating Plots")
    print("=" * 70)
    generate_plots(all_results, ablation_results, sensitivity_results)

    print(f"\n{'='*70}")
    print("Resume experiment completed.")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
