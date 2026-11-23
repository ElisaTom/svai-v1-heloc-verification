import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.benchmark import select_verification_benchmark, load_benchmark
from src.models import load_trained_model


def run_benchmark_construction() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir = PROJECT_ROOT / "output" / "results"

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading test dataset and domain metadata...")
    X_test = torch.load(data_dir / "X_test.pt", weights_only=True)
    y_test = torch.load(data_dir / "y_test.pt", weights_only=True)
    X_test_raw = torch.load(data_dir / "X_test_raw.pt", weights_only=True)

    with open(data_dir / "heloc_domain_meta.json", "r", encoding="utf-8") as f:
        domain_meta = json.load(f)
    feature_names = domain_meta["feature_names"]

    print("Loading trained MLP models...")
    model_shallow = load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt")
    model_deep = load_trained_model("mlp_deep", models_dir / "mlp_deep.pt")

    print("Selecting 100 stratified benchmark profiles (consensus quartiles)...")
    benchmark = select_verification_benchmark(
        X_test=X_test,
        y_test=y_test,
        X_test_raw=X_test_raw,
        model_shallow=model_shallow,
        model_deep=model_deep,
        feature_names=feature_names,
        seed=0,
    )

    benchmark_pt_path = data_dir / "benchmark_100.pt"
    torch.save(benchmark.to_dict(), benchmark_pt_path)
    print(f"Saved benchmark tensor archive: {benchmark_pt_path.relative_to(PROJECT_ROOT)}")

    # Verification of reloading
    reloaded = load_benchmark(benchmark_pt_path)
    assert len(reloaded["y_true"]) == 100
    assert reloaded["X"].shape == (100, 23)
    assert reloaded["X_raw"].shape == (100, 23)

    # Export CSV metadata
    df_benchmark = benchmark.to_dataframe()
    csv_path = results_dir / "benchmark_100_metadata.csv"
    df_benchmark.to_csv(csv_path, index=False)
    print(f"Saved benchmark tabular metadata: {csv_path.relative_to(PROJECT_ROOT)}")

    # Detailed stratum summary
    strata_order = [
        "good_correct_near",
        "good_correct_far",
        "bad_correct_near",
        "bad_correct_far",
        "fp_near",
        "fp_far",
        "fn_near",
        "fn_far",
    ]

    summary_records = {}
    for stratum in strata_order:
        sub_df = df_benchmark[df_benchmark["stratum"] == stratum]
        summary_records[stratum] = {
            "count": int(len(sub_df)),
            "stratum_group": str(sub_df["stratum_group"].iloc[0]),
            "boundary_distance": str(sub_df["boundary_distance"].iloc[0]),
            "y_true": int(sub_df["y_true"].iloc[0]),
            "y_pred": int(sub_df["y_pred_shallow"].iloc[0]),
            "margin_shallow": {
                "min": float(sub_df["margin_shallow"].min()),
                "mean": float(sub_df["margin_shallow"].mean()),
                "median": float(sub_df["margin_shallow"].median()),
                "max": float(sub_df["margin_shallow"].max()),
                "std": float(sub_df["margin_shallow"].std()),
            },
            "margin_deep": {
                "min": float(sub_df["margin_deep"].min()),
                "mean": float(sub_df["margin_deep"].mean()),
                "median": float(sub_df["margin_deep"].median()),
                "max": float(sub_df["margin_deep"].max()),
                "std": float(sub_df["margin_deep"].std()),
            },
            "margin_mean": {
                "min": float(sub_df["margin_mean"].min()),
                "mean": float(sub_df["margin_mean"].mean()),
                "median": float(sub_df["margin_mean"].median()),
                "max": float(sub_df["margin_mean"].max()),
                "std": float(sub_df["margin_mean"].std()),
            },
            "financial_profiles_mean": {
                "ExternalRiskEstimate": float(sub_df["ExternalRiskEstimate"].mean()),
                "NetFractionRevolvingBurden": float(sub_df["NetFractionRevolvingBurden"].mean()),
                "PercentTradesNeverDelq": float(sub_df["PercentTradesNeverDelq"].mean()),
                "NumSatisfactoryTrades": float(sub_df["NumSatisfactoryTrades"].mean()),
                "MSinceMostRecentInqexcl7days": float(sub_df["MSinceMostRecentInqexcl7days"].mean()),
                "NumTotalTrades": float(sub_df["NumTotalTrades"].mean()),
            },
        }

    summary_json_path = results_dir / "benchmark_100_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": benchmark.metadata,
                "strata_counts": benchmark.strata_counts,
                "strata_summary": summary_records,
            },
            f,
            indent=2,
        )
    print(f"Saved benchmark summary statistics: {summary_json_path.relative_to(PROJECT_ROOT)}")

    # Plot 1: Margin Concordance & Strata Distribution
    print("Generating Figure: phase2_benchmark_margins.png...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    palette = {
        "good_correct_near": "#2ca02c",
        "good_correct_far": "#1b611b",
        "bad_correct_near": "#d62728",
        "bad_correct_far": "#8c1112",
        "fp_near": "#ff7f0e",
        "fp_far": "#b35504",
        "fn_near": "#9467bd",
        "fn_far": "#5e3a80",
    }

    labels_map = {
        "good_correct_near": "Good correct (near)",
        "good_correct_far": "Good correct (far)",
        "bad_correct_near": "Bad correct (near)",
        "bad_correct_far": "Bad correct (far)",
        "fp_near": "False positive (near)",
        "fp_far": "False positive (far)",
        "fn_near": "False negative (near)",
        "fn_far": "False negative (far)",
    }

    # Left plot: Scatter Shallow vs Deep
    ax_left = axes[0]
    ax_left.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_left.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    # Diagonal line
    all_margins = np.concatenate([df_benchmark["margin_shallow"].values, df_benchmark["margin_deep"].values])
    min_m, max_m = all_margins.min() - 0.3, all_margins.max() + 0.3
    ax_left.plot([min_m, max_m], [min_m, max_m], color="black", linestyle=":", linewidth=1, label="Identity line (y = x)")

    for stratum in strata_order:
        sub = df_benchmark[df_benchmark["stratum"] == stratum]
        ax_left.scatter(
            sub["margin_shallow"],
            sub["margin_deep"],
            color=palette[stratum],
            label=labels_map[stratum],
            alpha=0.85,
            edgecolors="black",
            linewidths=0.5,
            s=45,
        )

    r_corr = np.corrcoef(df_benchmark["margin_shallow"], df_benchmark["margin_deep"])[0, 1]
    ax_left.set_title(f"Margin concordance on benchmark (r = {r_corr:.3f})", fontsize=11)
    ax_left.set_xlabel("MLP-Shallow margin: $f_y(x) - f_{1-y}(x)$", fontsize=10)
    ax_left.set_ylabel("MLP-Deep margin: $f_y(x) - f_{1-y}(x)$", fontsize=10)
    ax_left.grid(True, linestyle=":", alpha=0.5)
    ax_left.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_left.set_xlim(min_m, max_m)
    ax_left.set_ylim(min_m, max_m)

    # Right plot: Margin by stratum
    ax_right = axes[1]
    ax_right.axhline(0, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label="Decision boundary ($m=0$)")

    positions = np.arange(len(strata_order))
    for i, stratum in enumerate(strata_order):
        vals = df_benchmark[df_benchmark["stratum"] == stratum]["margin_mean"].values
        # Jittered scatter
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, size=len(vals))
        ax_right.scatter(
            np.full_like(vals, i) + jitter,
            vals,
            color=palette[stratum],
            edgecolors="black",
            linewidths=0.5,
            s=40,
            alpha=0.85,
        )
        # Horizontal mean bar
        ax_right.hlines(vals.mean(), i - 0.28, i + 0.28, color="black", linewidth=2.5)

    ax_right.set_xticks(positions)
    ax_right.set_xticklabels(
        [labels_map[s].replace(" ", "\n") for s in strata_order],
        rotation=30,
        ha="right",
        fontsize=8,
    )
    ax_right.set_ylabel("Average margin $\\bar{m}(x_0)$", fontsize=10)
    ax_right.set_title("Margin distribution across selected strata", fontsize=11)
    ax_right.grid(True, linestyle=":", alpha=0.5)
    ax_right.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    margins_fig_path = figures_dir / "phase2_benchmark_margins.png"
    plt.savefig(margins_fig_path, dpi=300)
    plt.close()
    print(f"Saved margin plot: {margins_fig_path.relative_to(PROJECT_ROOT)}")

    # Plot 2: Financial Profiles Across Strata
    print("Generating Figure: phase2_benchmark_financial_profiles.png...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    key_features = [
        ("ExternalRiskEstimate", "Credit score (ExternalRiskEstimate)", "[33, 94] points"),
        ("NetFractionRevolvingBurden", "Revolving credit utilization (%)", "% balance / credit limit"),
        ("PercentTradesNeverDelq", "Trades never delinquent (%)", "% non-delinquent trades"),
    ]

    for ax_idx, (feat_col, feat_title, feat_unit) in enumerate(key_features):
        ax = axes[ax_idx]
        data_by_stratum = [
            df_benchmark[df_benchmark["stratum"] == stratum][feat_col].values
            for stratum in strata_order
        ]

        bplot = ax.boxplot(
            data_by_stratum,
            positions=np.arange(len(strata_order)),
            patch_artist=True,
            widths=0.55,
            showmeans=True,
            meanprops=dict(marker="o", markeredgecolor="black", markerfacecolor="white", markersize=4),
            medianprops=dict(color="black", linewidth=1.5),
        )

        for patch, stratum in zip(bplot["boxes"], strata_order):
            patch.set_facecolor(palette[stratum])
            patch.set_alpha(0.7)

        ax.set_title(feat_title, fontsize=10)
        ax.set_ylabel(feat_unit, fontsize=9)
        ax.set_xticks(np.arange(len(strata_order)))
        ax.set_xticklabels(
            [labels_map[s].replace(" ", "\n") for s in strata_order],
            rotation=35,
            ha="right",
            fontsize=7.5,
        )
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.suptitle("Domain financial profiles across benchmark strata", fontsize=12, y=1.02)
    plt.tight_layout()
    profiles_fig_path = figures_dir / "phase2_benchmark_financial_profiles.png"
    plt.savefig(profiles_fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved financial profile plot: {profiles_fig_path.relative_to(PROJECT_ROOT)}")

    print("\nMicrophase 2.1 benchmark construction completed successfully.")


if __name__ == "__main__":
    run_benchmark_construction()
