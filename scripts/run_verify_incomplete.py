import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.attacks import pgd_falsify_spec
from src.benchmark import load_benchmark
from src.models import load_trained_model
from src.specifications import (
    BoxSpecification,
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_p2b_directional_improving,
    build_p3_high_risk_region,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)
from src.verify_incomplete import (
    INCOMPLETE_METHODS,
    METHOD_DISPLAY_NAMES,
    IncompleteBoundResult,
    compute_incomplete_bounds,
    compute_naive_separate_bounds,
    sweep_incomplete_bounds,
    verify_incomplete_soundness,
)


def _three_way_metrics(
    lb: torch.Tensor,
    verified: torch.Tensor,
    pgd_margin: torch.Tensor,
    pgd_falsified: torch.Tensor,
    masks: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute verified / falsified / unknown breakdown and UB-LB gap across strata."""
    lb_c = lb.detach().cpu()
    ver_c = verified.detach().cpu().bool()
    pgd_m = pgd_margin.detach().cpu()
    fals_c = pgd_falsified.detach().cpu().bool()
    unk_c = (~ver_c) & (~fals_c)

    assert int((ver_c & fals_c).sum().item()) == 0, "Soundness violation: verified & falsified overlap"

    gap = pgd_m - lb_c
    n_tot = int(lb_c.numel())
    out: dict[str, Any] = {
        "total": n_tot,
        "verified_count": int(ver_c.sum().item()),
        "falsified_count": int(fals_c.sum().item()),
        "unknown_count": int(unk_c.sum().item()),
        "verified_rate": float(ver_c.float().mean().item()),
        "falsified_rate": float(fals_c.float().mean().item()),
        "unknown_rate": float(unk_c.float().mean().item()),
        "lb_mean": float(lb_c.mean().item()),
        "lb_median": float(lb_c.median().item()),
        "lb_min": float(lb_c.min().item()),
        "pgd_ub_mean": float(pgd_m.mean().item()),
        "gap_mean": float(gap.mean().item()),
        "gap_median": float(gap.median().item()),
        "gap_max": float(gap.max().item()),
        "gap_mean_unknown": float(gap[unk_c].mean().item()) if bool(unk_c.any().item()) else None,
    }

    if n_tot == 100 and "correct80" in masks:
        corr = masks["correct80"]
        wrong = masks["wrong20"]
        near = masks["near50"]
        far = masks["far50"]
        ver_corr = int(ver_c[corr].sum().item())
        ver_wrong = int(ver_c[wrong].sum().item())
        out.update(
            {
                "verified_correct80": ver_corr,
                "certified_survival_correct80": float(ver_corr / 80.0),
                "certified_accuracy_all100": float(ver_corr / 100.0),
                "verified_wrong20": ver_wrong,
                "certified_wrong_stability_20": float(ver_wrong / 20.0),
                "verified_near50": int(ver_c[near].sum().item()),
                "verified_far50": int(ver_c[far].sum().item()),
                "unknown_near50": int(unk_c[near].sum().item()),
                "unknown_far50": int(unk_c[far].sum().item()),
                "lb_mean_near50": float(lb_c[near].mean().item()),
                "lb_mean_far50": float(lb_c[far].mean().item()),
                "gap_mean_near50": float(gap[near].mean().item()),
                "gap_mean_far50": float(gap[far].mean().item()),
            }
        )

    return out


def _check_method_tightness(
    results_by_method: dict[str, IncompleteBoundResult],
    label: str,
) -> dict[str, Any]:
    """Record pairwise bound improvements and verify alpha-CROWN >= CROWN."""
    lb_ibp = results_by_method["IBP"].lb
    lb_cibp = results_by_method["CROWN-IBP"].lb
    lb_crown = results_by_method["CROWN"].lb
    lb_alpha = results_by_method["CROWN-Optimized"].lb

    # Allow tiny float32 tolerance for alpha-CROWN vs CROWN
    alpha_vs_crown_min = float(torch.min(lb_alpha - lb_crown).item())
    assert alpha_vs_crown_min >= -5e-4, (
        f"alpha-CROWN dropped below CROWN on {label}: min(alpha - crown)={alpha_vs_crown_min:.3e}"
    )

    return {
        "crown_minus_ibp_mean": float((lb_crown - lb_ibp).mean().item()),
        "crown_minus_cibp_mean": float((lb_crown - lb_cibp).mean().item()),
        "alpha_minus_crown_mean": float((lb_alpha - lb_crown).mean().item()),
        "alpha_minus_crown_max": float((lb_alpha - lb_crown).max().item()),
        "alpha_minus_crown_min": alpha_vs_crown_min,
        "crown_ge_ibp_fraction": float((lb_crown >= lb_ibp - 1e-4).float().mean().item()),
    }


def _plot_p1_sweeps(
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot P1 per-feature and isotropic verification curves and UB-LB margin gaps."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)

    method_styles = {
        "IBP": ("#9467bd", ":", "o"),
        "CROWN-IBP": ("#ff7f0e", "-.", "s"),
        "CROWN": ("#1f77b4", "--", "^"),
        "CROWN-Optimized": ("#2ca02c", "-", "D"),
    }

    # Row 0: Certified stability (all 100) vs PGD empirical upper bound
    for col_idx, (grid_key, xlabel, title_prefix) in enumerate(
        [
            ("per_feature_s", "Per-feature perturbation scale s", "P1a per-feature"),
            ("isotropic_eps", "Isotropic perturbation radius eps", "P1a isotropic"),
        ]
    ):
        ax = axes[0, col_idx]
        grid_data = summary["p1_sweeps"][grid_key]
        budgets = grid_data["budgets"]

        for model_idx, (model_name, ls_pgd, alpha_line) in enumerate(
            [("MLP-Shallow", "-", 1.0), ("MLP-Deep", "--", 0.72)]
        ):
            pgd_curve = [100.0 * (1.0 - r["falsified_rate"]) for r in grid_data["models"][model_name]["CROWN"]["curve"]]
            ax.plot(
                budgets,
                pgd_curve,
                color="#d62728",
                linestyle=ls_pgd,
                linewidth=2.0 if model_idx == 0 else 1.6,
                alpha=alpha_line,
                label=f"PGD UB ({model_name})",
            )

        # Plot incomplete lower bounds for MLP-Shallow (solid/thick) and MLP-Deep (dotted/thin)
        for method in INCOMPLETE_METHODS:
            color, _, marker = method_styles[method]
            disp = METHOD_DISPLAY_NAMES[method]
            sh_vals = [100.0 * r["verified_rate"] for r in grid_data["models"]["MLP-Shallow"][method]["curve"]]
            dp_vals = [100.0 * r["verified_rate"] for r in grid_data["models"]["MLP-Deep"][method]["curve"]]
            ax.plot(
                budgets,
                sh_vals,
                color=color,
                linestyle="-",
                marker=marker,
                markersize=3.6,
                linewidth=1.5,
                alpha=0.92,
                label=f"{disp} (Shallow)",
            )
            ax.plot(
                budgets,
                dp_vals,
                color=color,
                linestyle=":",
                marker=marker,
                markersize=3.0,
                linewidth=1.25,
                alpha=0.82,
                label=f"{disp} (Deep)",
            )

        ax.set_title(f"{title_prefix}: certified stability vs PGD upper bound (100 profiles)", fontsize=10.5)
        if col_idx == 0:
            ax.set_xticks(budgets)
            ax.set_xticklabels([f"{int(v)}" for v in budgets], fontsize=9.0)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Stability / verified rate (%)", fontsize=9.5)
        ax.set_ylim(-2, 104)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, ncol=2, loc="upper right", framealpha=0.92)

    # Row 1: Mean UB - LB margin gap across budgets (log scale to show IBP blow-up vs CROWN/alpha-CROWN)
    for col_idx, (grid_key, xlabel, title_prefix) in enumerate(
        [
            ("per_feature_s", "Per-feature perturbation scale s", "P1a per-feature"),
            ("isotropic_eps", "Isotropic perturbation radius eps", "P1a isotropic"),
        ]
    ):
        ax = axes[1, col_idx]
        grid_data = summary["p1_sweeps"][grid_key]
        budgets = grid_data["budgets"]

        for method in INCOMPLETE_METHODS:
            color, _, marker = method_styles[method]
            disp = METHOD_DISPLAY_NAMES[method]
            sh_gap = [max(r["gap_mean"], 1e-4) for r in grid_data["models"]["MLP-Shallow"][method]["curve"]]
            dp_gap = [max(r["gap_mean"], 1e-4) for r in grid_data["models"]["MLP-Deep"][method]["curve"]]
            ax.plot(
                budgets,
                sh_gap,
                color=color,
                linestyle="-",
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                label=f"{disp} (Shallow)",
            )
            ax.plot(
                budgets,
                dp_gap,
                color=color,
                linestyle=":",
                marker=marker,
                markersize=3.8,
                linewidth=1.5,
                alpha=0.85,
                label=f"{disp} (Deep)",
            )

        ax.set_yscale("log")
        if col_idx == 0:
            ax.set_xticks(budgets)
            ax.set_xticklabels([f"{int(v)}" for v in budgets], fontsize=9.0)
        ax.set_title(f"{title_prefix}: mean margin gap (PGD UB - certified LB)", fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Mean UB - LB margin gap (log scale)", fontsize=9.5)
        ax.grid(True, which="both", alpha=0.28)
        ax.legend(fontsize=7.3, ncol=2, loc="lower right", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_multiproperty_and_ablation(
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot multi-property verification rates (P1b, P2a, P2b, P3) and C-fusion ablation."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=220)

    # Panel A: Multi-property verified rates (IBP vs CROWN vs alpha-CROWN)
    ax0 = axes[0]
    props = [
        ("P1b_pf_s1_d05", "P1b\n(s=1, d=0.5)"),
        ("P1b_iso_002_d05", "P1b\n(eps=0.02, d=0.5)"),
        ("P2a_pf_s1", "P2a\n(mutable s=1)"),
        ("P2a_iso_005", "P2a\n(mutable 0.05)"),
        ("P2b_directional", "P2b\n(dir. 0.30)"),
    ]
    x = np.arange(len(props))
    width = 0.13

    series = [
        ("MLP-Shallow", "IBP", "IBP (Sh)", "#9467bd"),
        ("MLP-Shallow", "CROWN", "CROWN (Sh)", "#1f77b4"),
        ("MLP-Shallow", "CROWN-Optimized", "alpha-CROWN (Sh)", "#2ca02c"),
        ("MLP-Deep", "IBP", "IBP (Dp)", "#c5b0d5"),
        ("MLP-Deep", "CROWN", "CROWN (Dp)", "#aec7e8"),
        ("MLP-Deep", "CROWN-Optimized", "alpha-CROWN (Dp)", "#98df8a"),
    ]
    for s_idx, (m_name, meth, lbl, col) in enumerate(series):
        offset = (s_idx - 2.5) * width
        vals = [100.0 * summary["multiproperty"][p_key]["models"][m_name][meth]["verified_rate"] for p_key, _ in props]
        ax0.bar(x + offset, vals, width=width, color=col, edgecolor="black", linewidth=0.4, label=lbl)

    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in props], fontsize=8.5)
    ax0.set_ylabel("Verified instances (%)", fontsize=9.5)
    ax0.set_ylim(0, 108)
    ax0.set_title("Multi-property incomplete verification (P1b, P2a, P2b)", fontsize=10.5)
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.legend(fontsize=7.5, ncol=2, loc="upper left", framealpha=0.92)

    # Panel B: C-matrix fusion ablation (mean lower bound on P1a s=1 and eps=0.02)
    ax1 = axes[1]
    ab_cases = [
        ("p1_pf_s1", "MLP-Shallow", "IBP", "Sh IBP\n(s=1)"),
        ("p1_pf_s1", "MLP-Shallow", "CROWN", "Sh CROWN\n(s=1)"),
        ("p1_pf_s1", "MLP-Deep", "IBP", "Dp IBP\n(s=1)"),
        ("p1_pf_s1", "MLP-Deep", "CROWN", "Dp CROWN\n(s=1)"),
        ("p1_iso_002", "MLP-Shallow", "CROWN", "Sh CROWN\n(eps=0.02)"),
        ("p1_iso_002", "MLP-Deep", "CROWN", "Dp CROWN\n(eps=0.02)"),
    ]
    x2 = np.arange(len(ab_cases))
    w2 = 0.36
    fused_means = []
    naive_means = []
    for case_key, m_name, meth, _ in ab_cases:
        rec = summary["c_fusion_ablation"][case_key][m_name][meth]
        fused_means.append(rec["fused_lb_mean"])
        naive_means.append(rec["naive_lb_mean"])

    ax1.bar(x2 - w2 / 2, fused_means, width=w2, color="#1f77b4", edgecolor="black", linewidth=0.5, label="Fused margin spec C")
    ax1.bar(x2 + w2 / 2, naive_means, width=w2, color="#d62728", alpha=0.8, edgecolor="black", linewidth=0.5, label="Naive lb(y_c) - ub(y_{1-c})")
    ax1.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax1.set_xticks(x2)
    ax1.set_xticklabels([lbl for _, _, _, lbl in ab_cases], fontsize=8.3)
    ax1.set_ylabel("Mean lower bound on margin", fontsize=9.5)
    ax1.set_title("Ablation: fused specification C vs separate output bounds", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.2, loc="lower left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_microphase_4_1() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Microphase 4.1 incomplete verification on device: {device}")

    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    mutable_indices_p2 = [int(i) for i in domain_meta["mutable_indices_p2"]]
    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    X_train_raw = torch.load(data_dir / "X_train_raw.pt", weights_only=True)

    models = {
        "MLP-Shallow": load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt", map_location=device).to(device),
        "MLP-Deep": load_trained_model("mlp_deep", models_dir / "mlp_deep.pt", map_location=device).to(device),
    }

    X_bench = benchmark["X"].to(dtype=torch.float32)
    y_pred_shallow = benchmark["y_pred_shallow"]
    y_pred_deep = benchmark["y_pred_deep"]
    assert torch.equal(y_pred_shallow, y_pred_deep), "Benchmark consensus check failed"
    c_ref = y_pred_shallow.clone()

    strata_group = benchmark["strata_group"]
    boundary_distance = benchmark["boundary_distance"]
    masks = {
        "correct80": torch.tensor([g in ("good_correct", "bad_correct") for g in strata_group], dtype=torch.bool),
        "wrong20": torch.tensor([g in ("false_positive", "false_negative") for g in strata_group], dtype=torch.bool),
        "near50": torch.tensor([b == "near" for b in boundary_distance], dtype=torch.bool),
        "far50": torch.tensor([b == "far" for b in boundary_distance], dtype=torch.bool),
        "good_correct40": torch.tensor([g == "good_correct" for g in strata_group], dtype=torch.bool),
    }

    # Build Phase 3-aligned grids
    s_grid = [1.0, 2.0, 3.0, 4.0, 5.0]
    eps_grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15]

    pf_specs: list[tuple[float, BoxSpecification]] = []
    for s_val in s_grid:
        eps_vec = build_per_feature_eps_vector(domain_meta, scaler_params, scale=s_val, freeze_ordinal=True)
        pf_specs.append((s_val, build_p1_local_robustness(X_bench, c_ref, eps=eps_vec, delta=0.0, scale_factor=s_val)))

    iso_specs: list[tuple[float, BoxSpecification]] = [
        (eps_val, build_p1_local_robustness(X_bench, c_ref, eps=eps_val, delta=0.0))
        for eps_val in eps_grid
    ]

    # Build multi-property specs matching Phase 3.1
    eps_pf_s1 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=1.0, freeze_ordinal=True)
    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        active_indices=mutable_indices_p2,
    )
    multiproperty_specs: dict[str, BoxSpecification] = {
        "P1b_pf_s1_d05": build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s1, delta=0.5, scale_factor=1.0),
        "P1b_iso_002_d05": build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.5),
        "P2a_pf_s1": build_p2a_mutable_robustness(
            X_bench,
            c_ref,
            mutable_indices=mutable_indices_p2,
            eps=eps_pf_p2a_s1,
            delta=0.0,
            name_override="P2a_mutable_per_feature_s1",
        ),
        "P2a_iso_005": build_p2a_mutable_robustness(
            X_bench,
            c_ref,
            mutable_indices=mutable_indices_p2,
            eps=0.05,
            delta=0.0,
        ),
        "P2b_directional": build_p2b_directional_improving(
            X_bench[masks["good_correct40"]],
            eps_score_up=0.30,
            eps_burden_down=0.30,
            score_idx=0,
            burden_idx=17,
            delta=0.0,
        ),
        "P3a_high_risk_iqr": build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="iqr", delta=0.0),
        "P3b_high_risk_q10_q90": build_p3_high_risk_region(
            X_train, X_train_raw, scaler_params, variant="q10_q90", delta=0.0
        ),
        "P3c_high_risk_unconstrained": build_p3_high_risk_region(
            X_train, X_train_raw, scaler_params, variant="unconstrained", delta=0.0
        ),
    }

    summary: dict[str, Any] = {
        "device": str(device),
        "methods": list(INCOMPLETE_METHODS),
        "p1_sweeps": {},
        "multiproperty": {},
        "c_fusion_ablation": {},
        "soundness_checks": {"all_passed": True, "max_lb_minus_pgd_global": float("-inf"), "total_checks": 0},
    }
    saved_tensors: dict[str, Any] = {
        "p1_sweeps": {},
        "multiproperty": {},
    }
    p1_csv_rows: list[dict[str, Any]] = []
    mp_csv_rows: list[dict[str, Any]] = []

    # 1. P1 sweeps (per-feature s and isotropic eps)
    for grid_key, grid_specs in [("per_feature_s", pf_specs), ("isotropic_eps", iso_specs)]:
        print(f"\n[Section 1] Running P1 incomplete sweeps on {grid_key}...")
        budgets = [float(b) for b, _ in grid_specs]
        summary["p1_sweeps"][grid_key] = {"budgets": budgets, "models": {}}
        saved_tensors["p1_sweeps"][grid_key] = {"budgets": budgets, "models": {}}

        for model_name, model in models.items():
            # Compute unhinged PGD-50 (50 restarts) upper bounds on CPU/GPU for exact pointwise soundness and UB-LB gap
            model_cpu = load_trained_model(
                "mlp_shallow" if model_name == "MLP-Shallow" else "mlp_deep",
                models_dir / ("mlp_shallow.pt" if model_name == "MLP-Shallow" else "mlp_deep.pt"),
                map_location="cpu",
            )
            pgd_margins_list = []
            pgd_fals_list = []
            for _, spec in grid_specs:
                pgd_res = pgd_falsify_spec(
                    model_cpu,
                    spec,
                    steps=50,
                    restarts=50,
                    use_hinge=False,
                    early_stop=False,
                    seed=0,
                )
                pgd_margins_list.append(pgd_res.best_margin.detach().cpu())
                pgd_fals_list.append(pgd_res.falsified.detach().cpu())

            pgd_margins_grid = torch.stack(pgd_margins_list, dim=0)
            pgd_fals_grid = torch.stack(pgd_fals_list, dim=0)

            summary["p1_sweeps"][grid_key]["models"][model_name] = {}
            saved_tensors["p1_sweeps"][grid_key]["models"][model_name] = {
                "pgd_margins": pgd_margins_grid,
                "pgd_falsified": pgd_fals_grid,
                "methods": {},
            }

            sweep_by_method: dict[str, Any] = {}
            for method in INCOMPLETE_METHODS:
                sw = sweep_incomplete_bounds(
                    model=model,
                    specs_by_budget=grid_specs,
                    method=method,
                    device=device,
                    model_name=model_name,
                )
                sweep_by_method[method] = sw
                saved_tensors["p1_sweeps"][grid_key]["models"][model_name]["methods"][method] = {
                    "lb_by_budget": sw.lb_by_budget,
                    "verified_by_budget": sw.verified_by_budget,
                    "max_certified_budget": sw.max_certified_budget,
                    "elapsed_by_budget": sw.elapsed_by_budget,
                }

                curve_records = []
                for k, b_val in enumerate(budgets):
                    res_k = IncompleteBoundResult(
                        model_name=model_name,
                        spec_name=grid_specs[k][1].name,
                        method=method,
                        delta=sw.delta,
                        lb=sw.lb_by_budget[k],
                        ub=None,
                        clean_margin=sw.clean_margin,
                        verified=sw.verified_by_budget[k],
                        elapsed_sec=sw.elapsed_by_budget[k],
                        device=str(device),
                    )
                    s_diag = verify_incomplete_soundness(
                        res_k,
                        pgd_margins=pgd_margins_grid[k],
                        pgd_falsified=pgd_fals_grid[k],
                    )
                    summary["soundness_checks"]["total_checks"] += 1
                    if s_diag["max_lb_minus_pgd"] is not None:
                        summary["soundness_checks"]["max_lb_minus_pgd_global"] = max(
                            summary["soundness_checks"]["max_lb_minus_pgd_global"],
                            float(s_diag["max_lb_minus_pgd"]),
                        )

                    m3 = _three_way_metrics(
                        sw.lb_by_budget[k],
                        sw.verified_by_budget[k],
                        pgd_margins_grid[k],
                        pgd_fals_grid[k],
                        masks,
                    )
                    m3["budget"] = float(b_val)
                    m3["elapsed_sec"] = float(sw.elapsed_by_budget[k])
                    curve_records.append(m3)

                    p1_csv_rows.append(
                        {
                            "grid": grid_key,
                            "budget": float(b_val),
                            "model": model_name,
                            "method": method,
                            "display_method": METHOD_DISPLAY_NAMES[method],
                            "verified_all100": m3["verified_count"],
                            "falsified_all100": m3["falsified_count"],
                            "unknown_all100": m3["unknown_count"],
                            "certified_accuracy_all100": m3["certified_accuracy_all100"],
                            "certified_survival_correct80": m3["certified_survival_correct80"],
                            "verified_wrong20": m3["verified_wrong20"],
                            "verified_near50": m3["verified_near50"],
                            "verified_far50": m3["verified_far50"],
                            "lb_mean": m3["lb_mean"],
                            "pgd_ub_mean": m3["pgd_ub_mean"],
                            "gap_mean": m3["gap_mean"],
                            "elapsed_sec": m3["elapsed_sec"],
                        }
                    )

                # Check monotonicity across budgets for deterministic methods
                if method in ("IBP", "CROWN-IBP", "CROWN"):
                    for k in range(len(budgets) - 1):
                        max_inc = float(torch.max(sw.lb_by_budget[k + 1] - sw.lb_by_budget[k]).item())
                        assert max_inc <= 1e-4, (
                            f"Non-monotone lb on {grid_key} | {model_name} | {method} at {budgets[k + 1]}: {max_inc:.3e}"
                        )

                summary["p1_sweeps"][grid_key]["models"][model_name][method] = {
                    "total_elapsed_sec": sw.total_elapsed_sec,
                    "max_certified_median_all100": float(np.median(sw.max_certified_budget.numpy())),
                    "max_certified_mean_all100": float(sw.max_certified_budget.mean().item()),
                    "max_certified_mean_far50": float(sw.max_certified_budget[masks["far50"]].mean().item()),
                    "curve": curve_records,
                }
                print(
                    f"  [{grid_key}] {model_name:11s} | {METHOD_DISPLAY_NAMES[method]:11s} | "
                    f"ver@{budgets[0]}={curve_records[0]['verified_count']:3d}/100, "
                    f"ver@{budgets[-1]}={curve_records[-1]['verified_count']:3d}/100 ({sw.total_elapsed_sec:.2f}s)"
                )

            # Check alpha-CROWN >= CROWN at each budget
            for k, b_val in enumerate(budgets):
                diff_ac = float(
                    torch.min(
                        sweep_by_method["CROWN-Optimized"].lb_by_budget[k]
                        - sweep_by_method["CROWN"].lb_by_budget[k]
                    ).item()
                )
                assert diff_ac >= -5e-4, (
                    f"alpha-CROWN < CROWN on {grid_key} | {model_name} | budget={b_val}: {diff_ac:.3e}"
                )

    # 2. Multi-property suite (P1b, P2a, P2b, P3)
    print("\n[Section 2] Running multi-property incomplete verification (P1b, P2a, P2b, P3)...")
    for prop_key, spec in multiproperty_specs.items():
        summary["multiproperty"][prop_key] = {
            "spec_name": spec.name,
            "n_instances": int(spec.x0.shape[0]),
            "delta": float(spec.delta),
            "models": {},
        }
        saved_tensors["multiproperty"][prop_key] = {"models": {}}

        for model_name, model in models.items():
            # Evaluate PGD on CPU with seed=0 to match Phase 3.2 RNG stream bit-for-bit
            model_cpu = load_trained_model(
                "mlp_shallow" if model_name == "MLP-Shallow" else "mlp_deep",
                models_dir / ("mlp_shallow.pt" if model_name == "MLP-Shallow" else "mlp_deep.pt"),
                map_location="cpu",
            )
            pgd_steps = 100 if prop_key.startswith("P3") else 50
            pgd_restarts = 100 if prop_key.startswith("P3") else 50
            pgd_res = pgd_falsify_spec(
                model_cpu,
                spec,
                steps=pgd_steps,
                restarts=pgd_restarts,
                use_hinge=False,
                early_stop=False,
                seed=0,
            )
            pgd_m = pgd_res.best_margin.detach().cpu()
            pgd_f = pgd_res.falsified.detach().cpu()

            summary["multiproperty"][prop_key]["models"][model_name] = {}
            saved_tensors["multiproperty"][prop_key]["models"][model_name] = {
                "pgd_margins": pgd_m,
                "pgd_falsified": pgd_f,
                "methods": {},
            }

            res_by_method: dict[str, IncompleteBoundResult] = {}
            # Refine intermediate bounds as well on single-box P3 specs (B=1)
            mp_alpha_opts = {"fix_interm_bounds": False, "iteration": 100} if prop_key.startswith("P3") else None
            for method in INCOMPLETE_METHODS:
                res = compute_incomplete_bounds(
                    model=model,
                    spec=spec,
                    method=method,
                    device=device,
                    model_name=model_name,
                    alpha_opts=mp_alpha_opts if method == "CROWN-Optimized" else None,
                )
                s_diag = verify_incomplete_soundness(res, pgd_margins=pgd_m, pgd_falsified=pgd_f)
                summary["soundness_checks"]["total_checks"] += 1
                if s_diag["max_lb_minus_pgd"] is not None:
                    summary["soundness_checks"]["max_lb_minus_pgd_global"] = max(
                        summary["soundness_checks"]["max_lb_minus_pgd_global"],
                        float(s_diag["max_lb_minus_pgd"]),
                    )

                res_by_method[method] = res
                saved_tensors["multiproperty"][prop_key]["models"][model_name]["methods"][method] = {
                    "lb": res.lb,
                    "ub": res.ub,
                    "verified": res.verified,
                    "elapsed_sec": res.elapsed_sec,
                }

                m3 = _three_way_metrics(res.lb, res.verified, pgd_m, pgd_f, masks)
                m3["elapsed_sec"] = res.elapsed_sec
                summary["multiproperty"][prop_key]["models"][model_name][method] = m3

                mp_csv_rows.append(
                    {
                        "property_id": prop_key,
                        "spec_name": spec.name,
                        "n_instances": int(spec.x0.shape[0]),
                        "delta": float(spec.delta),
                        "model": model_name,
                        "method": method,
                        "display_method": METHOD_DISPLAY_NAMES[method],
                        "verified_count": m3["verified_count"],
                        "falsified_count": m3["falsified_count"],
                        "unknown_count": m3["unknown_count"],
                        "verified_rate": m3["verified_rate"],
                        "lb_mean": m3["lb_mean"],
                        "lb_min": m3["lb_min"],
                        "pgd_ub_mean": m3["pgd_ub_mean"],
                        "gap_mean": m3["gap_mean"],
                        "elapsed_sec": m3["elapsed_sec"],
                    }
                )

            tight_diag = _check_method_tightness(res_by_method, f"{prop_key} | {model_name}")
            summary["multiproperty"][prop_key]["models"][model_name]["tightness_summary"] = tight_diag
            print(
                f"  [{prop_key:27s}] {model_name:11s} | "
                f"IBP={summary['multiproperty'][prop_key]['models'][model_name]['IBP']['verified_count']}/{spec.x0.shape[0]} "
                f"(lb={summary['multiproperty'][prop_key]['models'][model_name]['IBP']['lb_mean']:+.3f}), "
                f"CROWN={summary['multiproperty'][prop_key]['models'][model_name]['CROWN']['verified_count']}/{spec.x0.shape[0]} "
                f"(lb={summary['multiproperty'][prop_key]['models'][model_name]['CROWN']['lb_mean']:+.3f}), "
                f"aCROWN={summary['multiproperty'][prop_key]['models'][model_name]['CROWN-Optimized']['verified_count']}/{spec.x0.shape[0]} "
                f"(lb={summary['multiproperty'][prop_key]['models'][model_name]['CROWN-Optimized']['lb_mean']:+.3f})"
            )

    # 3. C-matrix fusion ablation (margin spec C vs naive lb(y_c) - ub(y_{1-c}))
    print("\n[Section 3] Running C-matrix fusion ablation (fused margin vs separate outputs)...")
    ablation_specs = {
        "p1_pf_s1": pf_specs[0][1],
        "p1_iso_002": build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.0),
    }
    for case_key, spec in ablation_specs.items():
        summary["c_fusion_ablation"][case_key] = {}
        for model_name, model in models.items():
            summary["c_fusion_ablation"][case_key][model_name] = {}
            for method in ("IBP", "CROWN"):
                fused = compute_incomplete_bounds(model, spec, method=method, device=device, model_name=model_name)
                naive = compute_naive_separate_bounds(model, spec, method=method, device=device, model_name=model_name)
                verify_incomplete_soundness(fused)
                verify_incomplete_soundness(naive)

                gain = fused.lb - naive.lb
                assert float(torch.min(gain).item()) >= -1e-4, (
                    f"Fused C lower bound worse than naive on {case_key} | {model_name} | {method}"
                )
                rec = {
                    "fused_verified": int(fused.verified.sum().item()),
                    "naive_verified": int(naive.verified.sum().item()),
                    "verified_gain": int(fused.verified.sum().item()) - int(naive.verified.sum().item()),
                    "fused_lb_mean": float(fused.lb.mean().item()),
                    "naive_lb_mean": float(naive.lb.mean().item()),
                    "lb_gain_mean": float(gain.mean().item()),
                    "lb_gain_median": float(gain.median().item()),
                    "lb_gain_max": float(gain.max().item()),
                }
                summary["c_fusion_ablation"][case_key][model_name][method] = rec
                print(
                    f"  [{case_key}] {model_name:11s} | {method:5s} | "
                    f"fused={rec['fused_verified']:2d}/100 (lb={rec['fused_lb_mean']:+.3f}) vs "
                    f"naive={rec['naive_verified']:2d}/100 (lb={rec['naive_lb_mean']:+.3f}) | "
                    f"mean_gain={rec['lb_gain_mean']:+.3f}"
                )

    # Cross-check PGD falsification counts against Phase 3.2 summary JSON
    p32_path = results_dir / "phase3_2_eps_sweep_summary.json"
    if p32_path.exists():
        with open(p32_path, "r", encoding="utf-8") as f:
            p32 = json.load(f)
        for model_name in models:
            for k, b_val in enumerate(s_grid):
                p32_f = int(p32["per_feature_scale_sweep"]["models"][model_name]["curve"][k]["falsified_all100"])
                p41_f = int(summary["p1_sweeps"]["per_feature_s"]["models"][model_name]["CROWN"]["curve"][k]["falsified_count"])
                assert p32_f == p41_f, (
                    f"PGD reproducibility mismatch vs Phase 3.2 on {model_name} s={b_val}: {p41_f} vs {p32_f}"
                )
            for k, b_val in enumerate(eps_grid):
                p32_f = int(p32["isotropic_eps_sweep"]["models"][model_name]["curve"][k]["falsified_all100"])
                p41_f = int(summary["p1_sweeps"]["isotropic_eps"]["models"][model_name]["CROWN"]["curve"][k]["falsified_count"])
                assert p32_f == p41_f, (
                    f"PGD reproducibility mismatch vs Phase 3.2 on {model_name} eps={b_val}: {p41_f} vs {p32_f}"
                )
        summary["soundness_checks"]["matches_phase3_2_pgd_counts"] = True
        print("\nCross-check PASS: PGD falsification counts match Phase 3.2 exactly across all grids.")

    # Save artifacts
    json_path = results_dir / "phase4_1_incomplete_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    p1_csv_path = results_dir / "phase4_1_p1_sweep_table.csv"
    with open(p1_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(p1_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(p1_csv_rows)

    mp_csv_path = results_dir / "phase4_1_multiproperty_table.csv"
    with open(mp_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mp_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mp_csv_rows)

    tensors_path = results_dir / "phase4_1_per_profile_bounds.pt"
    torch.save(saved_tensors, tensors_path)

    fig1_path = figures_dir / "phase4_1_incomplete_verification.png"
    fig2_path = figures_dir / "phase4_1_multiproperty_and_ablation.png"
    _plot_p1_sweeps(summary, fig1_path)
    _plot_multiproperty_and_ablation(summary, fig2_path)

    print(f"\nSaved JSON summary:   {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved P1 sweep CSV:   {p1_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved multiprop CSV:  {mp_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved tensor cache:   {tensors_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 1:       {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 2:       {fig2_path.relative_to(PROJECT_ROOT)}")
    print(
        f"All {summary['soundness_checks']['total_checks']} soundness checks PASSED "
        f"(global max lb - pgd = {summary['soundness_checks']['max_lb_minus_pgd_global']:+.3e})."
    )


def replot_phase_4_1_from_saved() -> None:
    """Regenerate Phase 4.1 figures from saved phase4_1_incomplete_summary.json."""
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    with open(results_dir / "phase4_1_incomplete_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    fig1_path = figures_dir / "phase4_1_incomplete_verification.png"
    fig2_path = figures_dir / "phase4_1_multiproperty_and_ablation.png"
    _plot_p1_sweeps(summary, fig1_path)
    _plot_multiproperty_and_ablation(summary, fig2_path)
    print(f"Regenerated figure 1: {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Regenerated figure 2: {fig2_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Microphase 4.1 incomplete verification.")
    parser.add_argument("--replot", action="store_true", help="Regenerate Phase 4.1 figures from saved JSON.")
    args = parser.parse_args()
    if args.replot:
        replot_phase_4_1_from_saved()
    else:
        run_microphase_4_1()
