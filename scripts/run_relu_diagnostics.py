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
from scipy.stats import spearmanr
import torch

from src.benchmark import load_benchmark
from src.models import load_trained_model
from src.relu_diagnostics import (
    NetworkReluDiagnostics,
    extract_relu_diagnostics,
    verify_diagnostics_consistency,
)
from src.specifications import (
    BoxSpecification,
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_p2b_directional_improving,
    build_p3_high_risk_region,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None, None
    rho, pval = spearmanr(x, y)
    if np.isnan(rho):
        return None, None
    return float(rho), float(pval)


def _verdict_breakdown(
    diag: NetworkReluDiagnostics,
    pgd_margin: torch.Tensor,
    pgd_falsified: torch.Tensor,
) -> dict[str, Any]:
    """Compare unstable ReLUs and relaxation gaps across verified, unknown and falsified profiles."""
    ver = diag.verified.bool()
    fals = pgd_falsified.detach().cpu().bool()
    unk = (~ver) & (~fals)
    gap = (pgd_margin.detach().cpu() - diag.lb).numpy()
    unst = diag.total_unstable_per_profile.numpy()
    rel_gap = diag.total_gap_per_profile.numpy()

    rho_unst_gap, p_unst_gap = _safe_spearman(unst, gap)
    rho_rgap_gap, p_rgap_gap = _safe_spearman(rel_gap, gap)

    def _subset_stats(mask: torch.Tensor) -> dict[str, Any]:
        cnt = int(mask.sum().item())
        if cnt == 0:
            return {"count": 0, "unstable_mean": None, "relax_gap_mean": None, "ub_lb_gap_mean": None}
        m_np = mask.numpy()
        return {
            "count": cnt,
            "unstable_mean": float(unst[m_np].mean()),
            "relax_gap_mean": float(rel_gap[m_np].mean()),
            "ub_lb_gap_mean": float(gap[m_np].mean()),
        }

    return {
        "spearman_unstable_vs_ub_lb_gap": rho_unst_gap,
        "spearman_unstable_vs_ub_lb_gap_p": p_unst_gap,
        "spearman_relax_gap_vs_ub_lb_gap": rho_rgap_gap,
        "spearman_relax_gap_vs_ub_lb_gap_p": p_rgap_gap,
        "verified": _subset_stats(ver),
        "unknown": _subset_stats(unk),
        "falsified": _subset_stats(fals),
    }


def _plot_depth_and_layerwise(
    summary: dict[str, Any],
    scatter_cache: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 2x2 figure showing total unstable ReLUs, layer-wise breakdown, widths and UB-LB correlation."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=220)

    # Panel A: Total unstable ReLUs (out of 128) across per-feature s=1..5
    ax = axes[0, 0]
    s_grid = summary["p1_sweeps"]["per_feature_s"]["budgets"]
    styles = [
        ("MLP-Shallow", "IBP", "#9467bd", "-", "o", "IBP (Shallow, 2x64)"),
        ("MLP-Deep", "IBP", "#9467bd", ":", "o", "IBP (Deep, 4x32)"),
        ("MLP-Shallow", "CROWN", "#1f77b4", "-", "^", "CROWN (Shallow, 2x64)"),
        ("MLP-Deep", "CROWN", "#1f77b4", ":", "^", "CROWN (Deep, 4x32)"),
    ]
    for m_name, meth, col, ls, mk, lbl in styles:
        vals = [r["total_unstable_mean"] for r in summary["p1_sweeps"]["per_feature_s"]["models"][m_name][meth]]
        ax.plot(s_grid, vals, color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=2.0, label=lbl)
    ax.set_title("Total unstable ReLUs (out of 128) vs per-feature scale s", fontsize=10.5)
    ax.set_xticks(s_grid)
    ax.set_xticklabels([f"{int(v)}" for v in s_grid], fontsize=9.0)
    ax.set_xlabel("Per-feature perturbation scale s", fontsize=9.5)
    ax.set_ylabel("Mean unstable ReLUs per profile", fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel B: Layer-wise unstable ReLU fraction (%) at s=3.0 (IBP vs CROWN, Shallow vs Deep)
    ax = axes[0, 1]
    s3_idx = s_grid.index(3.0)
    sh_ibp = summary["p1_sweeps"]["per_feature_s"]["models"]["MLP-Shallow"]["IBP"][s3_idx]["layers"]
    sh_cr = summary["p1_sweeps"]["per_feature_s"]["models"]["MLP-Shallow"]["CROWN"][s3_idx]["layers"]
    dp_ibp = summary["p1_sweeps"]["per_feature_s"]["models"]["MLP-Deep"]["IBP"][s3_idx]["layers"]
    dp_cr = summary["p1_sweeps"]["per_feature_s"]["models"]["MLP-Deep"]["CROWN"][s3_idx]["layers"]

    labels = ["Sh L1\n(64)", "Sh L2\n(64)", "Dp L1\n(32)", "Dp L2\n(32)", "Dp L3\n(32)", "Dp L4\n(32)"]
    ibp_fracs = [100.0 * l["unstable_frac_mean"] for l in sh_ibp + dp_ibp]
    cr_fracs = [100.0 * l["unstable_frac_mean"] for l in sh_cr + dp_cr]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, ibp_fracs, width=w, color="#9467bd", alpha=0.85, edgecolor="black", linewidth=0.5, label="IBP")
    ax.bar(x + w / 2, cr_fracs, width=w, color="#1f77b4", alpha=0.9, edgecolor="black", linewidth=0.5, label="CROWN")
    ax.axvline(1.5, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Unstable ReLUs per layer (%)", fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_title("Layer-wise unstable ReLU fraction at s = 3.0 (IBP vs CROWN)", fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    # Panel C: Layer-wise relaxation gap sum at s=3.0 (IBP vs CROWN, Shallow vs Deep)
    ax = axes[1, 0]
    ibp_gaps = [l["relaxation_gap_sum_mean"] for l in sh_ibp + dp_ibp]
    cr_gaps = [l["relaxation_gap_sum_mean"] for l in sh_cr + dp_cr]
    ax.bar(x - w / 2, ibp_gaps, width=w, color="#ff7f0e", alpha=0.85, edgecolor="black", linewidth=0.5, label="IBP")
    ax.bar(x + w / 2, cr_gaps, width=w, color="#2ca02c", alpha=0.9, edgecolor="black", linewidth=0.5, label="CROWN")
    ax.axvline(1.5, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Sum of triangle relaxation gaps (-l*u)/(u-l)", fontsize=9.5)
    ax.set_title("Layer-wise relaxation gap sum at s = 3.0 (IBP vs CROWN)", fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)

    # Panel D: Per-profile scatter of CROWN unstable ReLUs vs UB-LB margin gap at s=3.0
    ax = axes[1, 1]
    verdict_colors = {"verified": "#2ca02c", "unknown": "#ff7f0e", "falsified": "#d62728"}
    model_markers = {"MLP-Shallow": "o", "MLP-Deep": "^"}
    for m_name, mk in model_markers.items():
        sc = scatter_cache[m_name]
        for v_key, col in verdict_colors.items():
            mask = sc["verdict"] == v_key
            if np.any(mask):
                ax.scatter(
                    sc["unstable"][mask],
                    sc["ub_lb_gap"][mask],
                    c=col,
                    marker=mk,
                    s=36 if v_key == "unknown" else 24,
                    alpha=0.9 if v_key == "unknown" else 0.65,
                    edgecolors="black" if v_key == "unknown" else "none",
                    linewidths=0.6,
                    label=f"{m_name.replace('MLP-', '')}: {v_key} ({int(mask.sum())})",
                )
    rho_sh = scatter_cache["MLP-Shallow"]["rho"]
    rho_dp = scatter_cache["MLP-Deep"]["rho"]
    ax.set_title(
        f"CROWN unstable ReLUs vs UB-LB gap at s = 3.0 (rho: Sh={rho_sh:.2f}, Dp={rho_dp:.2f})",
        fontsize=10.2,
    )
    ax.set_xlabel("Total unstable ReLUs per profile (CROWN)", fontsize=9.5)
    ax.set_ylabel("Margin gap: PGD UB - CROWN LB", fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_isotropic_and_multiproperty(
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 2-panel figure for isotropic sweep unstable ReLUs and P2/P3 unstable ReLU counts."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=220)

    # Panel A: Isotropic eps sweep total unstable ReLUs
    ax0 = axes[0]
    eps_grid = summary["p1_sweeps"]["isotropic_eps"]["budgets"]
    styles = [
        ("MLP-Shallow", "IBP", "#9467bd", "-", "o", "IBP (Shallow, 2x64)"),
        ("MLP-Deep", "IBP", "#9467bd", ":", "o", "IBP (Deep, 4x32)"),
        ("MLP-Shallow", "CROWN", "#1f77b4", "-", "^", "CROWN (Shallow, 2x64)"),
        ("MLP-Deep", "CROWN", "#1f77b4", ":", "^", "CROWN (Deep, 4x32)"),
    ]
    for m_name, meth, col, ls, mk, lbl in styles:
        vals = [r["total_unstable_mean"] for r in summary["p1_sweeps"]["isotropic_eps"]["models"][m_name][meth]]
        ax0.plot(eps_grid, vals, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=2.0, label=lbl)
    ax0.set_title("Total unstable ReLUs (out of 128) vs isotropic eps", fontsize=10.5)
    ax0.set_xlabel("Isotropic perturbation radius eps", fontsize=9.5)
    ax0.set_ylabel("Mean unstable ReLUs per profile", fontsize=9.5)
    ax0.set_ylim(0, 125)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel B: Multi-property unstable ReLUs (P2a, P2b, P3a, P3b, P3c)
    ax1 = axes[1]
    props = [
        ("P2a_pf_s1", "P2a\n(s=1)"),
        ("P2a_iso_005", "P2a\n(0.05)"),
        ("P2b_directional", "P2b\n(0.30)"),
        ("P3a_high_risk_iqr", "P3a\n(IQR)"),
        ("P3b_high_risk_q10_q90", "P3b\n(q10-90)"),
        ("P3c_high_risk_unconstrained", "P3c\n(uncon.)"),
    ]
    x = np.arange(len(props))
    w = 0.19
    bar_series = [
        ("MLP-Shallow", "IBP", "IBP (Sh)", "#9467bd"),
        ("MLP-Deep", "IBP", "IBP (Dp)", "#c5b0d5"),
        ("MLP-Shallow", "CROWN", "CROWN (Sh)", "#1f77b4"),
        ("MLP-Deep", "CROWN", "CROWN (Dp)", "#aec7e8"),
    ]
    for s_idx, (m_name, meth, lbl, col) in enumerate(bar_series):
        offset = (s_idx - 1.5) * w
        vals = [summary["multiproperty"][p_key]["models"][m_name][meth]["total_unstable_mean"] for p_key, _ in props]
        ax1.bar(x + offset, vals, width=w, color=col, edgecolor="black", linewidth=0.45, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in props], fontsize=8.6)
    ax1.set_ylabel("Mean unstable ReLUs (out of 128)", fontsize=9.5)
    ax1.set_ylim(0, 128)
    ax1.set_title("Unstable ReLUs on P2 and P3 boxes (IBP vs CROWN)", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_relu_diagnostics() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ReLU diagnostics on device: {device}")

    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    mutable_indices_p2 = [int(i) for i in domain_meta["mutable_indices_p2"]]
    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    X_train_raw = torch.load(data_dir / "X_train_raw.pt", weights_only=True)
    p41_cache = torch.load(results_dir / "incomplete_per_profile_bounds.pt", weights_only=False)

    models = {
        "MLP-Shallow": load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt", map_location=device).to(device),
        "MLP-Deep": load_trained_model("mlp_deep", models_dir / "mlp_deep.pt", map_location=device).to(device),
    }

    X_bench = benchmark["X"].to(dtype=torch.float32)
    c_ref = benchmark["y_pred_shallow"].clone()
    good_correct_mask = torch.tensor([g == "good_correct" for g in benchmark["strata_group"]], dtype=torch.bool)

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

    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        active_indices=mutable_indices_p2,
    )
    multiproperty_specs: dict[str, BoxSpecification] = {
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
            X_bench[good_correct_mask],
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
        "p1_sweeps": {},
        "multiproperty": {},
        "consistency_checks": {"total_checks": 0, "all_passed": True, "max_layer1_diff": 0.0},
    }
    layer_csv_rows: list[dict[str, Any]] = []
    corr_csv_rows: list[dict[str, Any]] = []
    scatter_s3_cache: dict[str, Any] = {}

    # 1. P1 sweeps (per-feature s and isotropic eps)
    for grid_key, grid_specs in [("per_feature_s", pf_specs), ("isotropic_eps", iso_specs)]:
        print(f"\n[Section 1] Extracting layer-wise ReLU diagnostics on {grid_key}...")
        budgets = [float(b) for b, _ in grid_specs]
        summary["p1_sweeps"][grid_key] = {"budgets": budgets, "models": {}}

        for model_name, model in models.items():
            summary["p1_sweeps"][grid_key]["models"][model_name] = {"IBP": [], "CROWN": []}
            p41_m = p41_cache["p1_sweeps"][grid_key]["models"][model_name]
            pgd_margins_grid = p41_m["pgd_margins"]
            pgd_fals_grid = p41_m["pgd_falsified"]

            for k, (b_val, spec) in enumerate(grid_specs):
                diag_ibp = extract_relu_diagnostics(model, spec, method="IBP", device=device, model_name=model_name)
                diag_cr = extract_relu_diagnostics(model, spec, method="CROWN", device=device, model_name=model_name)

                cons = verify_diagnostics_consistency(diag_ibp, diag_cr)
                summary["consistency_checks"]["total_checks"] += 1
                summary["consistency_checks"]["max_layer1_diff"] = max(
                    summary["consistency_checks"]["max_layer1_diff"],
                    cons["layer1_max_lower_diff"],
                    cons["layer1_max_upper_diff"],
                )

                # Cross-check lb against saved incomplete-verification cache
                for meth, diag in [("IBP", diag_ibp), ("CROWN", diag_cr)]:
                    lb_p41 = p41_m["methods"][meth]["lb_by_budget"][k]
                    assert float(torch.max(torch.abs(diag.lb - lb_p41)).item()) <= 1e-4, (
                        f"LB mismatch vs incomplete cache on {grid_key} | {model_name} | {meth} | budget={b_val}"
                    )

                    rec = diag.summary_dict()
                    rec["budget"] = float(b_val)
                    vb = _verdict_breakdown(diag, pgd_margins_grid[k], pgd_fals_grid[k])
                    rec["verdict_breakdown"] = vb
                    summary["p1_sweeps"][grid_key]["models"][model_name][meth].append(rec)

                    for layer_d in rec["layers"]:
                        layer_csv_rows.append(
                            {
                                "suite": grid_key,
                                "budget_or_prop": str(float(b_val)),
                                "model": model_name,
                                "method": meth,
                                "layer_idx": layer_d["layer_idx"],
                                "num_neurons": layer_d["num_neurons"],
                                "unstable_count_mean": layer_d["unstable_count_mean"],
                                "unstable_frac_mean": layer_d["unstable_frac_mean"],
                                "stable_inactive_frac_mean": layer_d["stable_inactive_frac_mean"],
                                "stable_active_frac_mean": layer_d["stable_active_frac_mean"],
                                "pre_act_width_mean": layer_d["pre_act_width_mean"],
                                "relaxation_gap_sum_mean": layer_d["relaxation_gap_sum_mean"],
                                "triangle_area_sum_mean": layer_d["triangle_area_sum_mean"],
                            }
                        )

                    corr_csv_rows.append(
                        {
                            "grid": grid_key,
                            "budget": float(b_val),
                            "model": model_name,
                            "method": meth,
                            "total_unstable_mean": rec["total_unstable_mean"],
                            "total_relaxation_gap_mean": rec["total_relaxation_gap_mean"],
                            "spearman_unstable_vs_ub_lb_gap": vb["spearman_unstable_vs_ub_lb_gap"],
                            "spearman_relax_gap_vs_ub_lb_gap": vb["spearman_relax_gap_vs_ub_lb_gap"],
                            "verified_count": vb["verified"]["count"],
                            "verified_unstable_mean": vb["verified"]["unstable_mean"],
                            "unknown_count": vb["unknown"]["count"],
                            "unknown_unstable_mean": vb["unknown"]["unstable_mean"],
                            "falsified_count": vb["falsified"]["count"],
                            "falsified_unstable_mean": vb["falsified"]["unstable_mean"],
                        }
                    )

                if grid_key == "per_feature_s" and abs(b_val - 3.0) < 1e-9:
                    ver = diag_cr.verified.numpy()
                    fals = pgd_fals_grid[k].numpy()
                    verdict_arr = np.where(ver, "verified", np.where(fals, "falsified", "unknown"))
                    ub_lb_gap = (pgd_margins_grid[k] - diag_cr.lb).numpy()
                    rho_val = summary["p1_sweeps"][grid_key]["models"][model_name]["CROWN"][-1]["verdict_breakdown"][
                        "spearman_unstable_vs_ub_lb_gap"
                    ]
                    scatter_s3_cache[model_name] = {
                        "unstable": diag_cr.total_unstable_per_profile.numpy(),
                        "relax_gap": diag_cr.total_gap_per_profile.numpy(),
                        "ub_lb_gap": ub_lb_gap,
                        "verdict": verdict_arr,
                        "rho": float(rho_val) if rho_val is not None else 0.0,
                    }

            if grid_key == "per_feature_s":
                s3_ibp = summary["p1_sweeps"][grid_key]["models"][model_name]["IBP"][2]
                s3_cr = summary["p1_sweeps"][grid_key]["models"][model_name]["CROWN"][2]
                l_ibp_str = "/".join(f"{l['unstable_count_mean']:.1f}" for l in s3_ibp["layers"])
                l_cr_str = "/".join(f"{l['unstable_count_mean']:.1f}" for l in s3_cr["layers"])
                print(
                    f"  [s=3.0] {model_name:11s} | IBP unstable={s3_ibp['total_unstable_mean']:5.1f} ({l_ibp_str}) | "
                    f"CROWN unstable={s3_cr['total_unstable_mean']:5.1f} ({l_cr_str})"
                )

    # 2. Multi-property suite (P2a, P2b, P3)
    print("\n[Section 2] Extracting layer-wise ReLU diagnostics on P2a, P2b, P3...")
    for prop_key, spec in multiproperty_specs.items():
        summary["multiproperty"][prop_key] = {"spec_name": spec.name, "n_instances": int(spec.x0.shape[0]), "models": {}}
        for model_name, model in models.items():
            diag_ibp = extract_relu_diagnostics(model, spec, method="IBP", device=device, model_name=model_name)
            diag_cr = extract_relu_diagnostics(model, spec, method="CROWN", device=device, model_name=model_name)
            cons = verify_diagnostics_consistency(diag_ibp, diag_cr)
            summary["consistency_checks"]["total_checks"] += 1
            summary["consistency_checks"]["max_layer1_diff"] = max(
                summary["consistency_checks"]["max_layer1_diff"],
                cons["layer1_max_lower_diff"],
                cons["layer1_max_upper_diff"],
            )

            p41_mp = p41_cache["multiproperty"][prop_key]["models"][model_name]
            pgd_m = p41_mp["pgd_margins"]
            pgd_f = p41_mp["pgd_falsified"]

            summary["multiproperty"][prop_key]["models"][model_name] = {}
            for meth, diag in [("IBP", diag_ibp), ("CROWN", diag_cr)]:
                rec = diag.summary_dict()
                rec["verdict_breakdown"] = _verdict_breakdown(diag, pgd_m, pgd_f)
                summary["multiproperty"][prop_key]["models"][model_name][meth] = rec
                for layer_d in rec["layers"]:
                    layer_csv_rows.append(
                        {
                            "suite": "multiproperty",
                            "budget_or_prop": prop_key,
                            "model": model_name,
                            "method": meth,
                            "layer_idx": layer_d["layer_idx"],
                            "num_neurons": layer_d["num_neurons"],
                            "unstable_count_mean": layer_d["unstable_count_mean"],
                            "unstable_frac_mean": layer_d["unstable_frac_mean"],
                            "stable_inactive_frac_mean": layer_d["stable_inactive_frac_mean"],
                            "stable_active_frac_mean": layer_d["stable_active_frac_mean"],
                            "pre_act_width_mean": layer_d["pre_act_width_mean"],
                            "relaxation_gap_sum_mean": layer_d["relaxation_gap_sum_mean"],
                            "triangle_area_sum_mean": layer_d["triangle_area_sum_mean"],
                        }
                    )

            d_i = summary["multiproperty"][prop_key]["models"][model_name]["IBP"]
            d_c = summary["multiproperty"][prop_key]["models"][model_name]["CROWN"]
            li = "/".join(f"{l['unstable_count_mean']:.1f}" for l in d_i["layers"])
            lc = "/".join(f"{l['unstable_count_mean']:.1f}" for l in d_c["layers"])
            print(
                f"  [{prop_key:27s}] {model_name:11s} | "
                f"IBP={d_i['total_unstable_mean']:5.1f} ({li}) | CROWN={d_c['total_unstable_mean']:5.1f} ({lc})"
            )

    # Save artifacts
    json_path = results_dir / "relu_diagnostics_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    layer_csv_path = results_dir / "relu_layerwise_table.csv"
    with open(layer_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(layer_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(layer_csv_rows)

    corr_csv_path = results_dir / "relu_profile_correlation.csv"
    with open(corr_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(corr_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(corr_csv_rows)

    fig1_path = figures_dir / "unstable_relus_depth.png"
    fig2_path = figures_dir / "p3_and_isotropic_relus.png"
    _plot_depth_and_layerwise(summary, scatter_s3_cache, fig1_path)
    _plot_isotropic_and_multiproperty(summary, fig2_path)

    print(f"\nSaved JSON summary:   {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved layerwise CSV:  {layer_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved corr CSV:       {corr_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 1:       {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 2:       {fig2_path.relative_to(PROJECT_ROOT)}")
    print(
        f"All {summary['consistency_checks']['total_checks']} Layer-1 & incomplete-cache consistency checks PASSED "
        f"(max Layer-1 IBP/CROWN diff = {summary['consistency_checks']['max_layer1_diff']:.3e})."
    )


def replot_relu_diagnostics_from_saved() -> None:
    """Regenerate ReLU diagnostics figures from saved summary JSON and s=3.0 diagnostics."""
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"

    with open(results_dir / "relu_diagnostics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    p41_cache = torch.load(results_dir / "incomplete_per_profile_bounds.pt", weights_only=False)

    X_bench = benchmark["X"].to(dtype=torch.float32)
    c_ref = benchmark["y_pred_shallow"].clone()
    eps_vec_s3 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=3.0, freeze_ordinal=True)
    spec_s3 = build_p1_local_robustness(X_bench, c_ref, eps=eps_vec_s3, delta=0.0, scale_factor=3.0)

    scatter_s3_cache: dict[str, Any] = {}
    for model_name, fname in [("MLP-Shallow", "mlp_shallow.pt"), ("MLP-Deep", "mlp_deep.pt")]:
        model = load_trained_model(
            "mlp_shallow" if model_name == "MLP-Shallow" else "mlp_deep",
            models_dir / fname,
            map_location=device,
        ).to(device)
        diag_cr = extract_relu_diagnostics(model, spec_s3, method="CROWN", device=device, model_name=model_name)
        p41_m = p41_cache["p1_sweeps"]["per_feature_s"]["models"][model_name]
        k_s3 = 2
        ver = diag_cr.verified.numpy()
        fals = p41_m["pgd_falsified"][k_s3].numpy()
        verdict_arr = np.where(ver, "verified", np.where(fals, "falsified", "unknown"))
        ub_lb_gap = (p41_m["pgd_margins"][k_s3] - diag_cr.lb).numpy()
        rho_val = summary["p1_sweeps"]["per_feature_s"]["models"][model_name]["CROWN"][k_s3]["verdict_breakdown"][
            "spearman_unstable_vs_ub_lb_gap"
        ]
        scatter_s3_cache[model_name] = {
            "unstable": diag_cr.total_unstable_per_profile.numpy(),
            "relax_gap": diag_cr.total_gap_per_profile.numpy(),
            "ub_lb_gap": ub_lb_gap,
            "verdict": verdict_arr,
            "rho": float(rho_val) if rho_val is not None else 0.0,
        }

    fig1_path = figures_dir / "unstable_relus_depth.png"
    fig2_path = figures_dir / "p3_and_isotropic_relus.png"
    _plot_depth_and_layerwise(summary, scatter_s3_cache, fig1_path)
    _plot_isotropic_and_multiproperty(summary, fig2_path)
    print(f"Regenerated figure 1: {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Regenerated figure 2: {fig2_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ReLU stability and relaxation diagnostics.")
    parser.add_argument("--replot", action="store_true", help="Regenerate ReLU diagnostics figures from saved results.")
    args = parser.parse_args()
    if args.replot:
        replot_relu_diagnostics_from_saved()
    else:
        run_relu_diagnostics()
