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
from src.verify_abcrown import run_cascade_verification


def _contiguous_max_certified(budgets: list[float], verified_grid: torch.Tensor) -> torch.Tensor:
    """Compute largest budget b_k such that all budgets <= b_k are verified (0.0 if none)."""
    k_len, n = verified_grid.shape
    out = torch.zeros(n, dtype=torch.float32)
    still_safe = torch.ones(n, dtype=torch.bool)
    for k in range(k_len):
        still_safe = still_safe & verified_grid[k].bool()
        out = torch.where(still_safe, torch.full_like(out, float(budgets[k])), out)
    return out


def compute_radii_comparison_metrics(
    budgets: list[float],
    alpha_cert_r: torch.Tensor,
    comp_cert_r: torch.Tensor,
    first_fals_exact: torch.Tensor,
    near_mask: torch.Tensor,
    far_mask: torch.Tensor,
    censor_cap: float,
) -> dict[str, Any]:
    """Compute certified vs empirical radii and unbiased falsified-only gaps without censor-cap distortion."""
    max_budget = float(budgets[-1])
    falsified_mask = torch.isfinite(first_fals_exact)
    right_censored_mask = ~falsified_mask
    first_fals_plot = torch.where(
        falsified_mask, first_fals_exact, torch.full_like(first_fals_exact, float(censor_cap))
    )

    def _grid_tight_mask(cert_r: torch.Tensor) -> torch.Tensor:
        tight = torch.zeros(len(cert_r), dtype=torch.bool)
        for i in range(len(cert_r)):
            c_val = float(cert_r[i].item())
            if bool(right_censored_mask[i].item()):
                tight[i] = abs(c_val - max_budget) <= 1e-6
            else:
                f_val = float(first_fals_exact[i].item())
                k_f = min(range(len(budgets)), key=lambda idx: abs(float(budgets[idx]) - f_val))
                assert abs(float(budgets[k_f]) - f_val) <= 1e-6, (
                    f"Falsifying radius {f_val} not found in grid {budgets}"
                )
                expected_prev = 0.0 if k_f == 0 else float(budgets[k_f - 1])
                tight[i] = abs(c_val - expected_prev) <= 1e-6
        return tight

    tight_comp = _grid_tight_mask(comp_cert_r)
    tight_alpha = _grid_tight_mask(alpha_cert_r)

    gap_alpha_fals = first_fals_exact[falsified_mask] - alpha_cert_r[falsified_mask]
    gap_comp_fals = first_fals_exact[falsified_mask] - comp_cert_r[falsified_mask]
    near_fals_mask = falsified_mask & near_mask
    far_fals_mask = falsified_mask & far_mask

    return {
        "max_budget": max_budget,
        "plot_censor_cap": float(censor_cap),
        "alpha_cert_radii": [float(v) for v in alpha_cert_r.tolist()],
        "complete_cert_radii": [float(v) for v in comp_cert_r.tolist()],
        "first_falsifying_radii": [
            float(first_fals_exact[i].item()) if bool(falsified_mask[i].item()) else None
            for i in range(len(first_fals_exact))
        ],
        "pgd_first_falsifying_censored": [float(v) for v in first_fals_plot.tolist()],
        "falsified_count": int(falsified_mask.sum().item()),
        "right_censored_count": int(right_censored_mask.sum().item()),
        "right_censored_certified_count": int((right_censored_mask & (comp_cert_r >= max_budget - 1e-6)).sum().item()),
        "mean_alpha_cert_radius": float(alpha_cert_r.mean().item()),
        "mean_complete_cert_radius": float(comp_cert_r.mean().item()),
        "mean_first_falsifying_radius_falsified_only": (
            float(first_fals_exact[falsified_mask].mean().item()) if bool(falsified_mask.any().item()) else None
        ),
        "mean_radius_gap_alpha_falsified_only": (
            float(gap_alpha_fals.mean().item()) if bool(falsified_mask.any().item()) else None
        ),
        "mean_radius_gap_falsified_only": (
            float(gap_comp_fals.mean().item()) if bool(falsified_mask.any().item()) else None
        ),
        "mean_gap_near50_falsified_only": (
            float((first_fals_exact - comp_cert_r)[near_fals_mask].mean().item())
            if bool(near_fals_mask.any().item())
            else None
        ),
        "mean_gap_far50_falsified_only": (
            float((first_fals_exact - comp_cert_r)[far_fals_mask].mean().item())
            if bool(far_fals_mask.any().item())
            else None
        ),
        "grid_tight_count_complete": int(tight_comp.sum().item()),
        "grid_tight_count_complete_falsified_only": int((tight_comp & falsified_mask).sum().item()),
        "grid_tight_count_alpha": int(tight_alpha.sum().item()),
        "grid_tight_count_alpha_falsified_only": int((tight_alpha & falsified_mask).sum().item()),
    }


def _plot_phase_diagram(
    p1_data: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot stacked phase diagrams (safe-incomplete, safe, unknown, unsafe-bab, unsafe-pgd) across s and eps."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=220, sharey=True)

    categories = [
        ("safe-incomplete", "safe-incomplete (alpha-CROWN)", "#2ca02c"),
        ("safe", "safe (alpha,beta-CROWN BaB)", "#98df8a"),
        ("unknown", "unknown (timeout)", "#ff7f0e"),
        ("unsafe-bab", "unsafe-bab (BaB cex)", "#ff9896"),
        ("unsafe-pgd", "unsafe-pgd (PGD cex)", "#d62728"),
    ]

    for row_idx, (grid_key, xlabel, title_tag) in enumerate(
        [
            ("per_feature_s", "Per-feature perturbation scale s", "P1a per-feature"),
            ("isotropic_eps", "Isotropic perturbation radius eps", "P1a isotropic"),
        ]
    ):
        budgets = p1_data[grid_key]["budgets"]
        x = np.arange(len(budgets))
        x_labels = [f"{b:g}" for b in budgets]

        for col_idx, model_name in enumerate(["MLP-Shallow", "MLP-Deep"]):
            ax = axes[row_idx, col_idx]
            curve = p1_data[grid_key]["models"][model_name]["curve"]

            bottom = np.zeros(len(budgets), dtype=float)
            for cat_key, cat_lbl, col in categories:
                vals = np.array([float(r["counts"][cat_key]) for r in curve], dtype=float)
                ax.bar(x, vals, bottom=bottom, width=0.68, color=col, edgecolor="black", linewidth=0.45, label=cat_lbl)
                bottom += vals

            cert_acc = np.array([100.0 * float(r["certified_accuracy_all100"]) for r in curve], dtype=float)
            ax.plot(
                x,
                cert_acc,
                color="#1f77b4",
                marker="o",
                markersize=4.5,
                linewidth=2.0,
                linestyle="-",
                label="Certified accuracy (correct80 / 100)",
            )

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, fontsize=8.8)
            ax.set_ylim(0, 104)
            ax.set_xlabel(xlabel, fontsize=9.5)
            if col_idx == 0:
                ax.set_ylabel("Benchmark profiles (%)", fontsize=9.5)
            ax.set_title(f"{title_tag} | {model_name}", fontsize=10.5)
            ax.grid(True, axis="y", alpha=0.28)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=8.4,
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_radii_scatter(
    radii_data: dict[str, Any],
    p41_iso_models: dict[str, Any],
    iso_budgets: list[float],
    near_mask: np.ndarray,
    out_path: Path,
) -> None:
    """Plot verifier radius progression (IBP, alpha-CROWN, alpha,beta-CROWN vs PGD) and isotropic eps scatter."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220)

    # Left panel: verifier progression on isotropic_eps (falsified profiles n=98; 2 certified >0.15)
    ax_bar = axes[0]
    models_order = ["MLP-Shallow", "MLP-Deep"]
    x_pos = np.arange(len(models_order))
    bar_w = 0.18
    method_bars = [
        ("IBP", "#9467bd"),
        ("alpha-CROWN", "#1f77b4"),
        ("alpha,beta-CROWN", "#2ca02c"),
        ("PGD empirical UB", "#d62728"),
    ]

    bar_means: dict[str, list[float]] = {lbl: [] for lbl, _ in method_bars}
    n_fals_ref = 0
    for model_name in models_order:
        rd = radii_data["isotropic_eps"][model_name]
        f_raw = rd["first_falsifying_radii"]
        fals_mask = np.array([v is not None for v in f_raw], dtype=bool)
        n_fals_ref = int(fals_mask.sum())
        f_vals = np.array([0.0 if v is None else float(v) for v in f_raw], dtype=float)
        ibp_r = _contiguous_max_certified(
            iso_budgets, p41_iso_models[model_name]["methods"]["IBP"]["verified_by_budget"]
        ).numpy()
        ac_r = np.array(rd["alpha_cert_radii"], dtype=float)
        ab_r = np.array(rd["complete_cert_radii"], dtype=float)

        bar_means["IBP"].append(float(ibp_r[fals_mask].mean()))
        bar_means["alpha-CROWN"].append(float(ac_r[fals_mask].mean()))
        bar_means["alpha,beta-CROWN"].append(float(ab_r[fals_mask].mean()))
        bar_means["PGD empirical UB"].append(float(f_vals[fals_mask].mean()))

    max_bar = max(max(v) for v in bar_means.values())
    for m_idx, (lbl, col) in enumerate(method_bars):
        offsets = x_pos + (m_idx - 1.5) * bar_w
        vals = bar_means[lbl]
        bars = ax_bar.bar(offsets, vals, width=bar_w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        for b, val in zip(bars, vals):
            ax_bar.text(
                b.get_x() + b.get_width() / 2.0,
                val + 0.0014,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
            )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(models_order, fontsize=9.8)
    ax_bar.set_ylim(0.0, max_bar * 1.22)
    ax_bar.set_ylabel("Mean isotropic radius eps", fontsize=9.5)
    ax_bar.set_title(
        f"Verifier progression on isotropic eps\n(n={n_fals_ref} falsified profiles; {100 - n_fals_ref} certified >0.15)",
        fontsize=10.2,
    )
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8.0, loc="upper left", ncol=2, framealpha=0.92)

    # Right panel: profile-level isotropic eps_cert vs eps_PGD* with explicit >0.15 censored tick
    ax = axes[1]
    rng = np.random.default_rng(seed=42)
    max_tested = 0.15
    censor_x = 0.17
    jitter_scale = 0.0018

    for model_name, mk, col_near, col_far in [
        ("MLP-Shallow", "o", "#ff7f0e", "#1f77b4"),
        ("MLP-Deep", "^", "#d62728", "#2ca02c"),
    ]:
        rd = radii_data["isotropic_eps"][model_name]
        r_cert = np.array(rd["complete_cert_radii"], dtype=float)
        r_pgd = np.array(rd["pgd_first_falsifying_censored"], dtype=float)

        # Small deterministic jitter so overlapping discrete grid points remain visible
        jx = r_pgd + rng.uniform(-jitter_scale, jitter_scale, size=r_pgd.shape)
        jy = r_cert + rng.uniform(-jitter_scale, jitter_scale, size=r_cert.shape)

        ax.scatter(
            jx[near_mask],
            jy[near_mask],
            c=col_near,
            marker=mk,
            s=28,
            alpha=0.72,
            label=f"{model_name.replace('MLP-', '')} near50",
        )
        ax.scatter(
            jx[~near_mask],
            jy[~near_mask],
            c=col_far,
            marker=mk,
            s=28,
            alpha=0.72,
            label=f"{model_name.replace('MLP-', '')} far50",
        )

    ax.axvline(max_tested, color="gray", linestyle=":", linewidth=1.0, label="Max tested (0.15)")
    ax.plot([0, max_tested], [0, max_tested], "k--", linewidth=1.1, label="y = x (zero gap)")
    sh_gap = radii_data["isotropic_eps"]["MLP-Shallow"]["mean_radius_gap_falsified_only"]
    dp_gap = radii_data["isotropic_eps"]["MLP-Deep"]["mean_radius_gap_falsified_only"]
    ax.set_title(
        f"Isotropic radius: eps_cert vs eps_PGD*\n(mean gap on falsified: Sh={sh_gap:.4f}, Dp={dp_gap:.4f})",
        fontsize=10.2,
    )
    ax.set_xlabel("Empirical PGD falsifying radius (upper bound)", fontsize=9.5)
    ax.set_ylabel("Complete certified radius (lower bound)", fontsize=9.5)
    xticks = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, censor_x]
    xtick_lbls = ["0", "0.02", "0.04", "0.06", "0.08", "0.10", "0.12", "0.15", ">0.15"]
    yticks = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_lbls, fontsize=8.6)
    ax.set_yticks(yticks)
    ax.set_xlim(-jitter_scale * 2.5, censor_x + jitter_scale * 3.0)
    ax.set_ylim(-jitter_scale * 2.5, max_tested + 0.012)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_microphase_4_3() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Microphase 4.3 complete verification (Pezzo B) on device: {device}")

    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    mutable_indices_p2 = [int(i) for i in domain_meta["mutable_indices_p2"]]
    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    X_train_raw = torch.load(data_dir / "X_train_raw.pt", weights_only=True)
    p41_cache = torch.load(results_dir / "phase4_1_per_profile_bounds.pt", weights_only=False)

    models = {
        "MLP-Shallow": load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt", map_location=device).to(device),
        "MLP-Deep": load_trained_model("mlp_deep", models_dir / "mlp_deep.pt", map_location=device).to(device),
    }
    onnx_paths = {
        "MLP-Shallow": models_dir / "mlp_shallow.onnx",
        "MLP-Deep": models_dir / "mlp_deep.onnx",
    }

    X_bench = benchmark["X"].to(dtype=torch.float32)
    c_ref = benchmark["y_pred_shallow"].clone()
    strata_group = benchmark["strata_group"]
    boundary_distance = benchmark["boundary_distance"]

    correct_mask = torch.tensor([g in ("good_correct", "bad_correct") for g in strata_group], dtype=torch.bool)
    wrong_mask = torch.tensor([g in ("false_positive", "false_negative") for g in strata_group], dtype=torch.bool)
    near_mask = torch.tensor([b == "near" for b in boundary_distance], dtype=torch.bool)
    far_mask = torch.tensor([b == "far" for b in boundary_distance], dtype=torch.bool)
    good_correct_mask = torch.tensor([g == "good_correct" for g in strata_group], dtype=torch.bool)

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

    summary: dict[str, Any] = {
        "device": device,
        "timeout_sec": 45.0,
        "p1_complete": {},
        "radii_comparison": {},
        "split_comparison": [],
        "multiproperty_complete": {},
    }
    phase_csv_rows: list[dict[str, Any]] = []
    split_csv_rows: list[dict[str, Any]] = []

    # 1. Full cascade with relu_split across all P1 per_feature_s and isotropic_eps
    for grid_key, grid_specs, censor_cap in [
        ("per_feature_s", pf_specs, 6.0),
        ("isotropic_eps", iso_specs, 0.17),
    ]:
        print(f"\n[Section 1] Running cascade ReLU-split BaB on P1 {grid_key}...")
        budgets = [float(b) for b, _ in grid_specs]
        summary["p1_complete"][grid_key] = {"budgets": budgets, "models": {}}
        summary["radii_comparison"][grid_key] = {}

        for model_name, model in models.items():
            p41_m = p41_cache["p1_sweeps"][grid_key]["models"][model_name]
            pgd_m_grid = p41_m["pgd_margins"]
            pgd_f_grid = p41_m["pgd_falsified"]
            alpha_lb_grid = p41_m["methods"]["CROWN-Optimized"]["lb_by_budget"]
            alpha_ver_grid = p41_m["methods"]["CROWN-Optimized"]["verified_by_budget"]

            curve_rows: list[dict[str, Any]] = []
            complete_ver_grid = torch.zeros_like(alpha_ver_grid)
            complete_fals_grid = torch.zeros_like(pgd_f_grid)

            for k, (b_val, spec) in enumerate(grid_specs):
                inst_results, cas_sum = run_cascade_verification(
                    model=model,
                    spec=spec,
                    pgd_margins=pgd_m_grid[k],
                    pgd_falsified=pgd_f_grid[k],
                    alpha_lb=alpha_lb_grid[k],
                    alpha_verified=alpha_ver_grid[k],
                    split_mode="relu_split",
                    timeout=45.0,
                    device=device,
                    pgd_order="before",
                    model_name=model_name,
                    onnx_path=onnx_paths[model_name],
                )

                ver_k = torch.tensor(
                    [r.status in ("safe-incomplete", "safe-incomplete-root", "safe") for r in inst_results],
                    dtype=torch.bool,
                )
                fals_k = torch.tensor([r.status in ("unsafe-pgd", "unsafe-bab") for r in inst_results], dtype=torch.bool)
                complete_ver_grid[k] = ver_k
                complete_fals_grid[k] = fals_k

                ver_corr = int(ver_k[correct_mask].sum().item())
                ver_wrong = int(ver_k[wrong_mask].sum().item())

                rec = {
                    "budget": float(b_val),
                    **cas_sum,
                    "verified_correct80": ver_corr,
                    "certified_survival_correct80": float(ver_corr / 80.0),
                    "certified_accuracy_all100": float(ver_corr / 100.0),
                    "verified_wrong20": ver_wrong,
                    "certified_wrong_stability_20": float(ver_wrong / 20.0),
                }
                curve_rows.append(rec)

                phase_csv_rows.append(
                    {
                        "grid": grid_key,
                        "budget": float(b_val),
                        "model": model_name,
                        "safe_incomplete": cas_sum["counts"]["safe-incomplete"],
                        "safe_bab": cas_sum["counts"]["safe"],
                        "unsafe_pgd": cas_sum["counts"]["unsafe-pgd"],
                        "unsafe_bab": cas_sum["counts"]["unsafe-bab"],
                        "unknown": cas_sum["counts"]["unknown"],
                        "verified_total": cas_sum["verified_total"],
                        "falsified_total": cas_sum["falsified_total"],
                        "certified_accuracy_all100": rec["certified_accuracy_all100"],
                        "certified_survival_correct80": rec["certified_survival_correct80"],
                        "bab_called": cas_sum["bab_called"],
                        "bab_resolved": cas_sum["bab_resolved"],
                        "bab_total_time_sec": cas_sum["bab_total_time_sec"],
                        "bab_mean_domains": cas_sum["bab_mean_domains"],
                    }
                )
                if cas_sum["bab_called"] > 0:
                    print(
                        f"  [{grid_key}] {model_name:11s} b={b_val:<5g} | "
                        f"safe-inc={cas_sum['counts']['safe-incomplete']:2d}, safe={cas_sum['counts']['safe']:2d}, "
                        f"unsafe={cas_sum['falsified_total']:2d} (bab={cas_sum['counts']['unsafe-bab']}), "
                        f"unk={cas_sum['counts']['unknown']:2d} | BaB {cas_sum['bab_total_time_sec']:.2f}s"
                    )

            summary["p1_complete"][grid_key]["models"][model_name] = {"curve": curve_rows}

            # Compute complete vs alpha-CROWN certified radii and PGD empirical radii
            alpha_cert_r = _contiguous_max_certified(budgets, alpha_ver_grid)
            comp_cert_r = _contiguous_max_certified(budgets, complete_ver_grid)

            # Exact first falsifying budget (inf if never falsified up to max_budget)
            first_fals_exact = torch.full((100,), float("inf"), dtype=torch.float32)
            for k in range(len(budgets) - 1, -1, -1):
                first_fals_exact = torch.where(
                    complete_fals_grid[k], torch.full_like(first_fals_exact, budgets[k]), first_fals_exact
                )

            summary["radii_comparison"][grid_key][model_name] = compute_radii_comparison_metrics(
                budgets=budgets,
                alpha_cert_r=alpha_cert_r,
                comp_cert_r=comp_cert_r,
                first_fals_exact=first_fals_exact,
                near_mask=near_mask,
                far_mask=far_mask,
                censor_cap=censor_cap,
            )

    # 2. Direct input_split vs relu_split benchmark on low-dim (P2a) and 21-23D (P1 s=3, P1 eps=0.075, P3b)
    print("\n[Section 2] Comparing input_split vs relu_split on selected properties...")
    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta, scaler_params, scale=1.0, active_indices=mutable_indices_p2
    )
    p2a_pf_spec = build_p2a_mutable_robustness(
        X_bench, c_ref, mutable_indices=mutable_indices_p2, eps=eps_pf_p2a_s1, delta=0.0, name_override="P2a_pf_s1"
    )
    p2a_iso_spec = build_p2a_mutable_robustness(
        X_bench, c_ref, mutable_indices=mutable_indices_p2, eps=0.05, delta=0.0, name_override="P2a_iso_005"
    )
    p3b_spec = build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="q10_q90", delta=0.0)

    split_targets: list[tuple[str, BoxSpecification, dict[str, Any], int | None]] = [
        ("P2a_pf_s1 (9 dims)", p2a_pf_spec, p41_cache["multiproperty"]["P2a_pf_s1"], None),
        ("P2a_iso_005 (9 dims)", p2a_iso_spec, p41_cache["multiproperty"]["P2a_iso_005"], None),
        ("P1_pf_s3 (21 dims)", pf_specs[2][1], p41_cache["p1_sweeps"]["per_feature_s"], 2),
        ("P1_iso_0075 (23 dims)", iso_specs[7][1], p41_cache["p1_sweeps"]["isotropic_eps"], 7),
        ("P3b_q10_q90 (23 dims)", p3b_spec, p41_cache["multiproperty"]["P3b_high_risk_q10_q90"], None),
    ]

    for label, spec, cache_node, k_idx in split_targets:
        for model_name, model in models.items():
            m_node = cache_node["models"][model_name]
            if k_idx is None:
                pgd_m = m_node["pgd_margins"]
                pgd_f = m_node["pgd_falsified"]
                a_lb = m_node["methods"]["CROWN-Optimized"]["lb"]
                a_ver = m_node["methods"]["CROWN-Optimized"]["verified"]
            else:
                pgd_m = m_node["pgd_margins"][k_idx]
                pgd_f = m_node["pgd_falsified"][k_idx]
                a_lb = m_node["methods"]["CROWN-Optimized"]["lb_by_budget"][k_idx]
                a_ver = m_node["methods"]["CROWN-Optimized"]["verified_by_budget"][k_idx]

            for split_mode in ("relu_split", "input_split"):
                _, cas_sum = run_cascade_verification(
                    model=model,
                    spec=spec,
                    pgd_margins=pgd_m,
                    pgd_falsified=pgd_f,
                    alpha_lb=a_lb,
                    alpha_verified=a_ver,
                    split_mode=split_mode,
                    timeout=45.0,
                    device=device,
                    pgd_order="before",
                    model_name=model_name,
                    onnx_path=onnx_paths[model_name],
                )
                row = {
                    "target": label,
                    "model": model_name,
                    "split_mode": split_mode,
                    "total": cas_sum["total"],
                    "bab_called": cas_sum["bab_called"],
                    "bab_resolved": cas_sum["bab_resolved"],
                    "safe_incomplete": cas_sum["counts"]["safe-incomplete"],
                    "safe_bab": cas_sum["counts"]["safe"],
                    "unsafe_pgd": cas_sum["counts"]["unsafe-pgd"],
                    "unsafe_bab": cas_sum["counts"]["unsafe-bab"],
                    "unknown": cas_sum["counts"]["unknown"],
                    "bab_total_time_sec": cas_sum["bab_total_time_sec"],
                    "bab_mean_time_sec": cas_sum["bab_mean_time_sec"],
                    "bab_mean_domains": cas_sum["bab_mean_domains"],
                    "bab_max_domains": cas_sum["bab_max_domains"],
                }
                summary["split_comparison"].append(row)
                split_csv_rows.append(row)
                print(
                    f"  [{label:23s}] {model_name:11s} | {split_mode:11s} | "
                    f"called={cas_sum['bab_called']:2d}, res={cas_sum['bab_resolved']:2d}, "
                    f"safe={cas_sum['counts']['safe']:2d}, unk={cas_sum['counts']['unknown']:2d} | "
                    f"time={cas_sum['bab_total_time_sec']:6.2f}s | mean_dom={cas_sum['bab_mean_domains']:6.1f}"
                )

    # 3. Record full multi-property complete status (P1b, P2a, P2b, P3a, P3b, P3c)
    mp_to_split_target = {
        "P2a_pf_s1": "P2a_pf_s1 (9 dims)",
        "P2a_iso_005": "P2a_iso_005 (9 dims)",
        "P3b_high_risk_q10_q90": "P3b_q10_q90 (23 dims)",
    }
    for mp_key in ("P1b_pf_s1_d05", "P1b_iso_002_d05", "P2a_pf_s1", "P2a_iso_005", "P2b_directional", "P3a_high_risk_iqr", "P3b_high_risk_q10_q90", "P3c_high_risk_unconstrained"):
        summary["multiproperty_complete"][mp_key] = {}
        for model_name in models:
            m_node = p41_cache["multiproperty"][mp_key]["models"][model_name]
            pgd_f = m_node["pgd_falsified"]
            a_ver = m_node["methods"]["CROWN-Optimized"]["verified"]
            n_tot = int(a_ver.numel())
            n_safe_inc = int(a_ver.sum().item())
            n_fals = int(pgd_f.sum().item())
            n_unk_inc = n_tot - n_safe_inc - n_fals
            if n_unk_inc == 0:
                summary["multiproperty_complete"][mp_key][model_name] = {
                    "total": n_tot,
                    "safe_incomplete": n_safe_inc,
                    "safe_bab": 0,
                    "unsafe_pgd": n_fals,
                    "unsafe_bab": 0,
                    "unknown": 0,
                }
            else:
                target_label = mp_to_split_target.get(mp_key)
                assert target_label is not None, f"Unresolved incomplete cases for {mp_key} without BaB split entry"
                match = [
                    r for r in summary["split_comparison"]
                    if r["model"] == model_name and r["split_mode"] == "relu_split" and r["target"] == target_label
                ][0]
                summary["multiproperty_complete"][mp_key][model_name] = {
                    "total": match["total"],
                    "safe_incomplete": match["safe_incomplete"],
                    "safe_bab": match["safe_bab"],
                    "unsafe_pgd": match["unsafe_pgd"],
                    "unsafe_bab": match["unsafe_bab"],
                    "unknown": match["unknown"],
                }

    # Save artifacts
    json_path = results_dir / "phase4_3_abcrown_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    phase_csv_path = results_dir / "phase4_3_phase_diagram_table.csv"
    with open(phase_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(phase_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(phase_csv_rows)

    split_csv_path = results_dir / "phase4_3_split_comparison.csv"
    with open(split_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(split_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(split_csv_rows)

    fig1_path = figures_dir / "phase4_3_phase_diagram.png"
    fig2_path = figures_dir / "phase4_3_certified_vs_pgd_radii.png"
    _plot_phase_diagram(summary["p1_complete"], fig1_path)
    _plot_radii_scatter(
        summary["radii_comparison"],
        p41_cache["p1_sweeps"]["isotropic_eps"]["models"],
        eps_grid,
        near_mask.numpy(),
        fig2_path,
    )

    print(f"\nSaved JSON summary:   {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved phase CSV:      {phase_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved split CSV:      {split_csv_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 1:       {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure 2:       {fig2_path.relative_to(PROJECT_ROOT)}")


def recompute_radii_from_saved_summary() -> None:
    """Recompute radii_comparison metrics and regenerate Phase 4.3 figures from saved results."""
    data_dir = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    json_path = results_dir / "phase4_3_abcrown_summary.json"
    fig1_path = figures_dir / "phase4_3_phase_diagram.png"
    fig2_path = figures_dir / "phase4_3_certified_vs_pgd_radii.png"

    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    boundary_distance = benchmark["boundary_distance"]
    near_mask = torch.tensor([b == "near" for b in boundary_distance], dtype=torch.bool)
    far_mask = torch.tensor([b == "far" for b in boundary_distance], dtype=torch.bool)
    p41_cache = torch.load(results_dir / "phase4_1_per_profile_bounds.pt", weights_only=False)

    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    censor_caps = {"per_feature_s": 6.0, "isotropic_eps": 0.17}
    for grid_key, cap in censor_caps.items():
        budgets = [float(b) for b in summary["p1_complete"][grid_key]["budgets"]]
        max_b = float(budgets[-1])
        for model_name in ("MLP-Shallow", "MLP-Deep"):
            rd = summary["radii_comparison"][grid_key][model_name]
            alpha_cert_r = torch.tensor(rd["alpha_cert_radii"], dtype=torch.float32)
            comp_cert_r = torch.tensor(rd["complete_cert_radii"], dtype=torch.float32)
            if "first_falsifying_radii" in rd:
                vals = [float("inf") if v is None else float(v) for v in rd["first_falsifying_radii"]]
            else:
                vals = [
                    float("inf") if float(v) > max_b + 1e-6 else float(v)
                    for v in rd["pgd_first_falsifying_censored"]
                ]
            first_fals_exact = torch.tensor(vals, dtype=torch.float32)
            summary["radii_comparison"][grid_key][model_name] = compute_radii_comparison_metrics(
                budgets=budgets,
                alpha_cert_r=alpha_cert_r,
                comp_cert_r=comp_cert_r,
                first_fals_exact=first_fals_exact,
                near_mask=near_mask,
                far_mask=far_mask,
                censor_cap=cap,
            )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    iso_budgets = [float(b) for b in summary["p1_complete"]["isotropic_eps"]["budgets"]]
    _plot_phase_diagram(summary["p1_complete"], fig1_path)
    _plot_radii_scatter(
        summary["radii_comparison"],
        p41_cache["p1_sweeps"]["isotropic_eps"]["models"],
        iso_budgets,
        near_mask.numpy(),
        fig2_path,
    )
    print(f"Recomputed radii_comparison in: {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Regenerated figure 1:           {fig1_path.relative_to(PROJECT_ROOT)}")
    print(f"Regenerated figure 2:           {fig2_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Microphase 4.3 complete verification.")
    parser.add_argument(
        "--recompute-radii",
        action="store_true",
        help="Recompute radii_comparison metrics and scatter plot from saved phase4_3_abcrown_summary.json.",
    )
    args = parser.parse_args()
    if args.recompute_radii:
        recompute_radii_from_saved_summary()
    else:
        run_microphase_4_3()
