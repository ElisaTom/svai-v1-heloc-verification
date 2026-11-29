import csv
import json
import math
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

from src.attacks import FirstFalsifyingResult, first_falsifying_eps
from src.benchmark import load_benchmark
from src.models import load_trained_model
from src.specifications import (
    build_p1_local_robustness,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)


def _check_sweep_sanity(res: FirstFalsifyingResult, grid: list[float], label: str) -> None:
    """Verify lab-style monotonicity and grid membership checks on first-falsifying budgets."""
    n = res.first_budget.shape[0]
    assert res.first_budget.shape == (n,), f"{label}: unexpected first_budget shape"
    assert bool(torch.isfinite(res.first_budget).any().item()), f"{label}: no instance falsified across grid"

    finite_vals = res.first_budget[torch.isfinite(res.first_budget)].tolist()
    for val in finite_vals:
        assert min(abs(val - g) for g in grid) < 1e-6, f"{label}: finite value {val} not in grid {grid}"

    cum_fracs = [float((res.first_budget <= g).float().mean().item()) for g in grid]
    for a, b in zip(cum_fracs, cum_fracs[1:]):
        assert a <= b + 1e-9, f"{label}: cumulative falsification fraction is not non-decreasing"

    for k in range(len(grid) - 1):
        dropped = res.falsified_by_budget[k] & (~res.falsified_by_budget[k + 1])
        assert not bool(dropped.any().item()), (
            f"{label}: {int(dropped.sum().item())} profile(s) falsified at {grid[k]} "
            f"were not falsified at {grid[k + 1]}"
        )


def _summarize_budget_curve(
    res: FirstFalsifyingResult,
    correct_mask: torch.Tensor,
    wrong_mask: torch.Tensor,
    near_mask: torch.Tensor,
    far_mask: torch.Tensor,
    good_correct_mask: torch.Tensor,
    bad_correct_mask: torch.Tensor,
) -> dict[str, Any]:
    """Compute cumulative stability, empirical accuracy and asymmetric directional statistics."""
    budgets = res.budgets
    fb = res.first_budget

    curve: list[dict[str, Any]] = []
    for idx, g in enumerate(budgets):
        fals_g = fb <= g
        fals_all = int(fals_g.sum().item())
        fals_corr = int(fals_g[correct_mask].sum().item())
        fals_wrong = int(fals_g[wrong_mask].sum().item())
        fals_near = int(fals_g[near_mask].sum().item())
        fals_far = int(fals_g[far_mask].sum().item())
        fals_good = int(fals_g[good_correct_mask].sum().item())
        fals_bad = int(fals_g[bad_correct_mask].sum().item())

        curve.append(
            {
                "budget": float(g),
                "falsified_all100": fals_all,
                "falsification_rate_all100": float(fals_all / 100.0),
                "stability_rate_all100": float((100 - fals_all) / 100.0),
                "falsified_correct80": fals_corr,
                "survival_rate_correct80": float((80 - fals_corr) / 80.0),
                "empirical_accuracy_all100": float((80 - fals_corr) / 100.0),
                "falsified_wrong20": fals_wrong,
                "falsification_rate_wrong20": float(fals_wrong / 20.0),
                "falsified_near50": fals_near,
                "falsification_rate_near50": float(fals_near / 50.0),
                "falsified_far50": fals_far,
                "falsification_rate_far50": float(fals_far / 50.0),
                "falsified_good_to_bad_40": fals_good,
                "falsification_rate_good_to_bad": float(fals_good / 40.0),
                "falsified_bad_to_good_40": fals_bad,
                "falsification_rate_bad_to_good": float(fals_bad / 40.0),
                "mean_unhinged_margin_at_step": float(res.margins_by_budget[idx].mean().item()),
            }
        )

    def _subset_radii_stats(mask: torch.Tensor) -> dict[str, Any]:
        sub = fb[mask]
        fin = sub[torch.isfinite(sub)]
        n_tot = int(mask.sum().item())
        n_fin = int(fin.numel())
        med_all = float(np.median(sub.numpy()))
        return {
            "total": n_tot,
            "falsified_count": n_fin,
            "unfalsified_count": n_tot - n_fin,
            "median_among_falsified": round(float(np.median(fin.numpy())), 6) if n_fin > 0 else None,
            "mean_among_falsified": round(float(fin.mean().item()), 6) if n_fin > 0 else None,
            "min_among_falsified": round(float(fin.min().item()), 6) if n_fin > 0 else None,
            "max_among_falsified": round(float(fin.max().item()), 6) if n_fin > 0 else None,
            "median_censored_all": round(med_all, 6) if math.isfinite(med_all) else None,
        }

    # Rank correlation between clean margin and first falsifying budget (censored at max_budget + 1)
    max_b = float(budgets[-1])
    clean_np = res.clean_margin.numpy()
    censored_np = torch.where(torch.isfinite(fb), fb, torch.full_like(fb, max_b + 1.0)).numpy()
    rho_all, p_all = spearmanr(clean_np, censored_np)

    near_np = near_mask.numpy()
    far_np = far_mask.numpy()
    rho_near, p_near = spearmanr(clean_np[near_np], censored_np[near_np])
    rho_far, p_far = spearmanr(clean_np[far_np], censored_np[far_np])

    fin_mask = torch.isfinite(fb)
    if int(fin_mask.sum().item()) >= 3:
        rho_fin, p_fin = spearmanr(clean_np[fin_mask.numpy()], fb[fin_mask].numpy())
    else:
        rho_fin, p_fin = float("nan"), float("nan")

    return {
        "budgets": [float(b) for b in budgets],
        "elapsed_sec": float(res.elapsed_sec),
        "curve": curve,
        "radii_summary": {
            "all100": _subset_radii_stats(torch.ones_like(correct_mask, dtype=torch.bool)),
            "correct80": _subset_radii_stats(correct_mask),
            "wrong20": _subset_radii_stats(wrong_mask),
            "near50": _subset_radii_stats(near_mask),
            "far50": _subset_radii_stats(far_mask),
            "good_correct40_to_bad": _subset_radii_stats(good_correct_mask),
            "bad_correct40_to_good": _subset_radii_stats(bad_correct_mask),
        },
        "clean_margin_vs_radius_correlation": {
            "spearman_rho_censored_all100": float(rho_all),
            "spearman_p_censored_all100": float(p_all),
            "spearman_rho_falsified_only": float(rho_fin) if not np.isnan(rho_fin) else None,
            "spearman_p_falsified_only": float(p_fin) if not np.isnan(p_fin) else None,
            "spearman_rho_near50": float(rho_near),
            "spearman_p_near50": float(p_near),
            "spearman_rho_far50": float(rho_far),
            "spearman_p_far50": float(p_far),
        },
    }


def _summarize_raw_feature_deltas(
    res: FirstFalsifyingResult,
    feature_names: list[str],
    domain_meta: dict[str, Any],
    scaler_params: dict[str, Any],
    good_correct_mask: torch.Tensor,
    bad_correct_mask: torch.Tensor,
) -> dict[str, Any]:
    """Translate first-step falsifying perturbations first_eta into original financial units."""
    data_rng = torch.tensor(scaler_params["data_range_"], dtype=torch.float32)
    delta_raw = res.first_eta * data_rng.unsqueeze(0)

    fin_mask = torch.isfinite(res.first_budget)
    good_fin_mask = fin_mask & good_correct_mask
    bad_fin_mask = fin_mask & bad_correct_mask

    per_feature: dict[str, Any] = {}
    for idx, feat_name in enumerate(feature_names):
        unit = domain_meta["features"][feat_name]["unit"]
        mutability = domain_meta["features"][feat_name]["mutability"]

        vals_all = delta_raw[fin_mask, idx]
        abs_all = vals_all.abs()

        vals_g2b = delta_raw[good_fin_mask, idx]
        vals_b2g = delta_raw[bad_fin_mask, idx]

        per_feature[feat_name] = {
            "index": int(idx),
            "unit": unit,
            "mutability": mutability,
            "falsified_count": int(fin_mask.sum().item()),
            "mean_abs_raw_delta": float(abs_all.mean().item()) if vals_all.numel() > 0 else 0.0,
            "median_abs_raw_delta": float(np.median(abs_all.numpy())) if vals_all.numel() > 0 else 0.0,
            "max_abs_raw_delta": float(abs_all.max().item()) if vals_all.numel() > 0 else 0.0,
            "good_to_bad_mean_signed_raw_delta": float(vals_g2b.mean().item()) if vals_g2b.numel() > 0 else None,
            "bad_to_good_mean_signed_raw_delta": float(vals_b2g.mean().item()) if vals_b2g.numel() > 0 else None,
        }

    return per_feature


def run_microphase_3_2() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark, domain metadata and trained models...")
    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    feature_names = domain_meta["feature_names"]
    ordinal_indices = [
        i for i, name in enumerate(feature_names) if domain_meta["features"][name].get("unit") == "ordinal_code"
    ]

    models = {
        "MLP-Shallow": load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt"),
        "MLP-Deep": load_trained_model("mlp_deep", models_dir / "mlp_deep.pt"),
    }

    X_bench = benchmark["X"].to(dtype=torch.float32)
    y_true = benchmark["y_true"]
    y_pred_shallow = benchmark["y_pred_shallow"]
    y_pred_deep = benchmark["y_pred_deep"]
    assert torch.equal(y_pred_shallow, y_pred_deep), "Benchmark consensus check failed"
    c_ref = y_pred_shallow.clone()

    strata = benchmark["strata"]
    strata_group = benchmark["strata_group"]
    boundary_distance = benchmark["boundary_distance"]

    correct_mask = torch.tensor([g in ("good_correct", "bad_correct") for g in strata_group], dtype=torch.bool)
    wrong_mask = torch.tensor([g in ("false_positive", "false_negative") for g in strata_group], dtype=torch.bool)
    near_mask = torch.tensor([b == "near" for b in boundary_distance], dtype=torch.bool)
    far_mask = torch.tensor([b == "far" for b in boundary_distance], dtype=torch.bool)
    good_correct_mask = torch.tensor([g == "good_correct" for g in strata_group], dtype=torch.bool)
    bad_correct_mask = torch.tensor([g == "bad_correct" for g in strata_group], dtype=torch.bool)

    s_grid = [1.0, 2.0, 3.0, 4.0, 5.0]
    eps_grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15]

    per_feature_specs = []
    for s_val in s_grid:
        eps_vec = build_per_feature_eps_vector(
            domain_meta,
            scaler_params,
            scale=s_val,
            freeze_ordinal=True,
        )
        spec_s = build_p1_local_robustness(X_bench, c_ref, eps=eps_vec, delta=0.0, scale_factor=s_val)
        per_feature_specs.append((s_val, spec_s))

    pf_results: dict[str, FirstFalsifyingResult] = {}
    iso_results: dict[str, FirstFalsifyingResult] = {}

    pf_summary: dict[str, Any] = {}
    iso_summary: dict[str, Any] = {}
    pf_raw_deltas: dict[str, Any] = {}
    iso_raw_deltas: dict[str, Any] = {}

    for model_name, model in models.items():
        print(f"\nRunning per-feature scale sweep s in {s_grid} on {model_name}...")
        res_pf = first_falsifying_eps(
            model,
            specs=per_feature_specs,
            steps=50,
            restarts=50,
            use_hinge=False,
            early_stop=False,
            seed=0,
            verify_each_step=True,
            frozen_indices=ordinal_indices,
        )
        _check_sweep_sanity(res_pf, s_grid, f"{model_name}_per_feature")
        pf_results[model_name] = res_pf
        pf_summary[model_name] = _summarize_budget_curve(
            res_pf,
            correct_mask,
            wrong_mask,
            near_mask,
            far_mask,
            good_correct_mask,
            bad_correct_mask,
        )
        pf_raw_deltas[model_name] = _summarize_raw_feature_deltas(
            res_pf,
            feature_names,
            domain_meta,
            scaler_params,
            good_correct_mask,
            bad_correct_mask,
        )

        print(f"Running isotropic eps sweep eps in {eps_grid} on {model_name}...")
        res_iso = first_falsifying_eps(
            model,
            x0=X_bench,
            target_class=c_ref,
            eps_grid=eps_grid,
            delta=0.0,
            steps=50,
            restarts=50,
            use_hinge=False,
            early_stop=False,
            seed=0,
            verify_each_step=True,
        )
        _check_sweep_sanity(res_iso, eps_grid, f"{model_name}_isotropic")
        iso_results[model_name] = res_iso
        iso_summary[model_name] = _summarize_budget_curve(
            res_iso,
            correct_mask,
            wrong_mask,
            near_mask,
            far_mask,
            good_correct_mask,
            bad_correct_mask,
        )
        iso_raw_deltas[model_name] = _summarize_raw_feature_deltas(
            res_iso,
            feature_names,
            domain_meta,
            scaler_params,
            good_correct_mask,
            bad_correct_mask,
        )

    # Export per-profile benchmark CSV with radii and raw deltas on key domain features
    key_raw_features = [
        ("ExternalRiskEstimate", 0),
        ("MSinceOldestTradeOpen", 1),
        ("NumSatisfactoryTrades", 4),
        ("PercentTradesNeverDelq", 7),
        ("MSinceMostRecentInqexcl7days", 14),
        ("NumInqLast6M", 15),
        ("NetFractionRevolvingBurden", 17),
    ]
    data_rng = scaler_params["data_range_"]

    radii_csv_path = results_dir / "phase3_2_benchmark_radii.csv"
    csv_cols = [
        "benchmark_id",
        "test_idx",
        "stratum",
        "stratum_group",
        "boundary_distance",
        "y_true",
        "c_ref",
        "clean_margin_shallow",
        "clean_margin_deep",
        "scale_star_shallow",
        "scale_star_deep",
        "eps_star_shallow",
        "eps_star_deep",
    ]
    for feat_name, _ in key_raw_features:
        csv_cols.append(f"pf_raw_delta_{feat_name}_shallow")
        csv_cols.append(f"pf_raw_delta_{feat_name}_deep")

    res_pf_s = pf_results["MLP-Shallow"]
    res_pf_d = pf_results["MLP-Deep"]
    res_iso_s = iso_results["MLP-Shallow"]
    res_iso_d = iso_results["MLP-Deep"]
    test_indices = benchmark["test_indices"]

    def _fmt_budget(val: float) -> float | str:
        return round(val, 6) if math.isfinite(val) else "inf"

    with open(radii_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for i in range(X_bench.shape[0]):
            s_sh = float(res_pf_s.first_budget[i].item())
            s_dp = float(res_pf_d.first_budget[i].item())
            e_sh = float(res_iso_s.first_budget[i].item())
            e_dp = float(res_iso_d.first_budget[i].item())
            row: dict[str, Any] = {
                "benchmark_id": i,
                "test_idx": int(test_indices[i].item()),
                "stratum": strata[i],
                "stratum_group": strata_group[i],
                "boundary_distance": boundary_distance[i],
                "y_true": int(y_true[i].item()),
                "c_ref": int(c_ref[i].item()),
                "clean_margin_shallow": round(float(res_pf_s.clean_margin[i].item()), 6),
                "clean_margin_deep": round(float(res_pf_d.clean_margin[i].item()), 6),
                "scale_star_shallow": _fmt_budget(s_sh),
                "scale_star_deep": _fmt_budget(s_dp),
                "eps_star_shallow": _fmt_budget(e_sh),
                "eps_star_deep": _fmt_budget(e_dp),
            }
            for feat_name, f_idx in key_raw_features:
                rng_val = float(data_rng[f_idx])
                row[f"pf_raw_delta_{feat_name}_shallow"] = (
                    round(float(res_pf_s.first_eta[i, f_idx].item()) * rng_val, 4)
                    if math.isfinite(s_sh)
                    else "nan"
                )
                row[f"pf_raw_delta_{feat_name}_deep"] = (
                    round(float(res_pf_d.first_eta[i, f_idx].item()) * rng_val, 4)
                    if math.isfinite(s_dp)
                    else "nan"
                )
            writer.writerow(row)
    print(f"\nSaved per-profile radii CSV: {radii_csv_path.relative_to(PROJECT_ROOT)}")

    summary_payload = {
        "margin_note": (
            "mean_unhinged_margin_at_step reflects unhinged PGD (use_hinge=False, early_stop=False) "
            "and can be used directly as empirical upper bounds (UB) for Phase 4 UB-LB margin gaps."
        ),
        "per_feature_scale_sweep": {
            "grid": s_grid,
            "freeze_ordinal": True,
            "models": pf_summary,
            "raw_unit_deltas": pf_raw_deltas,
        },
        "isotropic_eps_sweep": {
            "grid": eps_grid,
            "models": iso_summary,
            "raw_unit_deltas": iso_raw_deltas,
        },
    }
    summary_json_path = results_dir / "phase3_2_eps_sweep_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved sweep summary JSON: {summary_json_path.relative_to(PROJECT_ROOT)}")

    # Plot 2-panel Microphase 3.2 figure (strictly sentence case, no Oxford comma)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300)

    # Left panel: cumulative falsification step curves over per-feature scale s
    ax_left = axes[0]
    s_plot = [0.0] + s_grid

    def _step_pct(res: FirstFalsifyingResult, mask: torch.Tensor | None = None) -> list[float]:
        fb = res.first_budget if mask is None else res.first_budget[mask]
        return [0.0] + [100.0 * float((fb <= g).float().mean().item()) for g in s_grid]

    step_curves = [
        (res_pf_s, None, "#1f77b4", "-", "o", "MLP-Shallow all profiles (n=100)"),
        (res_pf_d, None, "#ff7f0e", "--", "s", "MLP-Deep all profiles (n=100)"),
        (res_pf_s, near_mask, "#17becf", "-", "^", "MLP-Shallow near-boundary (n=50)"),
        (res_pf_d, near_mask, "#d62728", "--", "v", "MLP-Deep near-boundary (n=50)"),
        (res_pf_s, far_mask, "#2ca02c", "-", "D", "MLP-Shallow far-from-boundary (n=50)"),
        (res_pf_d, far_mask, "#9467bd", "--", "P", "MLP-Deep far-from-boundary (n=50)"),
    ]
    for res_m, m_mask, col, ls, mk, lbl in step_curves:
        y_pct = _step_pct(res_m, m_mask)
        ax_left.step(s_plot, y_pct, where="post", color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5.0, label=lbl)

    ax_left.set_xticks(s_plot)
    ax_left.set_xlabel("Per-feature perturbation scale s (ordinal features frozen)", fontsize=10)
    ax_left.set_ylabel("Cumulative falsified profiles (%)", fontsize=10)
    ax_left.set_title("Empirical falsification rate across per-feature scale", fontsize=11)
    ax_left.set_ylim(-3, 126)
    ax_left.grid(True, linestyle=":", alpha=0.55)
    ax_left.legend(loc="upper center", ncol=2, fontsize=7.6, framealpha=0.92)

    # Right panel: clean margin vs first falsifying isotropic eps* on MLP-Shallow
    ax_right = axes[1]
    clean_s = res_iso_s.clean_margin.numpy()
    eps_s = res_iso_s.first_budget.numpy()
    censored_y = 0.175
    plot_y = np.where(np.isfinite(eps_s), eps_s, censored_y)

    rng = np.random.default_rng(0)
    jitter_y = rng.uniform(-0.0011, 0.0011, size=len(plot_y))
    plot_y_j = plot_y + jitter_y

    ax_right.axhline(0.15, color="gray", linestyle=":", linewidth=1.1, label="Max tested radius (eps = 0.15)")
    scatter_groups = [
        ("Good correct (Good -> Bad)", good_correct_mask.numpy(), "#2ca02c", "o"),
        ("Bad correct (Bad -> Good)", bad_correct_mask.numpy(), "#d62728", "s"),
        ("Misclassified (FP/FN)", wrong_mask.numpy(), "#9467bd", "^"),
    ]
    for lbl, g_mask, col, mk in scatter_groups:
        ax_right.scatter(
            clean_s[g_mask],
            plot_y_j[g_mask],
            color=col,
            marker=mk,
            s=42,
            alpha=0.82,
            edgecolors="black",
            linewidths=0.45,
            label=lbl,
        )

    rho_sh = iso_summary["MLP-Shallow"]["clean_margin_vs_radius_correlation"]["spearman_rho_censored_all100"]
    ax_right.text(
        0.03,
        0.95,
        f"Spearman $\\rho$ = {rho_sh:.3f} (n=100)",
        transform=ax_right.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "gray", "linewidth": 0.6},
    )

    ax_right.set_yticks(eps_grid + [censored_y])
    ax_right.set_yticklabels([f"{g:g}" for g in eps_grid] + [">0.15"], fontsize=8.0)
    ax_right.set_xlabel("Clean predicted-class margin $f_c(x_0) - f_{1-c}(x_0)$ (MLP-Shallow)", fontsize=10)
    ax_right.set_ylabel("First falsifying isotropic radius $\\varepsilon_{\\mathrm{PGD}}^*(x_0)$", fontsize=10)
    ax_right.set_title("Clean margin vs empirical falsification radius", fontsize=11)
    ax_right.grid(True, linestyle=":", alpha=0.55)
    ax_right.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    fig_path = figures_dir / "phase3_2_eps_sweep.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved figure: {fig_path.relative_to(PROJECT_ROOT)}")

    # Print readable console summary
    print("\n--- Per-feature scale sweep s in [1..5] ---")
    for model_name in models:
        ms = pf_summary[model_name]
        print(f"\nModel: {model_name} (t={ms['elapsed_sec']:.2f}s)")
        for row in ms["curve"]:
            print(
                f"  s={row['budget']:<3g} | fals100={row['falsified_all100']:>2}/100 (stab={100*row['stability_rate_all100']:>5.1f}%) "
                f"| surv80={100*row['survival_rate_correct80']:>5.1f}% (emp_acc={100*row['empirical_accuracy_all100']:>4.1f}%) "
                f"| near={row['falsified_near50']:>2}/50 far={row['falsified_far50']:>2}/50 "
                f"| G->B={row['falsified_good_to_bad_40']:>2}/40 B->G={row['falsified_bad_to_good_40']:>2}/40"
            )
        rs = ms["radii_summary"]
        print(
            f"  Median s* (falsified): all={rs['all100']['median_among_falsified']}, "
            f"near={rs['near50']['median_among_falsified']}, far={rs['far50']['median_among_falsified']}, "
            f"G->B={rs['good_correct40_to_bad']['median_among_falsified']}, B->G={rs['bad_correct40_to_good']['median_among_falsified']}"
        )
        corr = ms["clean_margin_vs_radius_correlation"]
        print(f"  Spearman(clean_margin, s*): rho={corr['spearman_rho_censored_all100']:.4f} (p={corr['spearman_p_censored_all100']:.2e})")

    print("\n--- Isotropic eps sweep ---")
    for model_name in models:
        ms = iso_summary[model_name]
        print(f"\nModel: {model_name} (t={ms['elapsed_sec']:.2f}s)")
        for row in ms["curve"]:
            print(
                f"  eps={row['budget']:<5g} | fals100={row['falsified_all100']:>2}/100 (stab={100*row['stability_rate_all100']:>5.1f}%) "
                f"| surv80={100*row['survival_rate_correct80']:>5.1f}% (emp_acc={100*row['empirical_accuracy_all100']:>4.1f}%) "
                f"| near={row['falsified_near50']:>2}/50 far={row['falsified_far50']:>2}/50 "
                f"| G->B={row['falsified_good_to_bad_40']:>2}/40 B->G={row['falsified_bad_to_good_40']:>2}/40"
            )
        rs = ms["radii_summary"]
        print(
            f"  Median eps* (falsified): all={rs['all100']['median_among_falsified']}, "
            f"near={rs['near50']['median_among_falsified']}, far={rs['far50']['median_among_falsified']}, "
            f"G->B={rs['good_correct40_to_bad']['median_among_falsified']}, B->G={rs['bad_correct40_to_good']['median_among_falsified']}"
        )
        corr = ms["clean_margin_vs_radius_correlation"]
        print(f"  Spearman(clean_margin, eps*): rho={corr['spearman_rho_censored_all100']:.4f} (p={corr['spearman_p_censored_all100']:.2e})")

    print("\n--- Mean raw feature delta at first falsifying scale s* (unhinged PGD, MLP-Shallow) ---")
    for feat_name, _ in key_raw_features:
        info = pf_raw_deltas["MLP-Shallow"][feat_name]
        print(
            f"  {feat_name:<28} ({info['unit']:<12}): mean|d|={info['mean_abs_raw_delta']:.3f}, "
            f"med|d|={info['median_abs_raw_delta']:.3f}, G->B={info['good_to_bad_mean_signed_raw_delta']:+.3f}, "
            f"B->G={info['bad_to_good_mean_signed_raw_delta']:+.3f}"
        )


if __name__ == "__main__":
    run_microphase_3_2()
