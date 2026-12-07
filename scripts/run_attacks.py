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
import torch.nn as nn
import torch.nn.functional as F

from src.attacks import (
    AttackResult,
    fgsm_attack,
    fgsm_attack_spec,
    pgd_falsify,
    pgd_falsify_spec,
    random_box_search,
    spec_score_margin,
    verify_attack_result,
)
from src.benchmark import load_benchmark
from src.models import classification_margin, load_trained_model
from src.specifications import (
    INPUT_DIM,
    BoxSpecification,
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_p2b_directional_improving,
    build_p3_high_risk_region,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)


def summarize_attack_metrics(
    result: AttackResult,
    correct_mask: torch.Tensor,
    wrong_mask: torch.Tensor,
    near_mask: torch.Tensor,
    far_mask: torch.Tensor,
) -> dict[str, Any]:
    """Summarize falsification rates, survival rates and margins over the 100-profile benchmark."""
    falsified = result.falsified.cpu()
    margin = result.best_margin.cpu()

    falsified_all100 = int(falsified.sum().item())
    falsification_rate_all100 = float(falsified.float().mean().item())
    stability_rate_all100 = 1.0 - falsification_rate_all100

    falsified_correct80 = int(falsified[correct_mask].sum().item())
    survival_rate_correct80 = float((~falsified[correct_mask]).float().mean().item())
    accuracy_under_attack_all100 = float((80 - falsified_correct80) / 100.0)

    falsified_wrong20 = int(falsified[wrong_mask].sum().item())
    falsification_rate_wrong20 = float(falsified[wrong_mask].float().mean().item())

    falsification_rate_near50 = float(falsified[near_mask].float().mean().item())
    falsification_rate_far50 = float(falsified[far_mask].float().mean().item())

    return {
        "falsified_all100": falsified_all100,
        "falsification_rate_all100": falsification_rate_all100,
        "stability_rate_all100": stability_rate_all100,
        "falsified_correct80": falsified_correct80,
        "survival_rate_correct80": survival_rate_correct80,
        "accuracy_under_attack_all100": accuracy_under_attack_all100,
        "falsified_wrong20": falsified_wrong20,
        "falsification_rate_wrong20": falsification_rate_wrong20,
        "falsification_rate_near50": falsification_rate_near50,
        "falsification_rate_far50": falsification_rate_far50,
        "margin_min": float(margin.min().item()),
        "margin_median": float(margin.median().item()),
        "margin_mean": float(margin.mean().item()),
        "near50_margin_mean": float(margin[near_mask].mean().item()),
        "far50_margin_mean": float(margin[far_mask].mean().item()),
        "steps_executed": int(result.steps_executed),
        "elapsed_sec": float(result.elapsed_sec),
    }


def _evaluate_transfer_result(
    target_model: nn.Module,
    source_result: AttackResult,
    spec: BoxSpecification,
) -> AttackResult:
    """Evaluate adversarial inputs crafted on a surrogate model on the target model."""
    target_model.eval()
    x_adv = source_result.x_adv.detach().clone()
    with torch.no_grad():
        clean_logits = target_model(spec.x0)
        adv_logits = target_model(x_adv)
        clean_margin = classification_margin(clean_logits, spec.target_class).detach()
        adv_margin = classification_margin(adv_logits, spec.target_class).detach()

    return AttackResult(
        best_margin=adv_margin,
        x_adv=x_adv,
        eta=(x_adv - spec.x0).detach(),
        falsified=(adv_margin <= float(spec.delta)),
        clean_margin=clean_margin,
        steps_executed=source_result.steps_executed,
        elapsed_sec=source_result.elapsed_sec,
        metadata={"method": "transfer_pgd50_10r"},
    )


def run_blackboard_toy_check() -> dict[str, Any]:
    """Verify FGSM vs PGD falsification on the 2D blackboard toy network."""
    def f_toy(x: torch.Tensor) -> torch.Tensor:
        val = 2.0 * F.relu(x[:, 0] - x[:, 1]) - F.relu(x[:, 0] + x[:, 1]) + 1.6
        return val.unsqueeze(1)

    x0_toy = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    eps_toy = 0.4
    lb_toy = (x0_toy - eps_toy).clamp(0.0, 1.0)
    ub_toy = (x0_toy + eps_toy).clamp(0.0, 1.0)

    with torch.no_grad():
        m0 = float(spec_score_margin(f_toy(x0_toy)).item())
    assert abs(m0 - 1.1) < 1e-6, f"Expected f_toy(x0)=1.1, got {m0}"

    fgsm_res = fgsm_attack(
        f_toy,
        x0_toy,
        target_class=None,
        eps=eps_toy,
        delta=0.0,
        objective="margin",
        spec_fn=spec_score_margin,
        domain=(0.0, 1.0),
    )
    verify_attack_result(
        f_toy,
        fgsm_res,
        x_L=lb_toy,
        x_U=ub_toy,
        target_class=None,
        delta=0.0,
        spec_fn=spec_score_margin,
    )
    assert torch.allclose(fgsm_res.x_adv, torch.tensor([[0.6, 0.9]]), atol=1e-6)
    assert abs(float(fgsm_res.best_margin.item()) - 0.1) < 1e-6
    assert not bool(fgsm_res.falsified.item())

    pgd_res = pgd_falsify(
        f_toy,
        x0_toy,
        target_class=None,
        eps=eps_toy,
        delta=0.0,
        spec_fn=spec_score_margin,
        steps=30,
        restarts=10,
        early_stop=False,
        use_hinge=False,
        seed=0,
    )
    verify_attack_result(
        f_toy,
        pgd_res,
        x_L=lb_toy,
        x_U=ub_toy,
        target_class=None,
        delta=0.0,
        spec_fn=spec_score_margin,
    )
    pgd_m = float(pgd_res.best_margin.item())
    assert bool(pgd_res.falsified.item()), "PGD failed to falsify toy blackboard network"
    assert pgd_m >= -0.20 - 1e-5, f"PGD margin {pgd_m} below theoretical box minimum -0.20"

    return {
        "clean_margin": m0,
        "fgsm_x_adv": [round(float(v), 6) for v in fgsm_res.x_adv[0].tolist()],
        "fgsm_margin": float(fgsm_res.best_margin.item()),
        "fgsm_falsified": bool(fgsm_res.falsified.item()),
        "pgd_x_adv": [round(float(v), 6) for v in pgd_res.x_adv[0].tolist()],
        "pgd_margin": pgd_m,
        "pgd_falsified": bool(pgd_res.falsified.item()),
        "theoretical_box_min": -0.20,
        "passed": True,
    }


def _to_raw_vector(x_norm: torch.Tensor, scaler_params: dict[str, Any]) -> list[float]:
    d_min = torch.tensor(scaler_params["data_min_"], dtype=torch.float32)
    d_rng = torch.tensor(scaler_params["data_range_"], dtype=torch.float32)
    raw = x_norm.detach().cpu().view(-1) * d_rng + d_min
    return [round(float(v), 4) for v in raw.tolist()]


def run_attacks() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark, training tensors and trained models...")
    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    feature_names = domain_meta["feature_names"]
    mutable_indices_p2 = [int(i) for i in domain_meta["mutable_indices_p2"]]
    ordinal_indices = [
        i for i, name in enumerate(feature_names) if domain_meta["features"][name].get("unit") == "ordinal_code"
    ]

    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    X_train_raw = torch.load(data_dir / "X_train_raw.pt", weights_only=True)

    models = {
        "MLP-Shallow": load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt"),
        "MLP-Deep": load_trained_model("mlp_deep", models_dir / "mlp_deep.pt"),
    }

    X_bench = benchmark["X"].to(dtype=torch.float32)
    y_pred_shallow = benchmark["y_pred_shallow"]
    y_pred_deep = benchmark["y_pred_deep"]
    assert torch.equal(y_pred_shallow, y_pred_deep), "Benchmark consensus check failed"
    c_ref = y_pred_shallow.clone()

    strata_group = benchmark["strata_group"]
    boundary_distance = benchmark["boundary_distance"]
    correct_mask = torch.tensor([g in ("good_correct", "bad_correct") for g in strata_group], dtype=torch.bool)
    wrong_mask = torch.tensor([g in ("false_positive", "false_negative") for g in strata_group], dtype=torch.bool)
    near_mask = torch.tensor([b == "near" for b in boundary_distance], dtype=torch.bool)
    far_mask = torch.tensor([b == "far" for b in boundary_distance], dtype=torch.bool)
    good_correct_mask = torch.tensor([g == "good_correct" for g in strata_group], dtype=torch.bool)

    assert int(correct_mask.sum().item()) == 80
    assert int(wrong_mask.sum().item()) == 20
    assert int(near_mask.sum().item()) == 50
    assert int(far_mask.sum().item()) == 50
    assert int(good_correct_mask.sum().item()) == 40

    # Section A: Blackboard toy check
    print("\n[Section A] Running blackboard toy network sanity check...")
    toy_summary = run_blackboard_toy_check()
    print(
        f"Toy check passed | FGSM margin={toy_summary['fgsm_margin']:+.3f} (x'={toy_summary['fgsm_x_adv']}), "
        f"PGD margin={toy_summary['pgd_margin']:+.3f} (x'={toy_summary['pgd_x_adv']})"
    )

    # Section B: Attack comparison table on MLP-Shallow and MLP-Deep
    print("\n[Section B] Running attack comparison table on benchmark_100...")
    eps_pf_s1 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=1.0, freeze_ordinal=True)
    eps_pf_s2 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=2.0, freeze_ordinal=True)
    eps_pf_s3 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=3.0, freeze_ordinal=True)

    budgets: list[dict[str, Any]] = [
        {
            "budget_id": "p1_pf_s1",
            "label": "P1 per-feature (s=1.0)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s1, delta=0.0, scale_factor=1.0),
            "frozen_indices": ordinal_indices,
        },
        {
            "budget_id": "p1_pf_s2",
            "label": "P1 per-feature (s=2.0)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s2, delta=0.0, scale_factor=2.0),
            "frozen_indices": ordinal_indices,
        },
        {
            "budget_id": "p1_pf_s3",
            "label": "P1 per-feature (s=3.0)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s3, delta=0.0, scale_factor=3.0),
            "frozen_indices": ordinal_indices,
        },
        {
            "budget_id": "p1_iso_002",
            "label": "P1 isotropic (eps=0.02)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.0),
            "frozen_indices": None,
        },
        {
            "budget_id": "p1_iso_005",
            "label": "P1 isotropic (eps=0.05)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=0.05, delta=0.0),
            "frozen_indices": None,
        },
        {
            "budget_id": "p1_iso_010",
            "label": "P1 isotropic (eps=0.10)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=0.10, delta=0.0),
            "frozen_indices": None,
        },
        {
            "budget_id": "p1_iso_015",
            "label": "P1 isotropic (eps=0.15)",
            "spec": build_p1_local_robustness(X_bench, c_ref, eps=0.15, delta=0.0),
            "frozen_indices": None,
        },
    ]

    attack_configs = [
        ("FGSM (CE)", lambda m, s: fgsm_attack_spec(m, s, objective="ce")),
        ("FGSM (margin)", lambda m, s: fgsm_attack_spec(m, s, objective="margin")),
        (
            "PGD-20 (1 start, x0)",
            lambda m, s: pgd_falsify_spec(m, s, steps=20, restarts=1, random_start=False, use_hinge=False, early_stop=False, seed=0),
        ),
        (
            "PGD-20 (10 restarts)",
            lambda m, s: pgd_falsify_spec(m, s, steps=20, restarts=10, use_hinge=False, early_stop=False, seed=0),
        ),
        (
            "PGD-50 (10 restarts)",
            lambda m, s: pgd_falsify_spec(m, s, steps=50, restarts=10, use_hinge=False, early_stop=False, seed=0),
        ),
        (
            "PGD-50 (50 restarts)",
            lambda m, s: pgd_falsify_spec(m, s, steps=50, restarts=50, use_hinge=False, early_stop=False, seed=0),
        ),
        (
            "PGD-50 (50 restarts, hinge+early_stop)",
            lambda m, s: pgd_falsify_spec(m, s, steps=50, restarts=50, use_hinge=True, early_stop=True, seed=0),
        ),
    ]

    comparison_rows: list[dict[str, Any]] = []
    comparison_nested: dict[str, dict[str, dict[str, Any]]] = {}
    pgd50_10r_results: dict[tuple[str, str], AttackResult] = {}

    for b_cfg in budgets:
        b_id = b_cfg["budget_id"]
        spec: BoxSpecification = b_cfg["spec"]
        frozen_idx = b_cfg["frozen_indices"]
        comparison_nested[b_id] = {}

        for model_name, model in models.items():
            comparison_nested[b_id][model_name] = {}
            results_for_pair: dict[str, AttackResult] = {}

            for atk_name, atk_fn in attack_configs:
                res = atk_fn(model, spec)
                diag = verify_attack_result(
                    model,
                    res,
                    spec.x_L,
                    spec.x_U,
                    spec.target_class,
                    delta=spec.delta,
                    frozen_indices=frozen_idx,
                    x0_ref=spec.x0,
                )
                metrics = summarize_attack_metrics(res, correct_mask, wrong_mask, near_mask, far_mask)
                metrics["verification_diag"] = diag
                comparison_nested[b_id][model_name][atk_name] = metrics
                results_for_pair[atk_name] = res

                if atk_name == "PGD-50 (10 restarts)":
                    pgd50_10r_results[(b_id, model_name)] = res

                row = {
                    "budget_id": b_id,
                    "budget_label": b_cfg["label"],
                    "model": model_name,
                    "attack": atk_name,
                    "category": "whitebox",
                    **{k: v for k, v in metrics.items() if k != "verification_diag"},
                }
                comparison_rows.append(row)

            # Assert FGSM (CE) == FGSM (margin) on binary HELOC
            res_ce = results_for_pair["FGSM (CE)"]
            res_mg = results_for_pair["FGSM (margin)"]
            fgsm_count_ce = int(res_ce.falsified.sum().item())
            fgsm_count_mg = int(res_mg.falsified.sum().item())
            fgsm_max_diff = float(torch.max(torch.abs(res_ce.best_margin - res_mg.best_margin)).item())
            assert fgsm_count_ce == fgsm_count_mg, (
                f"FGSM CE vs margin mismatch on {model_name} {b_id}: {fgsm_count_ce} vs {fgsm_count_mg} (max_diff={fgsm_max_diff:.3e})"
            )

            # Assert PGD-50 (50r) dominates PGD-50 (10r) pointwise on unhinged margin
            res_p50_10 = results_for_pair["PGD-50 (10 restarts)"]
            res_p50_50 = results_for_pair["PGD-50 (50 restarts)"]
            max_pointwise_excess = float(torch.max(res_p50_50.best_margin - res_p50_10.best_margin).item())
            assert max_pointwise_excess <= 1e-6, (
                f"PGD-50 (50r) worse than PGD-50 (10r) on {model_name} {b_id}: max_excess={max_pointwise_excess:.3e}"
            )

            # Assert hinge+early_stop matches unhinged PGD-50 (50r) falsification count
            res_hinge = results_for_pair["PGD-50 (50 restarts, hinge+early_stop)"]
            assert int(res_hinge.falsified.sum().item()) == int(res_p50_50.falsified.sum().item()), (
                f"Hinge+early_stop mismatch on {model_name} {b_id}: "
                f"{int(res_hinge.falsified.sum().item())} vs {int(res_p50_50.falsified.sum().item())}"
            )

    # Section C: Three gradient masking sanity checks
    print("\n[Section C] Running gradient masking sanity checks...")
    gm_checks: dict[str, Any] = {
        "check1_pgd_beats_fgsm": {},
        "check2_whitebox_beats_blackbox": {},
        "check3_unbounded_eps1": {},
    }

    # Check 1: PGD beats FGSM
    for b_cfg in budgets:
        b_id = b_cfg["budget_id"]
        gm_checks["check1_pgd_beats_fgsm"][b_id] = {}
        for model_name in models:
            fgsm_m = comparison_nested[b_id][model_name]["FGSM (margin)"]
            p20_10_m = comparison_nested[b_id][model_name]["PGD-20 (10 restarts)"]
            p50_50_m = comparison_nested[b_id][model_name]["PGD-50 (50 restarts)"]

            assert p20_10_m["falsified_all100"] >= fgsm_m["falsified_all100"]
            assert p50_50_m["falsified_all100"] >= fgsm_m["falsified_all100"]
            assert p20_10_m["margin_mean"] <= fgsm_m["margin_mean"] + 1e-6
            assert p50_50_m["margin_mean"] <= fgsm_m["margin_mean"] + 1e-6

            gm_checks["check1_pgd_beats_fgsm"][b_id][model_name] = {
                "fgsm_falsified": fgsm_m["falsified_all100"],
                "pgd20_10r_falsified": p20_10_m["falsified_all100"],
                "pgd50_50r_falsified": p50_50_m["falsified_all100"],
                "fgsm_margin_mean": fgsm_m["margin_mean"],
                "pgd20_10r_margin_mean": p20_10_m["margin_mean"],
                "pgd50_50r_margin_mean": p50_50_m["margin_mean"],
                "passed": True,
            }

    # Check 2: White-box beats Transfer & Random Black-box
    for b_cfg in budgets:
        b_id = b_cfg["budget_id"]
        spec = b_cfg["spec"]
        frozen_idx = b_cfg["frozen_indices"]
        gm_checks["check2_whitebox_beats_blackbox"][b_id] = {}

        transfer_pairs = [
            ("MLP-Shallow", "MLP-Deep"),
            ("MLP-Deep", "MLP-Shallow"),
        ]
        for target_name, source_name in transfer_pairs:
            target_model = models[target_name]
            wb_metrics = comparison_nested[b_id][target_name]["PGD-50 (10 restarts)"]

            # Transfer from source model's PGD-50 (10 restarts)
            src_res = pgd50_10r_results[(b_id, source_name)]
            tr_res = _evaluate_transfer_result(target_model, src_res, spec)
            verify_attack_result(
                target_model,
                tr_res,
                spec.x_L,
                spec.x_U,
                spec.target_class,
                delta=spec.delta,
                frozen_indices=frozen_idx,
                x0_ref=spec.x0,
            )
            tr_metrics = summarize_attack_metrics(tr_res, correct_mask, wrong_mask, near_mask, far_mask)
            comparison_nested[b_id][target_name]["Transfer PGD-50"] = tr_metrics
            comparison_rows.append(
                {
                    "budget_id": b_id,
                    "budget_label": b_cfg["label"],
                    "model": target_name,
                    "attack": f"Transfer PGD-50 (from {source_name})",
                    "category": "transfer",
                    **tr_metrics,
                }
            )

            # Random black-box baseline (500 uniform samples)
            rnd_res = random_box_search(
                target_model,
                spec.x0,
                spec.target_class,
                spec.x_L,
                spec.x_U,
                delta=spec.delta,
                num_samples=500,
                seed=0,
            )
            verify_attack_result(
                target_model,
                rnd_res,
                spec.x_L,
                spec.x_U,
                spec.target_class,
                delta=spec.delta,
                frozen_indices=frozen_idx,
                x0_ref=spec.x0,
            )
            rnd_metrics = summarize_attack_metrics(rnd_res, correct_mask, wrong_mask, near_mask, far_mask)
            comparison_nested[b_id][target_name]["Random (500)"] = rnd_metrics
            comparison_rows.append(
                {
                    "budget_id": b_id,
                    "budget_label": b_cfg["label"],
                    "model": target_name,
                    "attack": "Random (500 samples)",
                    "category": "blackbox_random",
                    **rnd_metrics,
                }
            )

            assert wb_metrics["falsification_rate_all100"] >= tr_metrics["falsification_rate_all100"] - 1e-9
            assert wb_metrics["margin_mean"] <= tr_metrics["margin_mean"] + 1e-5
            assert wb_metrics["falsification_rate_all100"] >= rnd_metrics["falsification_rate_all100"] - 1e-9
            assert wb_metrics["margin_mean"] <= rnd_metrics["margin_mean"] + 1e-5

            gm_checks["check2_whitebox_beats_blackbox"][b_id][target_name] = {
                "whitebox_falsified": wb_metrics["falsification_rate_all100"],
                "transfer_falsified": tr_metrics["falsification_rate_all100"],
                "random500_falsified": rnd_metrics["falsification_rate_all100"],
                "whitebox_margin_mean": wb_metrics["margin_mean"],
                "transfer_margin_mean": tr_metrics["margin_mean"],
                "random500_margin_mean": rnd_metrics["margin_mean"],
                "passed": True,
            }

    # Check 3: Unbounded budget eps = 1.0
    spec_unbounded = build_p1_local_robustness(X_bench, c_ref, eps=1.0, delta=0.0)
    for model_name, model in models.items():
        res_unb = pgd_falsify_spec(model, spec_unbounded, steps=50, restarts=10, early_stop=True, seed=0)
        verify_attack_result(
            model,
            res_unb,
            spec_unbounded.x_L,
            spec_unbounded.x_U,
            spec_unbounded.target_class,
            delta=spec_unbounded.delta,
        )
        m_unb = summarize_attack_metrics(res_unb, correct_mask, wrong_mask, near_mask, far_mask)
        assert m_unb["falsified_all100"] == 100, f"Unbounded eps=1.0 failed on {model_name}: {m_unb['falsified_all100']}/100"
        gm_checks["check3_unbounded_eps1"][model_name] = {
            **m_unb,
            "passed": True,
        }

    print("All three gradient masking sanity checks passed.")

    # Save Section B + Check 2 comparison CSV
    csv_path = results_dir / "attack_comparison.csv"
    csv_fields = [
        "budget_id",
        "budget_label",
        "model",
        "attack",
        "category",
        "falsified_all100",
        "falsification_rate_all100",
        "stability_rate_all100",
        "falsified_correct80",
        "survival_rate_correct80",
        "accuracy_under_attack_all100",
        "falsified_wrong20",
        "falsification_rate_wrong20",
        "falsification_rate_near50",
        "falsification_rate_far50",
        "margin_min",
        "margin_median",
        "margin_mean",
        "near50_margin_mean",
        "far50_margin_mean",
        "steps_executed",
        "elapsed_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in comparison_rows:
            writer.writerow({k: r[k] for k in csv_fields})
    print(f"Saved attack comparison table: {csv_path.relative_to(PROJECT_ROOT)}")

    # Section D: Monotonicity checks over per-feature s and isotropic eps
    print("\n[Section D] Running monotonicity checks across s and eps grids...")
    s_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    eps_grid = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15]

    monotonicity: dict[str, Any] = {
        "per_feature_s": {name: [] for name in models},
        "isotropic_eps": {name: [] for name in models},
    }

    for model_name, model in models.items():
        for s_val in s_grid:
            eps_vec = build_per_feature_eps_vector(domain_meta, scaler_params, scale=s_val, freeze_ordinal=True)
            spec_s = build_p1_local_robustness(X_bench, c_ref, eps=eps_vec, delta=0.0, scale_factor=s_val)
            res_s = pgd_falsify_spec(model, spec_s, steps=50, restarts=20, use_hinge=False, early_stop=False, seed=0)
            verify_attack_result(
                model,
                res_s,
                spec_s.x_L,
                spec_s.x_U,
                spec_s.target_class,
                delta=spec_s.delta,
                frozen_indices=ordinal_indices,
                x0_ref=spec_s.x0,
            )
            ms = summarize_attack_metrics(res_s, correct_mask, wrong_mask, near_mask, far_mask)
            ms["scale"] = float(s_val)
            monotonicity["per_feature_s"][model_name].append(ms)

        records_s = monotonicity["per_feature_s"][model_name]
        for k in range(len(records_s) - 1):
            assert records_s[k + 1]["margin_mean"] <= records_s[k]["margin_mean"] + 1e-5, (
                f"Per-feature margin monotonicity violated on {model_name} at s={records_s[k+1]['scale']}"
            )
            assert records_s[k + 1]["falsification_rate_all100"] >= records_s[k]["falsification_rate_all100"] - 1e-9, (
                f"Per-feature falsification monotonicity violated on {model_name} at s={records_s[k+1]['scale']}"
            )

        for eps_val in eps_grid:
            spec_e = build_p1_local_robustness(X_bench, c_ref, eps=eps_val, delta=0.0)
            res_e = pgd_falsify_spec(model, spec_e, steps=50, restarts=20, use_hinge=False, early_stop=False, seed=0)
            verify_attack_result(
                model,
                res_e,
                spec_e.x_L,
                spec_e.x_U,
                spec_e.target_class,
                delta=spec_e.delta,
            )
            me = summarize_attack_metrics(res_e, correct_mask, wrong_mask, near_mask, far_mask)
            me["eps"] = float(eps_val)
            monotonicity["isotropic_eps"][model_name].append(me)

        records_e = monotonicity["isotropic_eps"][model_name]
        for k in range(len(records_e) - 1):
            assert records_e[k + 1]["margin_mean"] <= records_e[k]["margin_mean"] + 1e-5, (
                f"Isotropic margin monotonicity violated on {model_name} at eps={records_e[k+1]['eps']}"
            )
            assert records_e[k + 1]["falsification_rate_all100"] >= records_e[k]["falsification_rate_all100"] - 1e-9, (
                f"Isotropic falsification monotonicity violated on {model_name} at eps={records_e[k+1]['eps']}"
            )

    print("Monotonicity checks passed across both grids and both models.")

    # Section E: Multi-property box falsification (P1b, P2a, P2b, P3)
    print("\n[Section E] Running multi-property box falsification (P1b, P2a, P2b, P3)...")
    frozen_p2a = [i for i in range(INPUT_DIM) if i not in set(mutable_indices_p2)]
    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        active_indices=mutable_indices_p2,
    )
    X_good_correct = X_bench[good_correct_mask]
    good_near_submask = torch.tensor(
        [b == "near" for b, g in zip(boundary_distance, strata_group) if g == "good_correct"],
        dtype=torch.bool,
    )
    good_far_submask = ~good_near_submask
    frozen_p2b = [i for i in range(INPUT_DIM) if i not in (0, 17)]

    p1b_pf_s1 = build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s1, delta=0.5, scale_factor=1.0)
    p1b_iso_002 = build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.5)
    p2a_pf_s1 = build_p2a_mutable_robustness(
        X_bench,
        c_ref,
        mutable_indices=mutable_indices_p2,
        eps=eps_pf_p2a_s1,
        delta=0.0,
        name_override="P2a_mutable_per_feature_s1",
    )
    p2a_iso_005 = build_p2a_mutable_robustness(
        X_bench,
        c_ref,
        mutable_indices=mutable_indices_p2,
        eps=0.05,
        delta=0.0,
    )
    p2b_spec = build_p2b_directional_improving(
        X_good_correct,
        eps_score_up=0.30,
        eps_burden_down=0.30,
        score_idx=0,
        burden_idx=17,
        delta=0.0,
    )

    p3_specs = {
        "P3a_high_risk_iqr": build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="iqr", delta=0.0),
        "P3b_high_risk_q10_q90": build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="q10_q90", delta=0.0),
        "P3c_high_risk_unconstrained": build_p3_high_risk_region(
            X_train, X_train_raw, scaler_params, variant="unconstrained", delta=0.0
        ),
    }

    multi_prop_summary: dict[str, Any] = {}

    bench_prop_specs = [
        ("P1b_per_feature_s1_delta0.5", p1b_pf_s1, ordinal_indices),
        ("P1b_margin_eps0.02_delta0.5", p1b_iso_002, None),
        ("P2a_mutable_per_feature_s1", p2a_pf_s1, frozen_p2a),
        ("P2a_mutable_eps0.05", p2a_iso_005, frozen_p2a),
    ]

    for prop_name, prop_spec, f_idx in bench_prop_specs:
        multi_prop_summary[prop_name] = {}
        for model_name, model in models.items():
            res = pgd_falsify_spec(model, prop_spec, steps=50, restarts=50, use_hinge=False, early_stop=False, seed=0)
            diag = verify_attack_result(
                model,
                res,
                prop_spec.x_L,
                prop_spec.x_U,
                prop_spec.target_class,
                delta=prop_spec.delta,
                frozen_indices=f_idx,
                x0_ref=prop_spec.x0,
            )
            m = summarize_attack_metrics(res, correct_mask, wrong_mask, near_mask, far_mask)
            m["clean_below_or_eq_delta_all100"] = int((res.clean_margin <= prop_spec.delta).sum().item())
            m["clean_below_or_eq_delta_correct80"] = int((res.clean_margin[correct_mask] <= prop_spec.delta).sum().item())
            m["delta"] = float(prop_spec.delta)
            m["verification_diag"] = diag
            multi_prop_summary[prop_name][model_name] = m

    # P2b (40 good_correct profiles, directional constraints)
    multi_prop_summary["P2b_directional_improving"] = {}
    for model_name, model in models.items():
        res_p2b = pgd_falsify_spec(model, p2b_spec, steps=50, restarts=50, use_hinge=False, early_stop=False, seed=0)
        diag_p2b = verify_attack_result(
            model,
            res_p2b,
            p2b_spec.x_L,
            p2b_spec.x_U,
            p2b_spec.target_class,
            delta=p2b_spec.delta,
            frozen_indices=frozen_p2b,
            x0_ref=p2b_spec.x0,
        )
        assert bool(torch.all(res_p2b.x_adv[:, 0] >= p2b_spec.x0[:, 0] - 1e-7).item()), (
            f"P2b score decreased on {model_name}"
        )
        assert bool(torch.all(res_p2b.x_adv[:, 17] <= p2b_spec.x0[:, 17] + 1e-7).item()), (
            f"P2b burden increased on {model_name}"
        )
        multi_prop_summary["P2b_directional_improving"][model_name] = {
            "total_profiles": int(p2b_spec.x0.shape[0]),
            "falsified": int(res_p2b.falsified.sum().item()),
            "falsification_rate": float(res_p2b.falsified.float().mean().item()),
            "survival_rate": float((~res_p2b.falsified).float().mean().item()),
            "falsified_near20": int(res_p2b.falsified[good_near_submask].sum().item()),
            "falsified_far20": int(res_p2b.falsified[good_far_submask].sum().item()),
            "margin_min": float(res_p2b.best_margin.min().item()),
            "margin_median": float(res_p2b.best_margin.median().item()),
            "margin_mean": float(res_p2b.best_margin.mean().item()),
            "elapsed_sec": float(res_p2b.elapsed_sec),
            "verification_diag": diag_p2b,
        }

    # P3 (high-risk region boxes, B=1 with 100 steps and 100 restarts)
    for p3_name, p3_spec in p3_specs.items():
        multi_prop_summary[p3_name] = {}
        for model_name, model in models.items():
            res_p3_fgsm = fgsm_attack_spec(model, p3_spec, objective="margin")
            verify_attack_result(
                model,
                res_p3_fgsm,
                p3_spec.x_L,
                p3_spec.x_U,
                p3_spec.target_class,
                delta=p3_spec.delta,
            )
            res_p3 = pgd_falsify_spec(model, p3_spec, steps=100, restarts=100, use_hinge=False, early_stop=False, seed=0)
            diag_p3 = verify_attack_result(
                model,
                res_p3,
                p3_spec.x_L,
                p3_spec.x_U,
                p3_spec.target_class,
                delta=p3_spec.delta,
            )
            entry_p3: dict[str, Any] = {
                "center_margin_bad_minus_good": float(res_p3.clean_margin[0].item()),
                "fgsm_margin_bad_minus_good": float(res_p3_fgsm.best_margin[0].item()),
                "pgd_min_margin_bad_minus_good": float(res_p3.best_margin[0].item()),
                "falsified": bool(res_p3.falsified[0].item()),
                "elapsed_sec": float(res_p3.elapsed_sec),
                "verification_diag": diag_p3,
            }
            if bool(res_p3.falsified[0].item()):
                raw_cex = _to_raw_vector(res_p3.x_adv[0], scaler_params)
                entry_p3["counterexample_raw_features"] = {
                    feat_name: raw_cex[idx] for idx, feat_name in enumerate(feature_names)
                }
            multi_prop_summary[p3_name][model_name] = entry_p3

    # Save full JSON summary
    summary_payload = {
        "section_a_blackboard_toy": toy_summary,
        "section_b_attack_comparison": comparison_nested,
        "section_c_gradient_masking_checks": gm_checks,
        "section_d_monotonicity": monotonicity,
        "section_e_multi_property": multi_prop_summary,
    }
    summary_json_path = results_dir / "attacks_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved JSON summary: {summary_json_path.relative_to(PROJECT_ROOT)}")

    # Plot 2-panel sanity check and comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300)

    # Left panel: falsification rate across baselines and PGD configurations
    ax_left = axes[0]
    method_keys = [
        ("Random (500)", "Random\n(500)"),
        ("FGSM (margin)", "FGSM\n(margin)"),
        ("Transfer PGD-50", "Transfer\nPGD-50"),
        ("PGD-20 (10 restarts)", "PGD-20\n(10r)"),
        ("PGD-50 (10 restarts)", "PGD-50\n(10r)"),
        ("PGD-50 (50 restarts)", "PGD-50\n(50r)"),
    ]
    x_pos = np.arange(len(method_keys), dtype=float)
    bar_w = 0.19

    series_defs = [
        ("p1_pf_s3", "MLP-Shallow", -1.5 * bar_w, "#1f77b4", "Shallow P1 per-feature (s=3.0)"),
        ("p1_pf_s3", "MLP-Deep", -0.5 * bar_w, "#6baed6", "Deep P1 per-feature (s=3.0)"),
        ("p1_iso_010", "MLP-Shallow", 0.5 * bar_w, "#d62728", "Shallow P1 isotropic (eps=0.10)"),
        ("p1_iso_010", "MLP-Deep", 1.5 * bar_w, "#fc9272", "Deep P1 isotropic (eps=0.10)"),
    ]

    for b_id, m_name, offset, color, label in series_defs:
        vals = [100.0 * comparison_nested[b_id][m_name][mk]["falsification_rate_all100"] for mk, _ in method_keys]
        bars = ax_left.bar(x_pos + offset, vals, width=bar_w, color=color, edgecolor="black", linewidth=0.5, label=label)
        for bar in bars:
            h = bar.get_height()
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{int(round(h))}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([lbl for _, lbl in method_keys], fontsize=8.5)
    ax_left.set_ylabel("Falsification rate (% of 100 profiles)", fontsize=10)
    ax_left.set_title("Falsification rate across attacks and baselines", fontsize=11)
    ax_left.set_ylim(0, 112)
    ax_left.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_left.legend(loc="upper center", ncol=2, fontsize=7.8, framealpha=0.92)

    # Right panel: monotonicity of mean worst-case margin over per-feature scale s
    ax_right = axes[1]
    ax_right.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision boundary (margin = 0)")

    s_vals = [r["scale"] for r in monotonicity["per_feature_s"]["MLP-Shallow"]]
    curve_defs = [
        ("MLP-Shallow", "near50_margin_mean", "#1f77b4", "-", "o", "MLP-Shallow near-boundary (n=50)"),
        ("MLP-Deep", "near50_margin_mean", "#ff7f0e", "--", "s", "MLP-Deep near-boundary (n=50)"),
        ("MLP-Shallow", "far50_margin_mean", "#2ca02c", "-", "^", "MLP-Shallow far-from-boundary (n=50)"),
        ("MLP-Deep", "far50_margin_mean", "#d62728", "--", "D", "MLP-Deep far-from-boundary (n=50)"),
    ]
    for m_name, key, col, ls, mk, lbl in curve_defs:
        y_vals = [r[key] for r in monotonicity["per_feature_s"][m_name]]
        ax_right.plot(s_vals, y_vals, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5.5, label=lbl)

    ax_right.set_xticks(s_vals)
    ax_right.set_xlabel("Per-feature perturbation scale s (ordinal features frozen)", fontsize=10)
    ax_right.set_ylabel("Mean worst-case margin (PGD-50, 20 restarts)", fontsize=10)
    ax_right.set_title("Monotonicity of worst-case margin over per-feature scale", fontsize=11)
    ax_right.grid(True, linestyle=":", alpha=0.55)
    ax_right.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    fig_path = figures_dir / "attack_sanity_checks.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved figure: {fig_path.relative_to(PROJECT_ROOT)}")

    # Print compact console summary
    print("\n--- Summary (100 benchmark profiles) ---")
    for b_cfg in budgets:
        b_id = b_cfg["budget_id"]
        print(f"\nBudget: {b_cfg['label']}")
        for m_name in models:
            for atk in [
                "Random (500)",
                "FGSM (margin)",
                "Transfer PGD-50",
                "PGD-20 (1 start, x0)",
                "PGD-20 (10 restarts)",
                "PGD-50 (10 restarts)",
                "PGD-50 (50 restarts)",
                "PGD-50 (50 restarts, hinge+early_stop)",
            ]:
                st = comparison_nested[b_id][m_name][atk]
                print(
                    f"  {m_name:<11} | {atk:<38} | fals={st['falsified_all100']:>3}/100 "
                    f"| stab={100*st['stability_rate_all100']:>5.1f}% | surv80={100*st['survival_rate_correct80']:>5.1f}% "
                    f"| mean_m={st['margin_mean']:>+6.3f} | t={st['elapsed_sec']:.3f}s"
                )

    print("\n--- Multi-property summary (PGD-50, 50 restarts; P3 with 100 restarts) ---")
    for prop_name, prop_res in multi_prop_summary.items():
        for m_name, info in prop_res.items():
            if "falsified_all100" in info:
                print(
                    f"  {prop_name:<30} | {m_name:<11} | fals={info['falsified_all100']}/100 "
                    f"(clean<={info['delta']}: {info['clean_below_or_eq_delta_all100']}/100) "
                    f"| surv80={100*info['survival_rate_correct80']:.1f}% | mean_m={info['margin_mean']:+.3f}"
                )
            elif "total_profiles" in info:
                print(
                    f"  {prop_name:<30} | {m_name:<11} | fals={info['falsified']}/{info['total_profiles']} "
                    f"(near={info['falsified_near20']}/20, far={info['falsified_far20']}/20) "
                    f"| mean_m={info['margin_mean']:+.3f}"
                )
            else:
                print(
                    f"  {prop_name:<30} | {m_name:<11} | falsified={info['falsified']} "
                    f"| center_m={info['center_margin_bad_minus_good']:+.3f} "
                    f"| fgsm_m={info['fgsm_margin_bad_minus_good']:+.3f} "
                    f"| pgd_min_m={info['pgd_min_margin_bad_minus_good']:+.3f}"
                )


if __name__ == "__main__":
    run_attacks()
