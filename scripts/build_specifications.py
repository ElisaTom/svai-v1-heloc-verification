import csv
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.benchmark import load_benchmark
from src.models import classification_margin, load_trained_model
from src.specifications import (
    INPUT_DIM,
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_p2b_directional_improving,
    build_p3_high_risk_region,
    build_per_feature_correspondence_table,
    build_per_feature_eps_vector,
    export_vnnlib_single,
    load_domain_and_scaler,
    normalized_delta_to_raw,
    parse_vnnlib_box,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _box_occupancy(X: torch.Tensor, x_L: torch.Tensor, x_U: torch.Tensor) -> int:
    lb = x_L.view(1, -1)
    ub = x_U.view(1, -1)
    inside = ((X >= lb - 1e-7) & (X <= ub + 1e-7)).all(dim=1)
    return int(inside.sum().item())


def run_specification_build() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"
    vnnlib_p3_dir = data_dir / "vnnlib" / "p3"
    vnnlib_samples_dir = data_dir / "vnnlib" / "samples"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    vnnlib_p3_dir.mkdir(parents=True, exist_ok=True)
    vnnlib_samples_dir.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark, training tensors and trained models...")
    benchmark = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    feature_names = domain_meta["feature_names"]
    mutable_indices_p2 = domain_meta["mutable_indices_p2"]

    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    X_train_raw = torch.load(data_dir / "X_train_raw.pt", weights_only=True)
    y_train = torch.load(data_dir / "y_train.pt", weights_only=True)
    X_val = torch.load(data_dir / "X_val.pt", weights_only=True)
    y_val = torch.load(data_dir / "y_val.pt", weights_only=True)
    X_test = torch.load(data_dir / "X_test.pt", weights_only=True)
    y_test = torch.load(data_dir / "y_test.pt", weights_only=True)

    model_shallow = load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt")
    model_deep = load_trained_model("mlp_deep", models_dir / "mlp_deep.pt")

    X_bench = benchmark["X"]
    y_pred_shallow = benchmark["y_pred_shallow"]
    y_pred_deep = benchmark["y_pred_deep"]
    strata = benchmark["strata"]
    strata_group = benchmark["strata_group"]

    # Step 2.1 consensus check: both models agree on predicted class c for all 100 profiles
    assert torch.equal(y_pred_shallow, y_pred_deep), "Predicted classes differ between models on benchmark"
    c_ref = y_pred_shallow.clone()

    with torch.no_grad():
        logits_s = model_shallow(X_bench)
        logits_d = model_deep(X_bench)
        pred_margin_s = classification_margin(logits_s, c_ref)
        pred_margin_d = classification_margin(logits_d, c_ref)

    assert bool(torch.all(pred_margin_s > 0.0)), "Non-positive predicted margin on MLP-Shallow"
    assert bool(torch.all(pred_margin_d > 0.0)), "Non-positive predicted margin on MLP-Deep"

    # Build P1a and P1b specifications (both isotropic baseline and per-feature s=1.0)
    p1a_spec = build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.0)
    p1b_d05_spec = build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=0.5)
    p1b_d10_spec = build_p1_local_robustness(X_bench, c_ref, eps=0.02, delta=1.0)

    eps_pf_s1 = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        freeze_ordinal=True,
    )
    p1a_pf_s1_spec = build_p1_local_robustness(
        X_bench,
        c_ref,
        eps=eps_pf_s1,
        delta=0.0,
        scale_factor=1.0,
    )
    p1b_pf_s1_d05_spec = build_p1_local_robustness(
        X_bench,
        c_ref,
        eps=eps_pf_s1,
        delta=0.5,
        scale_factor=1.0,
    )

    # Verify spec matrix C matches classification_margin
    with torch.no_grad():
        c_margin_s = torch.bmm(p1a_spec.C, logits_s.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        assert float(torch.max(torch.abs(c_margin_s - pred_margin_s)).item()) < 1e-6

    deltas_p1 = [0.0, 0.5, 1.0]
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
    p1_clean_pass = {}
    for d in deltas_p1:
        d_key = f"delta_{d:g}"
        by_stratum = {}
        for s_name in strata_order:
            idx_mask = torch.tensor([s == s_name for s in strata], dtype=torch.bool)
            n_s = int(idx_mask.sum().item())
            pass_s = int((pred_margin_s[idx_mask] > d).sum().item())
            pass_d = int((pred_margin_d[idx_mask] > d).sum().item())
            by_stratum[s_name] = {
                "total": n_s,
                "shallow_pass": pass_s,
                "deep_pass": pass_d,
            }
        p1_clean_pass[d_key] = {
            "delta": d,
            "implied_min_prob": round(_sigmoid(d), 4),
            "total_shallow_pass": int((pred_margin_s > d).sum().item()),
            "total_deep_pass": int((pred_margin_d > d).sum().item()),
            "by_stratum": by_stratum,
        }

    # Build P2a (9 short-term mutable features, 14 frozen features; isotropic + per-feature s=1.0)
    p2a_spec = build_p2a_mutable_robustness(
        X_bench,
        c_ref,
        mutable_indices=mutable_indices_p2,
        eps=0.05,
        delta=0.0,
    )
    frozen_idx = p2a_spec.metadata["frozen_indices"]
    assert torch.equal(p2a_spec.x_L[:, frozen_idx], X_bench[:, frozen_idx])
    assert torch.equal(p2a_spec.x_U[:, frozen_idx], X_bench[:, frozen_idx])

    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        active_indices=mutable_indices_p2,
    )
    p2a_pf_s1_spec = build_p2a_mutable_robustness(
        X_bench,
        c_ref,
        mutable_indices=mutable_indices_p2,
        eps=eps_pf_p2a_s1,
        delta=0.0,
        name_override="P2a_mutable_per_feature_s1",
    )
    assert torch.equal(p2a_pf_s1_spec.x_L[:, frozen_idx], X_bench[:, frozen_idx])
    assert torch.equal(p2a_pf_s1_spec.x_U[:, frozen_idx], X_bench[:, frozen_idx])

    # Build P2b (one-sided directional robustness on 40 Good correct profiles)
    good_correct_mask = torch.tensor([g == "good_correct" for g in strata_group], dtype=torch.bool)
    assert int(good_correct_mask.sum().item()) == 40
    X_good_correct = X_bench[good_correct_mask]
    p2b_spec = build_p2b_directional_improving(
        X_good_correct,
        eps_score_up=0.30,
        eps_burden_down=0.30,
        score_idx=0,
        burden_idx=17,
        delta=0.0,
    )
    assert torch.equal(p2b_spec.x_L[:, 0], X_good_correct[:, 0])
    assert bool(torch.all(p2b_spec.x_U[:, 0] >= X_good_correct[:, 0]))
    assert torch.equal(p2b_spec.x_U[:, 17], X_good_correct[:, 17])
    assert bool(torch.all(p2b_spec.x_L[:, 17] <= X_good_correct[:, 17]))
    other_21 = [j for j in range(INPUT_DIM) if j not in (0, 17)]
    assert torch.equal(p2b_spec.x_L[:, other_21], X_good_correct[:, other_21])
    assert torch.equal(p2b_spec.x_U[:, other_21], X_good_correct[:, other_21])

    # Build P3 high-risk region variants (defined purely on training statistics)
    p3_variants = ["iqr", "q10_q90", "unconstrained"]
    p3_specs = {}
    p3_summary = {}
    for var in p3_variants:
        spec = build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant=var, delta=0.0)
        p3_specs[var] = spec

        n_tr_in = _box_occupancy(X_train, spec.x_L, spec.x_U)
        n_va_in = _box_occupancy(X_val, spec.x_L, spec.x_U)
        n_te_in = _box_occupancy(X_test, spec.x_L, spec.x_U)
        with torch.no_grad():
            ls = model_shallow(spec.x0)
            ld = model_deep(spec.x0)
            center_m_s = float((ls[0, 0] - ls[0, 1]).item())
            center_m_d = float((ld[0, 0] - ld[0, 1]).item())

        tr_inside_mask = ((X_train >= spec.x_L - 1e-7) & (X_train <= spec.x_U + 1e-7)).all(dim=1)
        va_inside_mask = ((X_val >= spec.x_L - 1e-7) & (X_val <= spec.x_U + 1e-7)).all(dim=1)
        te_inside_mask = ((X_test >= spec.x_L - 1e-7) & (X_test <= spec.x_U + 1e-7)).all(dim=1)
        tr_bad_rate = float((y_train[tr_inside_mask] == 0).float().mean().item()) if n_tr_in > 0 else None
        va_bad_rate = float((y_val[va_inside_mask] == 0).float().mean().item()) if n_va_in > 0 else None
        te_bad_rate = float((y_test[te_inside_mask] == 0).float().mean().item()) if n_te_in > 0 else None

        p3_summary[spec.name] = {
            "variant": var,
            "train_high_risk_pool_size": spec.metadata["train_high_risk_count"],
            "train_samples_inside_box": n_tr_in,
            "train_bad_rate_inside_box": tr_bad_rate,
            "val_samples_inside_box": n_va_in,
            "val_bad_rate_inside_box": va_bad_rate,
            "test_samples_inside_box": n_te_in,
            "test_bad_rate_inside_box": te_bad_rate,
            "center_margin_bad_minus_good_shallow": center_m_s,
            "center_margin_bad_minus_good_deep": center_m_d,
            "core_raw_bounds": {
                feature_names[k]: v for k, v in spec.metadata["core_raw_bounds"].items()
            },
            "core_norm_bounds": {
                feature_names[k]: v for k, v in spec.metadata["core_norm_bounds"].items()
            },
            "box_width_mean": float((spec.x_U - spec.x_L).mean().item()),
        }

    # Export VNN-LIB 1.0 files and run round-trip validation
    exported_checks = []

    p3_csv_rows = []
    for var, spec in p3_specs.items():
        vnn_path = vnnlib_p3_dir / f"{spec.name.lower()}.vnnlib"
        export_vnnlib_single(
            x_L=spec.x_L[0],
            x_U=spec.x_U[0],
            target_class=int(spec.target_class[0].item()),
            out_path=vnn_path,
            delta=spec.delta,
            comment=f"{spec.name} | Bad (0) must dominate Good (1) | delta={spec.delta:.6f}",
        )
        parsed = parse_vnnlib_box(vnn_path)
        err_lb = float(torch.max(torch.abs(parsed["x_L"] - spec.x_L[0])).item())
        err_ub = float(torch.max(torch.abs(parsed["x_U"] - spec.x_U[0])).item())
        assert err_lb < 1e-7 and err_ub < 1e-7
        assert parsed["target_class"] == 0 and abs(parsed["delta"] - spec.delta) < 1e-7

        rel_vnn = vnn_path.relative_to(PROJECT_ROOT).as_posix()
        exported_checks.append(
            {
                "file": rel_vnn,
                "spec_name": spec.name,
                "max_lb_err": err_lb,
                "max_ub_err": err_ub,
                "target_class": parsed["target_class"],
                "delta": parsed["delta"],
            }
        )
        for onnx_rel in ["models/mlp_shallow.onnx", "models/mlp_deep.onnx"]:
            p3_csv_rows.append(f"{onnx_rel},{rel_vnn},120")

    p3_csv_path = vnnlib_p3_dir / "p3_instances.csv"
    p3_csv_path.write_text("\n".join(p3_csv_rows) + "\n", encoding="utf-8")

    # Export representative samples for P1a, P1a per-feature (s=1.0), P1b (delta=0.5), P2a and P2b
    idx_good_near = strata.index("good_correct_near")
    idx_good_far = strata.index("good_correct_far")
    good_only_indices = [i for i, g in enumerate(strata_group) if g == "good_correct"]
    p2b_idx_near = good_only_indices.index(idx_good_near)
    p2b_idx_far = good_only_indices.index(idx_good_far)

    sample_exports = [
        ("p1a_good_near.vnnlib", p1a_spec, idx_good_near),
        ("p1a_good_far.vnnlib", p1a_spec, idx_good_far),
        ("p1a_per_feature_s1_good_near.vnnlib", p1a_pf_s1_spec, idx_good_near),
        ("p1a_per_feature_s1_good_far.vnnlib", p1a_pf_s1_spec, idx_good_far),
        ("p1b_d05_good_near.vnnlib", p1b_d05_spec, idx_good_near),
        ("p1b_d05_good_far.vnnlib", p1b_d05_spec, idx_good_far),
        ("p2a_good_near.vnnlib", p2a_spec, idx_good_near),
        ("p2a_good_far.vnnlib", p2a_spec, idx_good_far),
        ("p2b_good_near.vnnlib", p2b_spec, p2b_idx_near),
        ("p2b_good_far.vnnlib", p2b_spec, p2b_idx_far),
    ]

    for fname, spec, row_idx in sample_exports:
        vnn_path = vnnlib_samples_dir / fname
        c_val = int(spec.target_class[row_idx].item())
        export_vnnlib_single(
            x_L=spec.x_L[row_idx],
            x_U=spec.x_U[row_idx],
            target_class=c_val,
            out_path=vnn_path,
            delta=spec.delta,
            comment=f"{spec.name} | sample={fname} | target_class={c_val} | delta={spec.delta:.6f}",
        )
        parsed = parse_vnnlib_box(vnn_path)
        err_lb = float(torch.max(torch.abs(parsed["x_L"] - spec.x_L[row_idx])).item())
        err_ub = float(torch.max(torch.abs(parsed["x_U"] - spec.x_U[row_idx])).item())
        assert err_lb < 1e-7 and err_ub < 1e-7
        assert parsed["target_class"] == c_val and abs(parsed["delta"] - spec.delta) < 1e-7

        exported_checks.append(
            {
                "file": vnn_path.relative_to(PROJECT_ROOT).as_posix(),
                "spec_name": spec.name,
                "max_lb_err": err_lb,
                "max_ub_err": err_ub,
                "target_class": parsed["target_class"],
                "delta": parsed["delta"],
            }
        )

    # Physical equivalents for key and mutable features (backward-compatible summary)
    eps_grid_units = [0.01, 0.02, 0.05, 0.10]
    tracked_indices = sorted(set([0, 7, 9] + mutable_indices_p2))
    physical_equivalents = {}
    for idx in tracked_indices:
        name = feature_names[idx]
        unit = domain_meta["features"][name]["unit"]
        physical_equivalents[name] = {
            "index": idx,
            "unit": unit,
            "mutability": domain_meta["features"][name]["mutability"],
            "raw_range": [
                float(scaler_params["data_min_"][idx]),
                float(scaler_params["data_max_"][idx]),
            ],
            "delta_raw_per_eps": {
                f"{eps:g}": round(normalized_delta_to_raw(eps, idx, scaler_params), 3)
                for eps in eps_grid_units
            },
        }

    # Full 23-feature per-feature correspondence table
    per_feature_table = build_per_feature_correspondence_table(
        domain_meta=domain_meta,
        scaler_params=scaler_params,
        scales=(1.0, 2.0, 3.0),
        isotropic_eps_grid=(0.01, 0.02, 0.05, 0.10),
    )

    pf_json_path = results_dir / "per_feature_eps_table.json"
    with open(pf_json_path, "w", encoding="utf-8") as f:
        json.dump(per_feature_table, f, indent=2)
    print(f"Saved per-feature eps JSON table: {pf_json_path.relative_to(PROJECT_ROOT)}")

    pf_csv_path = results_dir / "per_feature_eps_table.csv"
    csv_columns = [
        "feature",
        "index",
        "unit",
        "mutability",
        "frozen_in_p1_per_feature",
        "raw_min",
        "raw_max",
        "raw_range",
        "delta_raw_unit",
        "step_rationale",
        "eps_norm_at_scale_1",
        "raw_delta_s1.0",
        "raw_delta_s2.0",
        "raw_delta_s3.0",
        "eps_norm_s1.0",
        "eps_norm_s2.0",
        "eps_norm_s3.0",
        "iso_raw_delta_eps0.01",
        "iso_raw_delta_eps0.02",
        "iso_raw_delta_eps0.05",
        "iso_raw_delta_eps0.1",
    ]
    with open(pf_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()
        for feat_name, info in per_feature_table.items():
            writer.writerow(
                {
                    "feature": feat_name,
                    "index": info["index"],
                    "unit": info["unit"],
                    "mutability": info["mutability"],
                    "frozen_in_p1_per_feature": info["frozen_in_p1_per_feature"],
                    "raw_min": info["raw_min"],
                    "raw_max": info["raw_max"],
                    "raw_range": info["raw_range"],
                    "delta_raw_unit": info["delta_raw_unit"],
                    "step_rationale": info["step_rationale"],
                    "eps_norm_at_scale_1": info["eps_norm_at_scale_1"],
                    "raw_delta_s1.0": info["per_feature_raw_delta_by_scale"]["1.0"],
                    "raw_delta_s2.0": info["per_feature_raw_delta_by_scale"]["2.0"],
                    "raw_delta_s3.0": info["per_feature_raw_delta_by_scale"]["3.0"],
                    "eps_norm_s1.0": info["per_feature_norm_eps_by_scale"]["1.0"],
                    "eps_norm_s2.0": info["per_feature_norm_eps_by_scale"]["2.0"],
                    "eps_norm_s3.0": info["per_feature_norm_eps_by_scale"]["3.0"],
                    "iso_raw_delta_eps0.01": info["isotropic_raw_delta_by_eps"]["0.01"],
                    "iso_raw_delta_eps0.02": info["isotropic_raw_delta_by_eps"]["0.02"],
                    "iso_raw_delta_eps0.05": info["isotropic_raw_delta_by_eps"]["0.05"],
                    "iso_raw_delta_eps0.1": info["isotropic_raw_delta_by_eps"]["0.1"],
                }
            )
    print(f"Saved per-feature eps CSV table: {pf_csv_path.relative_to(PROJECT_ROOT)}")

    summary_payload = {
        "benchmark_reference_policy": "predicted_class_concordant_margin",
        "physical_equivalents": physical_equivalents,
        "per_feature_eps_correspondence": per_feature_table,
        "p1_clean_threshold_pass_rates": p1_clean_pass,
        "p1_per_feature_s1": {
            "spec_name": p1a_pf_s1_spec.name,
            "d05_spec_name": p1b_pf_s1_d05_spec.name,
            "scale_factor": 1.0,
            "freeze_ordinal": True,
            "eps_vector": p1a_pf_s1_spec.metadata["eps_vector"],
            "mean_box_width": float((p1a_pf_s1_spec.x_U - p1a_pf_s1_spec.x_L).mean().item()),
        },
        "p2a_definition": {
            "mutable_count": len(mutable_indices_p2),
            "frozen_count": len(frozen_idx),
            "mutable_features": [feature_names[i] for i in mutable_indices_p2],
            "frozen_features": [feature_names[i] for i in frozen_idx],
            "default_eps": 0.05,
        },
        "p2a_per_feature_s1": {
            "spec_name": p2a_pf_s1_spec.name,
            "scale_factor": 1.0,
            "eps_mutable_vector": p2a_pf_s1_spec.metadata["eps"],
            "mean_mutable_box_width": float((p2a_pf_s1_spec.x_U[:, mutable_indices_p2] - p2a_pf_s1_spec.x_L[:, mutable_indices_p2]).mean().item()),
        },
        "p2b_definition": {
            "property_type": "one_sided_directional_robustness_not_two_input_monotonicity",
            "target_subset": "good_correct (40 profiles)",
            "increasing_feature": feature_names[0],
            "decreasing_feature": feature_names[17],
            "eps_score_up": 0.30,
            "eps_burden_down": 0.30,
            "score_up_raw_points": round(normalized_delta_to_raw(0.30, 0, scaler_params), 2),
            "burden_down_raw_pct": round(normalized_delta_to_raw(0.30, 17, scaler_params), 2),
        },
        "p3_regions": p3_summary,
        "vnnlib_exports": {
            "p3_manifest_csv": p3_csv_path.relative_to(PROJECT_ROOT).as_posix(),
            "validated_files": exported_checks,
        },
    }

    summary_path = results_dir / "specifications_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved specifications summary: {summary_path.relative_to(PROJECT_ROOT)}")

    # Plot overview figure (strictly sentence case, no Title Case, no Oxford comma)
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.45]})

    # Left subplot: predicted-class clean margin across benchmark groups against P1b delta thresholds
    ax_left = axes[0]
    group_defs = [
        ("Correct\nnear (n=40)", np.array([g in ("good_correct", "bad_correct") and b == "near" for g, b in zip(strata_group, benchmark["boundary_distance"])]), "#1f77b4"),
        ("Correct\nfar (n=40)", np.array([g in ("good_correct", "bad_correct") and b == "far" for g, b in zip(strata_group, benchmark["boundary_distance"])]), "#2ca02c"),
        ("Misclassified\nnear (n=10)", np.array([g in ("false_positive", "false_negative") and b == "near" for g, b in zip(strata_group, benchmark["boundary_distance"])]), "#ff7f0e"),
        ("Misclassified\nfar (n=10)", np.array([g in ("false_positive", "false_negative") and b == "far" for g, b in zip(strata_group, benchmark["boundary_distance"])]), "#9467bd"),
    ]

    rng = np.random.default_rng(0)
    m_shallow_np = pred_margin_s.numpy()
    for pos, (lbl, mask, col) in enumerate(group_defs):
        vals = m_shallow_np[mask]
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_left.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            color=col,
            edgecolors="black",
            linewidths=0.45,
            s=36,
            alpha=0.82,
        )
        ax_left.hlines(float(np.median(vals)), pos - 0.25, pos + 0.25, color="black", linewidth=2.2)

    delta_styles = [
        (0.0, "#111111", "--", "delta = 0.0 (50.0% prob)"),
        (0.5, "#d62728", "-.", "delta = 0.5 (62.2% prob)"),
        (1.0, "#8c1112", ":", "delta = 1.0 (73.1% prob)"),
    ]
    for d_val, d_col, d_ls, d_lbl in delta_styles:
        ax_left.axhline(d_val, color=d_col, linestyle=d_ls, linewidth=1.4, label=d_lbl)

    ax_left.set_xticks(range(len(group_defs)))
    ax_left.set_xticklabels([g[0] for g in group_defs], fontsize=9)
    ax_left.set_ylabel("Predicted-class clean margin $f_c(x_0) - f_{1-c}(x_0)$", fontsize=10)
    ax_left.set_title("Clean margin vs P1b confidence thresholds (MLP-Shallow)", fontsize=10.5)
    ax_left.grid(True, linestyle=":", alpha=0.5)
    ax_left.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    # Right subplot: per-feature box width u_i - l_i across the 23 HELOC features
    ax_right = axes[1]
    w_p1_iso = (p1a_spec.x_U - p1a_spec.x_L).mean(dim=0).numpy()
    w_p1_pf = (p1a_pf_s1_spec.x_U - p1a_pf_s1_spec.x_L).mean(dim=0).numpy()
    w_p2a_pf = (p2a_pf_s1_spec.x_U - p2a_pf_s1_spec.x_L).mean(dim=0).numpy()
    w_p2b = (p2b_spec.x_U - p2b_spec.x_L).mean(dim=0).numpy()
    w_p3a = (p3_specs["iqr"].x_U - p3_specs["iqr"].x_L).squeeze(0).numpy()

    y_pos = np.arange(INPUT_DIM)
    bar_h = 0.16

    ax_right.barh(y_pos - 2.0 * bar_h, w_p1_iso, height=bar_h, color="#1f77b4", label="P1 isotropic (eps=0.02)")
    ax_right.barh(y_pos - 1.0 * bar_h, w_p1_pf, height=bar_h, color="#17becf", label="P1 per-feature (s=1.0, ordinal frozen)")
    ax_right.barh(y_pos + 0.0 * bar_h, w_p2a_pf, height=bar_h, color="#2ca02c", label="P2a mutable (s=1.0)")
    ax_right.barh(y_pos + 1.0 * bar_h, w_p2b, height=bar_h, color="#ff7f0e", label="P2b directional (eps=0.30)")
    ax_right.barh(y_pos + 2.0 * bar_h, w_p3a, height=bar_h, color="#d62728", label="P3a high-risk IQR")

    feat_labels = [f"{i:02d} {feature_names[i]}" for i in range(INPUT_DIM)]
    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels(feat_labels, fontsize=7.5)
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Mean normalized box width $u_i - l_i$", fontsize=10)
    ax_right.set_title("Per-feature perturbation width across P1, P2 and P3a", fontsize=10.5)
    ax_right.set_xlim(0.0, max(0.82, float(w_p3a.max()) + 0.05))
    ax_right.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax_right.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    fig_path = figures_dir / "phase2_specifications_overview.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved overview figure: {fig_path.relative_to(PROJECT_ROOT)}")

    print("\nSpecification summary check:")
    print(f"P1b clean pass (MLP-Shallow): d=0 -> {p1_clean_pass['delta_0']['total_shallow_pass']}/100, "
          f"d=0.5 -> {p1_clean_pass['delta_0.5']['total_shallow_pass']}/100, "
          f"d=1.0 -> {p1_clean_pass['delta_1']['total_shallow_pass']}/100")
    print(f"P1b clean pass (MLP-Deep):    d=0 -> {p1_clean_pass['delta_0']['total_deep_pass']}/100, "
          f"d=0.5 -> {p1_clean_pass['delta_0.5']['total_deep_pass']}/100, "
          f"d=1.0 -> {p1_clean_pass['delta_1']['total_deep_pass']}/100")
    for s_name, s_info in p3_summary.items():
        print(
            f"{s_name}: train_in={s_info['train_samples_inside_box']} (bad={s_info['train_bad_rate_inside_box']}), "
            f"val_in={s_info['val_samples_inside_box']} (bad={s_info['val_bad_rate_inside_box']}), "
            f"test_in={s_info['test_samples_inside_box']} (bad={s_info['test_bad_rate_inside_box']}), "
            f"center_m_shallow={s_info['center_margin_bad_minus_good_shallow']:+.3f}, "
            f"center_m_deep={s_info['center_margin_bad_minus_good_deep']:+.3f}"
        )
    print(f"Validated {len(exported_checks)} VNN-LIB files via round-trip parser.")


if __name__ == "__main__":
    run_specification_build()
