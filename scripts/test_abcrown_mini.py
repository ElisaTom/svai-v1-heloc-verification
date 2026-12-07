import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.benchmark import load_benchmark
from src.models import load_trained_model
from src.specifications import (
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_p3_high_risk_region,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)
from src.verify_abcrown import verify_single_instance_abcrown


def run_pezzo_a_mini_test() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Phase 4.3 Pezzo A mini-test on device: {device}")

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

    X_bench = benchmark["X"].to(dtype=torch.float32)
    c_ref = benchmark["y_pred_shallow"].clone()

    # Build the 3 unknown test cases + 1 known falsified counterexample sanity check
    eps_pf_p2a_s1 = build_per_feature_eps_vector(
        domain_meta, scaler_params, scale=1.0, active_indices=mutable_indices_p2
    )
    spec_p2a = build_p2a_mutable_robustness(
        X_bench, c_ref, mutable_indices=mutable_indices_p2, eps=eps_pf_p2a_s1, delta=0.0, name_override="P2a_pf_s1"
    )

    eps_pf_s3 = build_per_feature_eps_vector(domain_meta, scaler_params, scale=3.0, freeze_ordinal=True)
    spec_p1_s3 = build_p1_local_robustness(X_bench, c_ref, eps=eps_pf_s3, delta=0.0, scale_factor=3.0)

    spec_p3b = build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="q10_q90", delta=0.0)
    spec_p3c = build_p3_high_risk_region(X_train, X_train_raw, scaler_params, variant="unconstrained", delta=0.0)

    cases: list[dict[str, Any]] = [
        {
            "label": "P2a_pf_s1[11] (9 active dims)",
            "spec": spec_p2a,
            "idx": 11,
            "model_name": "MLP-Shallow",
            "timeout": 30.0,
            "pgd_m": float(p41_cache["multiproperty"]["P2a_pf_s1"]["models"]["MLP-Shallow"]["pgd_margins"][11].item()),
            "a_lb": float(p41_cache["multiproperty"]["P2a_pf_s1"]["models"]["MLP-Shallow"]["methods"]["CROWN-Optimized"]["lb"][11].item()),
        },
        {
            "label": "P2a_pf_s1[11] (9 active dims)",
            "spec": spec_p2a,
            "idx": 11,
            "model_name": "MLP-Deep",
            "timeout": 30.0,
            "pgd_m": float(p41_cache["multiproperty"]["P2a_pf_s1"]["models"]["MLP-Deep"]["pgd_margins"][11].item()),
            "a_lb": float(p41_cache["multiproperty"]["P2a_pf_s1"]["models"]["MLP-Deep"]["methods"]["CROWN-Optimized"]["lb"][11].item()),
        },
        {
            "label": "P1a_pf_s3[29] (21 active dims)",
            "spec": spec_p1_s3,
            "idx": 29,
            "model_name": "MLP-Shallow",
            "timeout": 30.0,
            "pgd_m": float(p41_cache["p1_sweeps"]["per_feature_s"]["models"]["MLP-Shallow"]["pgd_margins"][2, 29].item()),
            "a_lb": float(p41_cache["p1_sweeps"]["per_feature_s"]["models"]["MLP-Shallow"]["methods"]["CROWN-Optimized"]["lb_by_budget"][2, 29].item()),
        },
        {
            "label": "P3b_q10_q90[0] (23 active dims)",
            "spec": spec_p3b,
            "idx": 0,
            "model_name": "MLP-Shallow",
            "timeout": 30.0,
            "pgd_m": float(p41_cache["multiproperty"]["P3b_high_risk_q10_q90"]["models"]["MLP-Shallow"]["pgd_margins"][0].item()),
            "a_lb": float(p41_cache["multiproperty"]["P3b_high_risk_q10_q90"]["models"]["MLP-Shallow"]["methods"]["CROWN-Optimized"]["lb"][0].item()),
        },
        {
            "label": "P3b_q10_q90[0] (23 active dims)",
            "spec": spec_p3b,
            "idx": 0,
            "model_name": "MLP-Deep",
            "timeout": 30.0,
            "pgd_m": float(p41_cache["multiproperty"]["P3b_high_risk_q10_q90"]["models"]["MLP-Deep"]["pgd_margins"][0].item()),
            "a_lb": float(p41_cache["multiproperty"]["P3b_high_risk_q10_q90"]["models"]["MLP-Deep"]["methods"]["CROWN-Optimized"]["lb"][0].item()),
        },
    ]

    records: list[dict[str, Any]] = []
    for case in cases:
        spec = case["spec"]
        idx = case["idx"]
        m_name = case["model_name"]
        model = models[m_name]
        print(
            f"\n=== Case: {case['label']} | {m_name} | "
            f"PGD_UB={case['pgd_m']:+.4f}, alpha_LB={case['a_lb']:+.4f} ==="
        )
        for split_mode in ("relu_split", "input_split"):
            res = verify_single_instance_abcrown(
                model=model,
                x_L=spec.x_L[idx],
                x_U=spec.x_U[idx],
                target_class=int(spec.target_class[idx].item()),
                delta=float(spec.delta),
                split_mode=split_mode,
                timeout=case["timeout"],
                device=device,
                pgd_order="before",
                model_name=m_name,
                spec_name=spec.name,
                instance_id=idx,
                pgd_margin=case["pgd_m"],
                alpha_lb=case["a_lb"],
            )
            d = res.to_dict()
            d["case_label"] = case["label"]
            records.append(d)
            print(
                f"  [{split_mode:11s}] status={res.status:15s} (raw={res.raw_status:9s}) | "
                f"time={res.elapsed_sec:6.2f}s | domains={res.visited_domains:6d} | "
                f"bab_min_lb={res.bab_min_lb} | cex_valid={d['cex_valid']}"
            )

    # Independent counterexample verification sanity check on P3c (known falsified)
    print("\n=== Counterexample PyTorch and ONNX verification sanity check: P3c_unconstrained[0] | MLP-Shallow ===")
    cex_res = verify_single_instance_abcrown(
        model=models["MLP-Shallow"],
        x_L=spec_p3c.x_L[0],
        x_U=spec_p3c.x_U[0],
        target_class=int(spec_p3c.target_class[0].item()),
        delta=0.0,
        split_mode="relu_split",
        timeout=15.0,
        device=device,
        pgd_order="before",
        model_name="MLP-Shallow",
        spec_name=spec_p3c.name,
        instance_id=0,
        onnx_path=models_dir / "mlp_shallow.onnx",
    )
    assert cex_res.raw_status == "falsified" and cex_res.cex_check is not None and cex_res.cex_check.valid
    assert cex_res.metadata.get("cex_source") == "cex_file", (
        f"Expected cex_source='cex_file', got {cex_res.metadata.get('cex_source')}"
    )
    assert cex_res.cex_check.onnx_violates_spec is True, (
        f"Expected ONNX counterexample violation, got {cex_res.cex_check.onnx_violates_spec}"
    )
    print(
        f"  [cex check] status={cex_res.status} | source={cex_res.metadata.get('cex_source')} | "
        f"valid={cex_res.cex_check.valid} | margin={cex_res.cex_check.margin:+.4f} | "
        f"onnx_margin={cex_res.cex_check.onnx_margin:+.4f} | "
        f"onnx_diff={cex_res.cex_check.onnx_max_logit_diff:.3e} | "
        f"max_box_viol={cex_res.cex_check.max_box_violation:.3e}"
    )

    out_path = results_dir / "phase4_3_pezzo_a_minitest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"device": device, "records": records, "cex_sanity_check": cex_res.to_dict()}, f, indent=2)
    print(f"\nSaved Pezzo A mini-test summary: {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_pezzo_a_mini_test()
