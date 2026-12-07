from pathlib import Path
import sys
import time
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.benchmark import load_benchmark
from src.models import load_trained_model
from src.specifications import (
    build_p1_local_robustness,
    build_p2a_mutable_robustness,
    build_per_feature_eps_vector,
    load_domain_and_scaler,
)


def _check_environment() -> tuple[bool, bool, str]:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"Python version: {py_ver}")
    if (sys.version_info.major, sys.version_info.minor) != (3, 11):
        print(
            "Warning: release 0.8.0 of auto_LiRPA and alpha-beta-CROWN targets Python 3.11 "
            "(PyTorch >= 2.0 and < 2.12)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Selected device: {device}")

    has_lirpa = False
    has_abcrown = False

    try:
        import auto_LiRPA  # noqa: F401

        has_lirpa = True
        print("Import PASS: auto_LiRPA")
    except ImportError as exc:
        print(f"Import MISSING: auto_LiRPA ({exc})")

    try:
        from abcrown import ABCrownSolver, ConfigBuilder, IOConstraints, input_vars, output_vars  # noqa: F401

        has_abcrown = True
        print("Import PASS: abcrown Python API")
    except ImportError as exc:
        print(f"Import MISSING: abcrown ({exc})")

    return has_lirpa, has_abcrown, device


def run_autolirpa_smoke_test(device: str) -> bool:
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

    print("\n--- Test 1: auto_LiRPA incomplete bounds (P1a scalar, P1a per-feature, P2a) ---")
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"

    bench = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, scaler_params = load_domain_and_scaler(data_dir)
    strata = bench["strata"]
    idx_near = strata.index("good_correct_near")
    idx_far = strata.index("good_correct_far")
    pair_idx = [idx_near, idx_far]

    X_pair = bench["X"][pair_idx].to(device)
    c_pair = bench["y_pred_shallow"][pair_idx].to(device)

    eps_pf = build_per_feature_eps_vector(
        domain_meta,
        scaler_params,
        scale=1.0,
        freeze_ordinal=True,
    ).to(device)

    specs = [
        ("P1a_scalar_eps0.02", build_p1_local_robustness(X_pair, c_pair, eps=0.02, delta=0.0)),
        ("P1a_per_feature_s1", build_p1_local_robustness(X_pair, c_pair, eps=eps_pf, delta=0.0, scale_factor=1.0)),
        (
            "P2a_mutable_eps0.05",
            build_p2a_mutable_robustness(
                X_pair,
                c_pair,
                mutable_indices=domain_meta["mutable_indices_p2"],
                eps=0.05,
                delta=0.0,
            ),
        ),
    ]

    all_ok = True
    methods = ["IBP", "CROWN", "CROWN-IBP", "CROWN-Optimized"]
    for model_name in ["mlp_shallow", "mlp_deep"]:
        model = load_trained_model(model_name, models_dir / f"{model_name}.pt", map_location=device).to(device)
        lirpa_model = BoundedModule(model, torch.empty_like(X_pair), device=device)

        for spec_name, spec in specs:
            ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=spec.x_L, x_U=spec.x_U)
            x_bound = BoundedTensor(spec.x0, ptb)
            for method in methods:
                try:
                    t0 = time.perf_counter()
                    lb, ub = lirpa_model.compute_bounds(x=(x_bound,), C=spec.C, method=method)
                    dt = time.perf_counter() - t0
                    lb_vals = [round(float(v), 4) for v in lb.view(-1).detach().cpu().tolist()]
                    ub_vals = [round(float(v), 4) for v in ub.view(-1).detach().cpu().tolist()]
                    print(f"[{model_name}] {spec_name} | {method:15s} | lb={lb_vals} ub={ub_vals} ({dt:.3f}s)")
                except Exception:
                    all_ok = False
                    print(f"FAIL [{model_name}] {spec_name} | {method}")
                    traceback.print_exc()

    return all_ok


def run_abcrown_api_smoke_test(device: str) -> bool:
    from abcrown import ABCrownSolver, ConfigBuilder, IOConstraints, input_vars, output_vars

    print("\n--- Test 2: ABCrownSolver Python API (ReLU split vs input split) ---")
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"

    bench = load_benchmark(data_dir / "benchmark_100.pt")
    domain_meta, _ = load_domain_and_scaler(data_dir)
    idx_near = bench["strata"].index("good_correct_near")

    X_one = bench["X"][idx_near : idx_near + 1].to(device)
    c_one = bench["y_pred_shallow"][idx_near : idx_near + 1]
    target_c = int(c_one.item())
    rival_c = 1 - target_c

    p1_spec = build_p1_local_robustness(X_one.cpu(), c_one, eps=0.02, delta=0.0)
    p2a_spec = build_p2a_mutable_robustness(
        X_one.cpu(),
        c_one,
        mutable_indices=domain_meta["mutable_indices_p2"],
        eps=0.05,
        delta=0.0,
    )

    model = load_trained_model("mlp_shallow", models_dir / "mlp_shallow.pt", map_location=device).to(device)
    x, y = input_vars(23), output_vars(2)
    out_cond = (y[target_c] - y[rival_c]) > 0.0

    all_ok = True
    cases = [
        ("P2a_9dims_relu_split", p2a_spec, False),
        ("P2a_9dims_input_split", p2a_spec, True),
        ("P1a_23dims_relu_split", p1_spec, False),
        ("P1a_23dims_input_split", p1_spec, True),
    ]

    for label, spec, use_input_split in cases:
        try:
            lb_vec = spec.x_L[0].to(device)
            ub_vec = spec.x_U[0].to(device)
            box = (x >= lb_vec) & (x <= ub_vec)

            cfg = ConfigBuilder.from_defaults().set("general/device", device).set("bab/timeout", 20)
            if use_input_split:
                cfg = cfg.set("bab/branching/input_split/enable", True)

            solver = ABCrownSolver(model, x, y, config=cfg)
            constraints = IOConstraints(
                input_vars=x,
                output_vars=y,
                input_constraint=box,
                output_constraint=out_cond,
            )
            t0 = time.perf_counter()
            res = solver.verify(constraints=constraints)
            dt = time.perf_counter() - t0
            print(f"[ABCrownSolver] {label:24s} -> status={res.status} ({dt:.3f}s)")
        except Exception:
            all_ok = False
            print(f"FAIL [ABCrownSolver] {label}")
            traceback.print_exc()

    return all_ok


def run_onnx_and_vnnlib_smoke_test(device: str) -> bool:
    print("\n--- Test 3: ONNX dynamic batch loading and VNN-LIB 1.0 parser compatibility ---")
    all_ok = True
    onnx_path = PROJECT_ROOT / "models" / "mlp_shallow.onnx"
    vnnlib_files = [
        ("delta0_p1a", PROJECT_ROOT / "data" / "vnnlib" / "samples" / "p1a_good_near.vnnlib"),
        ("delta0_p3a", PROJECT_ROOT / "data" / "vnnlib" / "p3" / "p3a_high_risk_iqr.vnnlib"),
        ("delta0.5_p1b", PROJECT_ROOT / "data" / "vnnlib" / "samples" / "p1b_d05_good_near.vnnlib"),
    ]

    # Check ONNX loading via onnx2pytorch (used by alpha-beta-CROWN) or onnxruntime
    try:
        import onnx
        import onnx2pytorch

        onnx_model = onnx.load(str(onnx_path))
        converted = onnx2pytorch.ConvertModel(onnx_model, experimental=True).to(device).eval()
        test_x = torch.zeros((2, 23), dtype=torch.float32, device=device)
        with torch.no_grad():
            out = converted(test_x)
        assert out.shape == (2, 2), f"Unexpected ONNX converted output shape: {out.shape}"
        print(f"ONNX ConvertModel PASS (dynamic batch test shape={tuple(out.shape)})")
    except ImportError as exc:
        print(f"ONNX ConvertModel skipped ({exc})")
    except Exception:
        all_ok = False
        print(
            "FAIL ONNX dynamic batch conversion. Fallback: re-export ONNX with static batch shape [1, 23] "
            "(remove dynamic_axes in src/models.py) or load PyTorch nn.Sequential directly in ABCrownSolver."
        )
        traceback.print_exc()

    # Check VNN-LIB 1.0 parsing with alpha-beta-CROWN reader
    read_vnnlib_fn = None
    for mod_name in ("read_vnnlib", "complete_verifier.read_vnnlib", "abcrown.read_vnnlib"):
        try:
            mod = __import__(mod_name, fromlist=["read_vnnlib"])
            if hasattr(mod, "read_vnnlib"):
                read_vnnlib_fn = mod.read_vnnlib
                print(f"Using VNN-LIB parser from {mod_name}")
                break
        except ImportError:
            continue

    if read_vnnlib_fn is None:
        print("Warning: could not locate read_vnnlib in import path; testing via ABCrownSolver if ONNX mode is configured.")
        return all_ok

    for label, vpath in vnnlib_files:
        try:
            if "delta0.5" in label:
                from abcrown import ABCrownSolver, ConfigBuilder, IOConstraints, input_vars, output_vars
                from src.specifications import parse_vnnlib_box

                try:
                    read_vnnlib_fn(str(vpath))
                    print(f"VNN-LIB 1.0 read_vnnlib UNEXPECTED PASS [{label}] {vpath.name}")
                except AssertionError:
                    print(
                        f"VNN-LIB 1.0 read_vnnlib UNSUPPORTED (expected) [{label}] {vpath.name} "
                        "(affine delta > 0 requires IOConstraints API)"
                    )

                parsed_box = parse_vnnlib_box(vpath)
                assert abs(parsed_box["delta"] - 0.5) < 1e-6

                model_chk = load_trained_model(
                    "mlp_shallow", PROJECT_ROOT / "models" / "mlp_shallow.pt", map_location=device
                ).to(device)
                x_v, y_v = input_vars(23), output_vars(2)
                c_v = int(parsed_box["target_class"])
                r_v = 1 - c_v
                lb_v = parsed_box["x_L"].to(device)
                ub_v = parsed_box["x_U"].to(device)
                cfg_v = ConfigBuilder.from_defaults().set("general/device", device).set("bab/timeout", 10)
                solver_v = ABCrownSolver(model_chk, x_v, y_v, config=cfg_v)
                res_v = solver_v.verify(
                    constraints=IOConstraints(
                        input_vars=x_v,
                        output_vars=y_v,
                        input_constraint=(x_v >= lb_v) & (x_v <= ub_v),
                        output_constraint=(y_v[c_v] - y_v[r_v]) > float(parsed_box["delta"]),
                    )
                )
                assert res_v.status in ("verified", "falsified"), f"Unexpected status: {res_v.status}"
                print(
                    f"IOConstraints API PASS [{label}] {vpath.name} -> "
                    f"status={res_v.status} (delta={parsed_box['delta']})"
                )
            else:
                parsed = read_vnnlib_fn(str(vpath))
                print(f"VNN-LIB 1.0 read_vnnlib PASS [{label}] {vpath.name} -> {len(parsed)} spec branch(es)")
        except Exception:
            all_ok = False
            print(f"FAIL VNN-LIB parse [{label}] {vpath.name}")
            traceback.print_exc()

    return all_ok


def main() -> int:
    has_lirpa, has_abcrown, device = _check_environment()
    if not has_lirpa or not has_abcrown:
        print(
            "\nSmoke test skipped: install auto_LiRPA and alpha-beta-CROWN 0.8.0 in a Python 3.11 environment "
            "(GPU machine or Google Colab) before running verification."
        )
        return 1

    ok1 = run_autolirpa_smoke_test(device)
    ok2 = run_abcrown_api_smoke_test(device)
    ok3 = run_onnx_and_vnnlib_smoke_test(device)

    overall = ok1 and ok2 and ok3
    print("\nOverall verification smoke test status:", "PASS" if overall else "FAIL")
    return 0 if overall else 2


if __name__ == "__main__":
    raise SystemExit(main())
