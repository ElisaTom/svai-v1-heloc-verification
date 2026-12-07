from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Sequence
import torch

INPUT_DIM = 23
NUM_CLASSES = 2

DEFAULT_MUTABLE_INDICES_P2 = [13, 15, 16, 17, 18, 19, 20, 21, 22]

HIGH_RISK_CORE_RAW_BOUNDS: dict[int, tuple[float, float | None]] = {
    0: (33.0, 55.0),
    7: (0.0, 75.0),
    9: (0.0, 4.0),
    17: (60.0, None),
}


@dataclass
class BoxSpecification:
    """Input box [x_L, x_U] and linear margin post-condition y_c - y_{1-c} > delta."""

    name: str
    x0: torch.Tensor
    x_L: torch.Tensor
    x_U: torch.Tensor
    target_class: torch.Tensor
    delta: float
    C: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.x0.ndim == 2 and self.x0.shape[1] == INPUT_DIM
        assert self.x_L.shape == self.x0.shape
        assert self.x_U.shape == self.x0.shape
        n = self.x0.shape[0]
        assert self.target_class.shape == (n,)
        assert self.C.shape == (n, 1, NUM_CLASSES)
        assert self.delta >= 0.0
        assert bool(torch.all(self.x_L >= 0.0)) and bool(torch.all(self.x_U <= 1.0))
        assert bool(torch.all(self.x_L <= self.x0 + 1e-7))
        assert bool(torch.all(self.x0 <= self.x_U + 1e-7))
        assert bool(torch.all(self.x_L <= self.x_U))


def build_margin_spec_matrix(
    target_class: torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Build [N, 1, num_classes] matrix C so that (C @ y)[:, 0] = y_c - y_{1-c}."""
    if num_classes != 2:
        raise ValueError(f"Only binary classification is supported, got {num_classes} classes")
    c = target_class.long().view(-1)
    n = c.shape[0]
    # Fused linear spec lets auto_LiRPA cancel shared terms before bound concretization
    C = torch.zeros((n, 1, num_classes), dtype=torch.float32, device=c.device)
    row_idx = torch.arange(n, device=c.device)
    C[row_idx, 0, c] = 1.0
    C[row_idx, 0, 1 - c] = -1.0
    return C


def load_domain_and_scaler(data_dir: str | Path = "data") -> tuple[dict[str, Any], dict[str, Any]]:
    """Load HELOC domain metadata and MinMaxScaler parameters."""
    data_path = Path(data_dir)
    if not data_path.is_absolute() and not data_path.exists():
        project_root = Path(__file__).resolve().parents[1]
        data_path = project_root / data_path

    with open(data_path / "heloc_domain_meta.json", "r", encoding="utf-8") as f:
        domain_meta = json.load(f)
    with open(data_path / "scaler_params.json", "r", encoding="utf-8") as f:
        scaler_params = json.load(f)
    return domain_meta, scaler_params


def raw_to_normalized(
    raw_value: float,
    feature_idx: int,
    scaler_params: dict[str, Any],
) -> float:
    """Map an original-unit feature value into [0, 1] using training MinMax bounds."""
    d_min = float(scaler_params["data_min_"][feature_idx])
    d_rng = float(scaler_params["data_range_"][feature_idx])
    if d_rng <= 0.0:
        return 0.0
    val = (float(raw_value) - d_min) / d_rng
    return float(min(1.0, max(0.0, val)))


def normalized_delta_to_raw(
    eps: float,
    feature_idx: int,
    scaler_params: dict[str, Any],
) -> float:
    """Convert a normalized perturbation step eps into original feature units."""
    d_rng = float(scaler_params["data_range_"][feature_idx])
    return float(eps) * d_rng


def build_per_feature_eps_vector(
    domain_meta: dict[str, Any],
    scaler_params: dict[str, Any],
    scale: float = 1.0,
    active_indices: Sequence[int] | None = None,
    freeze_ordinal: bool = False,
) -> torch.Tensor:
    """Compute per-feature normalized perturbation radius eps_i(s) = s * delta_raw_i / range_i."""
    if scale < 0.0:
        raise ValueError(f"scale must be non-negative, got {scale}")

    feature_names = domain_meta["feature_names"]
    if len(feature_names) != INPUT_DIM:
        raise ValueError(f"Expected {INPUT_DIM} features, got {len(feature_names)}")

    active_set = set(int(i) for i in active_indices) if active_indices is not None else None
    eps_vec = torch.zeros(INPUT_DIM, dtype=torch.float32)

    for idx, feat_name in enumerate(feature_names):
        if active_set is not None and idx not in active_set:
            continue
        feat_meta = domain_meta["features"][feat_name]
        if freeze_ordinal and feat_meta.get("unit") == "ordinal_code":
            continue
        delta_raw = float(feat_meta["delta_raw_unit"])
        d_rng = float(scaler_params["data_range_"][idx])
        if d_rng > 0.0:
            eps_vec[idx] = float(scale) * delta_raw / d_rng

    return eps_vec


def build_per_feature_correspondence_table(
    domain_meta: dict[str, Any],
    scaler_params: dict[str, Any],
    scales: Sequence[float] = (1.0, 2.0, 3.0),
    isotropic_eps_grid: Sequence[float] = (0.01, 0.02, 0.05, 0.10),
) -> dict[str, Any]:
    """Build full 23-feature correspondence table between normalized eps and real financial units."""
    feature_names = domain_meta["feature_names"]
    table: dict[str, Any] = {}

    for idx, feat_name in enumerate(feature_names):
        feat_meta = domain_meta["features"][feat_name]
        is_frozen = feat_meta.get("unit") == "ordinal_code"
        raw_min = float(scaler_params["data_min_"][idx])
        raw_max = float(scaler_params["data_max_"][idx])
        raw_range = float(scaler_params["data_range_"][idx])
        nominal_delta_raw = float(feat_meta["delta_raw_unit"])
        eff_delta_raw = 0.0 if is_frozen else nominal_delta_raw
        eps_s1 = (eff_delta_raw / raw_range) if raw_range > 0.0 else 0.0

        per_feature_raw_delta = {str(float(s)): round(float(s) * eff_delta_raw, 4) for s in scales}
        per_feature_norm_eps = {str(float(s)): round(float(s) * eps_s1, 6) for s in scales}
        isotropic_raw_delta = {str(float(eps)): round(float(eps) * raw_range, 4) for eps in isotropic_eps_grid}

        table[feat_name] = {
            "index": int(idx),
            "unit": feat_meta["unit"],
            "mutability": feat_meta["mutability"],
            "frozen_in_p1_per_feature": is_frozen,
            "raw_min": raw_min,
            "raw_max": raw_max,
            "raw_range": raw_range,
            "delta_raw_unit": eff_delta_raw,
            "nominal_delta_raw_unit": nominal_delta_raw,
            "step_rationale": feat_meta["step_rationale"],
            "eps_norm_at_scale_1": round(eps_s1, 6),
            "per_feature_raw_delta_by_scale": per_feature_raw_delta,
            "per_feature_norm_eps_by_scale": per_feature_norm_eps,
            "isotropic_raw_delta_by_eps": isotropic_raw_delta,
        }

    return table


def make_lirpa_perturbation(spec: BoxSpecification) -> tuple[Any, Any]:
    """Build auto_LiRPA PerturbationLpNorm box and BoundedTensor for a specification."""
    from auto_LiRPA import BoundedTensor, PerturbationLpNorm

    ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=spec.x_L, x_U=spec.x_U)
    x_bound = BoundedTensor(spec.x0, ptb)
    return ptb, x_bound


def _finalize_box(
    x0: torch.Tensor,
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    domain_min: float = 0.0,
    domain_max: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamp box to [domain_min, domain_max] and enforce x_L <= x0 <= x_U."""
    x0_c = torch.clamp(x0.to(dtype=torch.float32), domain_min, domain_max)
    lb = torch.clamp(x_L.to(dtype=torch.float32), domain_min, domain_max)
    ub = torch.clamp(x_U.to(dtype=torch.float32), domain_min, domain_max)
    lb = torch.minimum(lb, ub)
    lb = torch.minimum(lb, x0_c)
    ub = torch.maximum(ub, x0_c)
    return x0_c, lb, ub


def build_p1_local_robustness(
    X: torch.Tensor,
    target_class: torch.Tensor,
    eps: float | Sequence[float] | torch.Tensor,
    delta: float = 0.0,
    domain_min: float = 0.0,
    domain_max: float = 1.0,
    name_override: str | None = None,
    scale_factor: float | None = None,
) -> BoxSpecification:
    """Build P1 local l_inf or per-feature box intersected with [0, 1]^23 and threshold delta."""
    if delta < 0.0:
        raise ValueError(f"delta must be non-negative, got {delta}")

    if isinstance(eps, (int, float)):
        eps_val = float(eps)
        if eps_val < 0.0:
            raise ValueError(f"eps must be non-negative, got {eps}")
        x0, lb, ub = _finalize_box(X, X - eps_val, X + eps_val, domain_min, domain_max)
        default_name = f"P1a_local_eps{eps_val:g}" if delta == 0.0 else f"P1b_margin_eps{eps_val:g}_delta{delta:g}"
        eps_mode = "isotropic_scalar"
        eps_meta: dict[str, Any] = {"eps": eps_val}
    else:
        eps_vec = torch.as_tensor(eps, dtype=torch.float32, device=X.device).view(-1)
        if eps_vec.numel() != INPUT_DIM:
            raise ValueError(f"Expected eps vector of length {INPUT_DIM}, got {eps_vec.numel()}")
        if bool(torch.any(eps_vec < 0.0)):
            raise ValueError("All elements of eps vector must be non-negative")
        x0, lb, ub = _finalize_box(
            X,
            X - eps_vec.unsqueeze(0),
            X + eps_vec.unsqueeze(0),
            domain_min,
            domain_max,
        )
        s_tag = f"_s{scale_factor:g}" if scale_factor is not None else ""
        default_name = (
            f"P1a_per_feature{s_tag}" if delta == 0.0 else f"P1b_per_feature{s_tag}_delta{delta:g}"
        )
        eps_mode = "per_feature_vector"
        eps_meta = {
            "scale_factor": float(scale_factor) if scale_factor is not None else None,
            "eps_vector": [float(v) for v in eps_vec.tolist()],
        }

    c = target_class.long().view(-1)
    C = build_margin_spec_matrix(c)
    name = name_override if name_override is not None else default_name

    metadata: dict[str, Any] = {
        "property_family": "P1b" if delta > 0.0 else "P1a",
        "eps_mode": eps_mode,
        "delta": float(delta),
        "domain_bounds": [float(domain_min), float(domain_max)],
    }
    metadata.update(eps_meta)

    return BoxSpecification(
        name=name,
        x0=x0,
        x_L=lb,
        x_U=ub,
        target_class=c,
        delta=float(delta),
        C=C,
        metadata=metadata,
    )


def build_p2a_mutable_robustness(
    X: torch.Tensor,
    target_class: torch.Tensor,
    mutable_indices: Sequence[int] | None = None,
    eps: float | Sequence[float] | torch.Tensor = 0.05,
    delta: float = 0.0,
    domain_min: float = 0.0,
    domain_max: float = 1.0,
    name_override: str | None = None,
) -> BoxSpecification:
    """Build P2a box perturbing only short-term mutable features while freezing historical ones."""
    if mutable_indices is None:
        mutable_idx = list(DEFAULT_MUTABLE_INDICES_P2)
    else:
        mutable_idx = [int(i) for i in mutable_indices]

    if any(i < 0 or i >= INPUT_DIM for i in mutable_idx):
        raise ValueError(f"mutable_indices out of range [0, {INPUT_DIM - 1}]: {mutable_idx}")

    eps_vec = torch.zeros(INPUT_DIM, dtype=torch.float32, device=X.device)
    if isinstance(eps, (int, float)):
        if eps < 0.0:
            raise ValueError(f"eps must be non-negative, got {eps}")
        eps_vec[mutable_idx] = float(eps)
        eps_desc: float | list[float] = float(eps)
    else:
        eps_t = torch.as_tensor(eps, dtype=torch.float32, device=X.device).view(-1)
        if torch.any(eps_t < 0.0):
            raise ValueError("All elements of eps must be non-negative")
        if eps_t.numel() == len(mutable_idx):
            eps_vec[mutable_idx] = eps_t
        elif eps_t.numel() == INPUT_DIM:
            eps_vec[mutable_idx] = eps_t[mutable_idx]
        else:
            raise ValueError(
                f"Expected eps of length {len(mutable_idx)} or {INPUT_DIM}, got {eps_t.numel()}"
            )
        eps_desc = [float(v) for v in eps_vec[mutable_idx].tolist()]

    # Frozen coordinates receive eps_vec == 0 so x_L == x_U == X
    x0, lb, ub = _finalize_box(
        X,
        X - eps_vec.unsqueeze(0),
        X + eps_vec.unsqueeze(0),
        domain_min,
        domain_max,
    )
    c = target_class.long().view(-1)
    C = build_margin_spec_matrix(c)
    frozen_idx = [j for j in range(INPUT_DIM) if j not in set(mutable_idx)]

    return BoxSpecification(
        name=name_override if name_override is not None else "P2a_mutable_features",
        x0=x0,
        x_L=lb,
        x_U=ub,
        target_class=c,
        delta=float(delta),
        C=C,
        metadata={
            "property_family": "P2a",
            "mutable_indices": mutable_idx,
            "frozen_indices": frozen_idx,
            "eps": eps_desc,
            "delta": float(delta),
        },
    )


def build_p2b_directional_improving(
    X: torch.Tensor,
    eps_score_up: float = 0.30,
    eps_burden_down: float = 0.30,
    score_idx: int = 0,
    burden_idx: int = 17,
    delta: float = 0.0,
) -> BoxSpecification:
    """Build P2b one-sided directional robustness box for Good applicants (higher score, lower burden; preserves Good decision, distinct from two-input monotonicity)."""
    if eps_score_up < 0.0 or eps_burden_down < 0.0:
        raise ValueError("Directional perturbation steps must be non-negative")

    x0 = torch.clamp(X.to(dtype=torch.float32), 0.0, 1.0)
    lb = x0.clone()
    ub = x0.clone()

    # ExternalRiskEstimate only increases; NetFractionRevolvingBurden only decreases
    ub[:, score_idx] = torch.clamp(x0[:, score_idx] + float(eps_score_up), 0.0, 1.0)
    lb[:, burden_idx] = torch.clamp(x0[:, burden_idx] - float(eps_burden_down), 0.0, 1.0)

    x0, lb, ub = _finalize_box(x0, lb, ub, 0.0, 1.0)
    c = torch.ones(x0.shape[0], dtype=torch.long, device=x0.device)
    C = build_margin_spec_matrix(c)

    return BoxSpecification(
        name="P2b_directional_improving",
        x0=x0,
        x_L=lb,
        x_U=ub,
        target_class=c,
        delta=float(delta),
        C=C,
        metadata={
            "property_family": "P2b",
            "score_idx": int(score_idx),
            "burden_idx": int(burden_idx),
            "eps_score_up": float(eps_score_up),
            "eps_burden_down": float(eps_burden_down),
            "delta": float(delta),
        },
    )


def build_p3_high_risk_region(
    X_train: torch.Tensor,
    X_train_raw: torch.Tensor,
    scaler_params: dict[str, Any],
    variant: str = "iqr",
    delta: float = 0.0,
) -> BoxSpecification:
    """Build P3 global safety box for severe delinquency and high credit utilization profiles."""
    if X_train.shape[1] != INPUT_DIM or X_train_raw.shape[1] != INPUT_DIM:
        raise ValueError("Expected 23-dimensional HELOC training tensors")

    # Derive upper bound of NetFractionRevolvingBurden (idx 17) from train scaler max (=1.0 normalized)
    core_bounds: dict[int, tuple[float, float]] = {}
    for idx, (raw_lo, raw_hi) in HIGH_RISK_CORE_RAW_BOUNDS.items():
        hi_val = float(scaler_params["data_max_"][idx]) if raw_hi is None else float(raw_hi)
        core_bounds[idx] = (float(raw_lo), hi_val)

    # Quantiles on non-core coordinates come strictly from X_train to avoid test leakage
    hr_mask = torch.ones(X_train_raw.shape[0], dtype=torch.bool, device=X_train_raw.device)
    for idx, (raw_lo, raw_hi) in core_bounds.items():
        hr_mask = hr_mask & (X_train_raw[:, idx] >= raw_lo) & (X_train_raw[:, idx] <= raw_hi)

    n_hr = int(hr_mask.sum().item())
    if n_hr == 0:
        raise ValueError("No training samples matched the high-risk domain criteria")

    X_hr = X_train[hr_mask].to(dtype=torch.float32)

    if variant == "iqr":
        lb = torch.quantile(X_hr, 0.25, dim=0)
        ub = torch.quantile(X_hr, 0.75, dim=0)
        name = "P3a_high_risk_iqr"
    elif variant == "q10_q90":
        lb = torch.quantile(X_hr, 0.10, dim=0)
        ub = torch.quantile(X_hr, 0.90, dim=0)
        name = "P3b_high_risk_q10_q90"
    elif variant == "unconstrained":
        lb = torch.zeros(INPUT_DIM, dtype=torch.float32)
        ub = torch.ones(INPUT_DIM, dtype=torch.float32)
        name = "P3c_high_risk_unconstrained"
    else:
        raise ValueError(
            f"Unknown P3 variant '{variant}'. Expected 'iqr', 'q10_q90' or 'unconstrained'"
        )

    core_norm_bounds = {}
    for idx, (raw_lo, raw_hi) in core_bounds.items():
        norm_lo = raw_to_normalized(raw_lo, idx, scaler_params)
        norm_hi = raw_to_normalized(raw_hi, idx, scaler_params)
        lb[idx] = norm_lo
        ub[idx] = norm_hi
        core_norm_bounds[int(idx)] = [norm_lo, norm_hi]

    lb = torch.clamp(lb, 0.0, 1.0).unsqueeze(0)
    ub = torch.clamp(ub, 0.0, 1.0).unsqueeze(0)
    lb = torch.minimum(lb, ub)
    x0 = 0.5 * (lb + ub)
    x0, lb, ub = _finalize_box(x0, lb, ub, 0.0, 1.0)

    # Bad = 0 must dominate Good = 1 across the high-risk box
    c = torch.tensor([0], dtype=torch.long)
    C = build_margin_spec_matrix(c)

    return BoxSpecification(
        name=name,
        x0=x0,
        x_L=lb,
        x_U=ub,
        target_class=c,
        delta=float(delta),
        C=C,
        metadata={
            "property_family": "P3",
            "variant": variant,
            "train_high_risk_count": n_hr,
            "core_raw_bounds": {int(k): list(v) for k, v in core_bounds.items()},
            "core_norm_bounds": core_norm_bounds,
            "delta": float(delta),
        },
    )


def _format_vnnlib_real(val: float) -> str:
    """Format a float with full IEEE-754 float64 precision for exact round-trip."""
    s = f"{float(val):.17g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def export_vnnlib_single(
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    target_class: int,
    out_path: str | Path,
    delta: float = 0.0,
    comment: str | None = None,
) -> Path:
    """Export one box specification to VNN-LIB 1.0 (delta=0) or archival SMT-LIB2 (delta>0, verified via IOConstraints)."""
    lb = x_L.detach().cpu().view(-1).to(dtype=torch.float64).numpy()
    ub = x_U.detach().cpu().view(-1).to(dtype=torch.float64).numpy()
    if lb.shape[0] != INPUT_DIM or ub.shape[0] != INPUT_DIM:
        raise ValueError(f"Expected {INPUT_DIM} inputs, got {lb.shape[0]} and {ub.shape[0]}")

    c = int(target_class)
    if c not in (0, 1):
        raise ValueError(f"target_class must be 0 or 1, got {c}")
    if delta < 0.0:
        raise ValueError(f"delta must be non-negative, got {delta}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    if comment:
        for line in comment.splitlines():
            lines.append(f"; {line}")
    else:
        lines.append(f"; VNN-LIB 1.0 specification (target_class={c}, delta={_format_vnnlib_real(delta)})")

    lines.append("")
    for i in range(INPUT_DIM):
        lines.append(f"(declare-const X_{i} Real)")
    lines.append("")
    lines.append("(declare-const Y_0 Real)")
    lines.append("(declare-const Y_1 Real)")
    lines.append("")
    lines.append("; Input domain constraints")

    for i in range(INPUT_DIM):
        lo_val = float(lb[i])
        hi_val = float(ub[i])
        assert lo_val <= hi_val, f"Invalid input bounds at index {i}: {lo_val} > {hi_val}"
        lo_str = _format_vnnlib_real(lo_val)
        hi_str = _format_vnnlib_real(hi_val)
        assert float(lo_str) <= lo_val and float(hi_str) >= hi_val, (
            f"Formatted bounds tightened box at index {i}"
        )
        assert float(lo_str) <= float(hi_str), f"Formatted bounds inverted at index {i}"
        lines.append(f"(assert (>= X_{i} {lo_str}))")
        lines.append(f"(assert (<= X_{i} {hi_str}))")

    lines.append("")
    lines.append("; Unsafe output region (negation of post-condition: unsat => safe, sat => cex)")
    rival = 1 - c
    if delta == 0.0:
        lines.append(f"(assert (>= Y_{rival} Y_{c}))")
    else:
        lines.append(
            "; Note: affine margin offset delta > 0 is outside read_vnnlib VNN-LIB 1.0 two-token syntax; "
            "verify via ABCrownSolver IOConstraints API"
        )
        lines.append(f"(assert (<= (- Y_{c} Y_{rival}) {_format_vnnlib_real(delta)}))")

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def export_vnnlib_batch(
    spec: BoxSpecification,
    out_dir: str | Path,
    prefix: str,
    onnx_rel_path: str | None = None,
    timeout: int = 120,
) -> list[Path]:
    """Export all instances in a BoxSpecification to VNN-LIB 1.0 files and optional CSV."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    n = spec.x0.shape[0]
    exported_paths: list[Path] = []
    csv_rows: list[str] = []

    project_root = Path(__file__).resolve().parents[1]
    for idx in range(n):
        c = int(spec.target_class[idx].item())
        file_name = f"{prefix}_{idx:03d}.vnnlib" if n > 1 else f"{prefix}.vnnlib"
        vnn_path = target_dir / file_name
        header = f"{spec.name} | item={idx} | target_class={c} | delta={spec.delta:.6f}"
        export_vnnlib_single(
            x_L=spec.x_L[idx],
            x_U=spec.x_U[idx],
            target_class=c,
            out_path=vnn_path,
            delta=spec.delta,
            comment=header,
        )
        exported_paths.append(vnn_path)
        if onnx_rel_path is not None:
            try:
                vnn_csv_path = vnn_path.resolve().relative_to(project_root.resolve()).as_posix()
            except ValueError:
                vnn_csv_path = vnn_path.as_posix()
            csv_rows.append(f"{onnx_rel_path},{vnn_csv_path},{int(timeout)}")

    if onnx_rel_path is not None:
        csv_path = target_dir / f"{prefix}_instances.csv"
        csv_path.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    return exported_paths


def parse_vnnlib_box(vnnlib_path: str | Path) -> dict[str, Any]:
    """Parse a VNN-LIB 1.0 file back into x_L, x_U, target_class and delta for validation."""
    text = Path(vnnlib_path).read_text(encoding="utf-8")
    lb = torch.full((INPUT_DIM,), float("-inf"), dtype=torch.float64)
    ub = torch.full((INPUT_DIM,), float("inf"), dtype=torch.float64)

    ge_pattern = re.compile(r"\(assert\s+\(>=\s+X_(\d+)\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\)\)")
    le_pattern = re.compile(r"\(assert\s+\(<=\s+X_(\d+)\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\)\)")

    for idx_str, val_str in ge_pattern.findall(text):
        lb[int(idx_str)] = float(val_str)
    for idx_str, val_str in le_pattern.findall(text):
        ub[int(idx_str)] = float(val_str)

    if bool(torch.any(torch.isinf(lb))) or bool(torch.any(torch.isinf(ub))):
        raise ValueError(f"Missing input bounds in {vnnlib_path}")

    out_ge_pattern = re.compile(r"\(assert\s+\(>=\s+Y_(\d+)\s+Y_(\d+)\)\)")
    out_delta_pattern = re.compile(
        r"\(assert\s+\(<=\s+\(-\s+Y_(\d+)\s+Y_(\d+)\)\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\)\)"
    )

    match_ge = out_ge_pattern.search(text)
    match_delta = out_delta_pattern.search(text)

    if match_ge is not None:
        rival = int(match_ge.group(1))
        target_class = int(match_ge.group(2))
        assert rival == 1 - target_class
        delta = 0.0
    elif match_delta is not None:
        target_class = int(match_delta.group(1))
        rival = int(match_delta.group(2))
        assert rival == 1 - target_class
        delta = float(match_delta.group(3))
    else:
        raise ValueError(f"Could not parse output assertion in {vnnlib_path}")

    return {
        "x_L": lb.to(dtype=torch.float32),
        "x_U": ub.to(dtype=torch.float32),
        "target_class": target_class,
        "delta": delta,
    }
