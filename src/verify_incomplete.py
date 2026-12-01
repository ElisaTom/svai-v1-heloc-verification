from dataclasses import dataclass, field
import time
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.models import classification_margin
from src.specifications import BoxSpecification

INCOMPLETE_METHODS: tuple[str, ...] = ("IBP", "CROWN-IBP", "CROWN", "CROWN-Optimized")

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "IBP": "IBP",
    "CROWN-IBP": "CROWN-IBP",
    "CROWN": "CROWN",
    "CROWN-Optimized": "alpha-CROWN",
}

DEFAULT_ALPHA_CROWN_OPTS: dict[str, Any] = {
    "iteration": 50,
    "lr_alpha": 0.25,
    "lr_decay": 0.98,
    "early_stop_patience": 10,
    "fix_interm_bounds": True,
    "keep_best": True,
    "start_save_best": 0.0,
    "init_alpha": True,
}


@dataclass
class IncompleteBoundResult:
    """Certified margin bounds produced by an incomplete auto_LiRPA verifier."""

    model_name: str
    spec_name: str
    method: str
    delta: float
    lb: torch.Tensor
    ub: torch.Tensor | None
    clean_margin: torch.Tensor
    verified: torch.Tensor
    elapsed_sec: float
    device: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CertifiedSweepResult:
    """Per-profile incomplete verification results across an ordered budget grid."""

    model_name: str
    method: str
    budgets: list[float]
    delta: float
    clean_margin: torch.Tensor
    lb_by_budget: torch.Tensor
    verified_by_budget: torch.Tensor
    max_certified_budget: torch.Tensor
    elapsed_by_budget: list[float]
    total_elapsed_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_incomplete_bounds(
    model: nn.Module,
    spec: BoxSpecification,
    method: str,
    device: str | torch.device | None = None,
    model_name: str = "model",
    bound_upper: bool | None = None,
    alpha_opts: dict[str, Any] | None = None,
) -> IncompleteBoundResult:
    """Compute certified bounds on the fused margin y_c - y_{1-c} via auto_LiRPA."""
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

    if method not in INCOMPLETE_METHODS:
        raise ValueError(f"Unsupported method '{method}'. Expected one of {INCOMPLETE_METHODS}")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dev = model.to(dev).eval()

    x0 = spec.x0.to(dev, dtype=torch.float32)
    x_L = spec.x_L.to(dev, dtype=torch.float32)
    x_U = spec.x_U.to(dev, dtype=torch.float32)
    C = spec.C.to(dev, dtype=torch.float32)
    target_c = spec.target_class.to(dev)

    with torch.no_grad():
        clean_logits = model_dev(x0)
        clean_margin = classification_margin(clean_logits, target_c).detach().cpu()

    # Optimize only the lower bound in alpha-CROWN by default
    compute_ub = (method != "CROWN-Optimized") if bound_upper is None else bool(bound_upper)

    bound_opts: dict[str, Any] | None = None
    if method == "CROWN-Optimized":
        merged_alpha = dict(DEFAULT_ALPHA_CROWN_OPTS)
        if alpha_opts:
            merged_alpha.update(alpha_opts)
        bound_opts = {"optimize_bound_args": merged_alpha}

    # Build a fresh BoundedModule per call to avoid stale alpha state across batch sizes
    lirpa_model = BoundedModule(model_dev, torch.empty_like(x0), bound_opts=bound_opts, device=dev)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=x_L, x_U=x_U)
    x_bound = BoundedTensor(x0, ptb)

    _sync_device(dev)
    t0 = time.perf_counter()
    if method == "CROWN-Optimized":
        lb_raw, ub_raw = lirpa_model.compute_bounds(
            x=(x_bound,),
            C=C,
            method=method,
            bound_lower=True,
            bound_upper=compute_ub,
        )
    else:
        with torch.no_grad():
            lb_raw, ub_raw = lirpa_model.compute_bounds(
                x=(x_bound,),
                C=C,
                method=method,
                bound_lower=True,
                bound_upper=compute_ub,
            )
    _sync_device(dev)
    elapsed = time.perf_counter() - t0

    lb = lb_raw.detach().view(-1).cpu().to(dtype=torch.float32)
    ub = ub_raw.detach().view(-1).cpu().to(dtype=torch.float32) if ub_raw is not None else None
    verified = lb > float(spec.delta)

    return IncompleteBoundResult(
        model_name=model_name,
        spec_name=spec.name,
        method=method,
        delta=float(spec.delta),
        lb=lb,
        ub=ub,
        clean_margin=clean_margin,
        verified=verified,
        elapsed_sec=float(elapsed),
        device=str(dev),
        metadata={
            "display_method": METHOD_DISPLAY_NAMES[method],
            "bound_upper": compute_ub,
            "alpha_opts": bound_opts["optimize_bound_args"] if bound_opts is not None else None,
            "spec_metadata": spec.metadata,
        },
    )


def compute_naive_separate_bounds(
    model: nn.Module,
    spec: BoxSpecification,
    method: str = "CROWN",
    device: str | torch.device | None = None,
    model_name: str = "model",
) -> IncompleteBoundResult:
    """Compute naive margin lower bound lb(y_c) - ub(y_{1-c}) without C-matrix fusion."""
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

    if method not in ("IBP", "CROWN-IBP", "CROWN"):
        raise ValueError(f"Naive separate ablation expects IBP, CROWN-IBP or CROWN, got '{method}'")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dev = model.to(dev).eval()

    x0 = spec.x0.to(dev, dtype=torch.float32)
    x_L = spec.x_L.to(dev, dtype=torch.float32)
    x_U = spec.x_U.to(dev, dtype=torch.float32)
    target_c = spec.target_class.to(dev)

    with torch.no_grad():
        clean_margin = classification_margin(model_dev(x0), target_c).detach().cpu()

    lirpa_model = BoundedModule(model_dev, torch.empty_like(x0), device=dev)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=x_L, x_U=x_U)
    x_bound = BoundedTensor(x0, ptb)

    _sync_device(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        y_lb, y_ub = lirpa_model.compute_bounds(
            x=(x_bound,),
            C=None,
            method=method,
            bound_lower=True,
            bound_upper=True,
        )
    _sync_device(dev)
    elapsed = time.perf_counter() - t0

    n = x0.shape[0]
    rows = torch.arange(n, device=dev)
    c_idx = target_c.long().view(-1)
    r_idx = 1 - c_idx

    # Naive difference loses shared linear terms between output logits
    lb_naive = (y_lb[rows, c_idx] - y_ub[rows, r_idx]).detach().cpu().to(dtype=torch.float32)
    ub_naive = (y_ub[rows, c_idx] - y_lb[rows, r_idx]).detach().cpu().to(dtype=torch.float32)

    return IncompleteBoundResult(
        model_name=model_name,
        spec_name=spec.name,
        method=f"{method}_naive_separate",
        delta=float(spec.delta),
        lb=lb_naive,
        ub=ub_naive,
        clean_margin=clean_margin,
        verified=(lb_naive > float(spec.delta)),
        elapsed_sec=float(elapsed),
        device=str(dev),
        metadata={"base_method": method, "fused_C": False},
    )


def verify_incomplete_soundness(
    result: IncompleteBoundResult,
    pgd_margins: torch.Tensor | None = None,
    pgd_falsified: torch.Tensor | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Check mathematical soundness of incomplete bounds against clean and PGD margins."""
    lb = result.lb.detach().cpu()
    clean_m = result.clean_margin.detach().cpu()
    verified = result.verified.detach().cpu()

    max_clean_violation = float(torch.max(lb - clean_m).item())
    assert max_clean_violation <= tol, (
        f"Unsound lower bound > clean margin on {result.model_name} | {result.spec_name} | "
        f"{result.method}: max(lb - clean)={max_clean_violation:.3e}"
    )

    max_ub_violation = 0.0
    if result.ub is not None:
        ub = result.ub.detach().cpu()
        max_ub_violation = float(torch.max(clean_m - ub).item())
        assert max_ub_violation <= tol, (
            f"Unsound upper bound < clean margin on {result.model_name} | {result.spec_name} | "
            f"{result.method}: max(clean - ub)={max_ub_violation:.3e}"
        )
        max_inv = float(torch.max(lb - ub).item())
        assert max_inv <= tol, (
            f"Inverted interval lb > ub on {result.model_name} | {result.spec_name} | "
            f"{result.method}: max(lb - ub)={max_inv:.3e}"
        )

    max_pgd_violation = None
    unsound_overlap_count = 0
    if pgd_margins is not None:
        pgd_m = pgd_margins.detach().cpu().view(-1)
        max_pgd_violation = float(torch.max(lb - pgd_m).item())
        assert max_pgd_violation <= tol, (
            f"Unsound lower bound > PGD margin on {result.model_name} | {result.spec_name} | "
            f"{result.method}: max(lb - pgd)={max_pgd_violation:.3e}"
        )

    if pgd_falsified is not None:
        fals = pgd_falsified.detach().cpu().bool().view(-1)
        unsound_overlap_count = int((verified & fals).sum().item())
        assert unsound_overlap_count == 0, (
            f"Unsound certification on PGD-falsified instances: {unsound_overlap_count} overlap(s) "
            f"on {result.model_name} | {result.spec_name} | {result.method}"
        )

    return {
        "max_lb_minus_clean": max_clean_violation,
        "max_clean_minus_ub": max_ub_violation,
        "max_lb_minus_pgd": max_pgd_violation,
        "unsound_verified_and_falsified_overlap": unsound_overlap_count,
        "passed": True,
    }


def sweep_incomplete_bounds(
    model: nn.Module,
    specs_by_budget: Sequence[tuple[float, BoxSpecification]],
    method: str,
    device: str | torch.device | None = None,
    model_name: str = "model",
    alpha_opts: dict[str, Any] | None = None,
) -> CertifiedSweepResult:
    """Evaluate an incomplete verifier across an ascending sequence of nested box budgets."""
    if not specs_by_budget:
        raise ValueError("specs_by_budget cannot be empty")

    budgets = [float(b) for b, _ in specs_by_budget]
    for a, b in zip(budgets, budgets[1:]):
        if b < a:
            raise ValueError(f"Budgets must be sorted in ascending order, got {budgets}")

    lb_list: list[torch.Tensor] = []
    ver_list: list[torch.Tensor] = []
    elapsed_list: list[float] = []
    clean_margin_ref: torch.Tensor | None = None
    delta_ref = float(specs_by_budget[0][1].delta)

    for b_val, spec in specs_by_budget:
        if abs(float(spec.delta) - delta_ref) > 1e-9:
            raise ValueError(f"Inconsistent delta across sweep budgets: {spec.delta} vs {delta_ref}")
        res = compute_incomplete_bounds(
            model=model,
            spec=spec,
            method=method,
            device=device,
            model_name=model_name,
            alpha_opts=alpha_opts,
        )
        verify_incomplete_soundness(res)
        if clean_margin_ref is None:
            clean_margin_ref = res.clean_margin
        lb_list.append(res.lb)
        ver_list.append(res.verified)
        elapsed_list.append(res.elapsed_sec)

    assert clean_margin_ref is not None
    lb_by_budget = torch.stack(lb_list, dim=0)
    verified_by_budget = torch.stack(ver_list, dim=0)

    n = clean_margin_ref.shape[0]
    max_cert = torch.zeros(n, dtype=torch.float32)
    for k, b_val in enumerate(budgets):
        # Record the largest budget where the box is certified
        max_cert = torch.where(verified_by_budget[k], torch.full_like(max_cert, b_val), max_cert)

    return CertifiedSweepResult(
        model_name=model_name,
        method=method,
        budgets=budgets,
        delta=delta_ref,
        clean_margin=clean_margin_ref,
        lb_by_budget=lb_by_budget,
        verified_by_budget=verified_by_budget,
        max_certified_budget=max_cert,
        elapsed_by_budget=elapsed_list,
        total_elapsed_sec=float(sum(elapsed_list)),
        metadata={"display_method": METHOD_DISPLAY_NAMES[method]},
    )
