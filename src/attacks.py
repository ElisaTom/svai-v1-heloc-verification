from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import classification_margin
from src.specifications import BoxSpecification, build_p1_local_robustness


@dataclass
class AttackResult:
    """Container for empirical falsification outputs over a batch of specifications."""

    best_margin: torch.Tensor
    x_adv: torch.Tensor
    eta: torch.Tensor
    falsified: torch.Tensor
    clean_margin: torch.Tensor
    steps_executed: int
    elapsed_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)


def spec_class_margin(
    logits: torch.Tensor,
    target_class: torch.Tensor,
) -> torch.Tensor:
    """Compute classification margin f_y(x) - max_{j != y} f_j(x)."""
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError(f"Expected 2D logits with at least 2 classes, got shape {tuple(logits.shape)}")
    y = target_class.long().view(-1)
    if logits.shape[1] == 2:
        return classification_margin(logits, y)
    target_logits = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    rival_mask = F.one_hot(y, num_classes=logits.shape[1]).bool()
    rival_logits = logits.masked_fill(rival_mask, float("-inf")).max(dim=1).values
    return target_logits - rival_logits


def spec_score_margin(
    logits: torch.Tensor,
    target_class: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract scalar score f(x) from single-output networks."""
    del target_class
    if logits.ndim == 1:
        return logits
    return logits[:, 0]


def _infer_device(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    fallback_tensor: torch.Tensor,
) -> torch.device:
    if isinstance(model, nn.Module):
        model.eval()
        first_param = next(model.parameters(), None)
        if first_param is not None:
            return first_param.device
        first_buf = next(model.buffers(), None)
        if first_buf is not None:
            return first_buf.device
    return fallback_tensor.device


def _resolve_margin_fn(
    target_class: torch.Tensor | None,
    spec_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None,
) -> Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]:
    if spec_fn is not None:
        return spec_fn
    if target_class is None:
        raise ValueError("target_class must be provided when spec_fn is None")
    return lambda logits, y: spec_class_margin(logits, y)  # type: ignore[arg-type]


def _broadcast_feature_tensor(
    value: float | Sequence[float] | torch.Tensor,
    shape: tuple[int, int],
    device: torch.device,
    name: str,
) -> torch.Tensor:
    b, d = shape
    if isinstance(value, (int, float)):
        t = torch.full((b, d), float(value), dtype=torch.float32, device=device)
    else:
        raw = torch.as_tensor(value, dtype=torch.float32, device=device)
        if raw.ndim == 0:
            t = raw.view(1, 1).expand(b, d).clone()
        elif raw.ndim == 1 and raw.shape[0] == d:
            t = raw.unsqueeze(0).expand(b, d).clone()
        elif raw.shape == (b, d):
            t = raw.clone()
        else:
            raise ValueError(f"Expected {name} as scalar, shape ({d},) or ({b}, {d}); got {tuple(raw.shape)}")
    if bool(torch.any(t < 0.0)):
        raise ValueError(f"All entries of {name} must be non-negative")
    return t


def resolve_box_bounds(
    x0: torch.Tensor,
    eps: float | Sequence[float] | torch.Tensor | None = None,
    x_L: torch.Tensor | None = None,
    x_U: torch.Tensor | None = None,
    domain: tuple[float, float] = (0.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve element-wise box [x_L, x_U] from explicit bounds or eps intersected with domain."""
    if x0.ndim != 2:
        raise ValueError(f"Expected 2D input tensor x0, got shape {tuple(x0.shape)}")
    if domain[0] > domain[1]:
        raise ValueError(f"Invalid domain bounds {domain}")
    if (x_L is None) != (x_U is None):
        raise ValueError("Both x_L and x_U must be provided together")

    x0_f = x0.to(dtype=torch.float32)
    d_lo, d_hi = float(domain[0]), float(domain[1])

    if x_L is not None and x_U is not None:
        lb = x_L.to(device=x0_f.device, dtype=torch.float32)
        ub = x_U.to(device=x0_f.device, dtype=torch.float32)
        if lb.shape != x0_f.shape or ub.shape != x0_f.shape:
            raise ValueError(
                f"Expected x_L and x_U with shape {tuple(x0_f.shape)}, got {tuple(lb.shape)} and {tuple(ub.shape)}"
            )
        lb = torch.clamp(lb, d_lo, d_hi)
        ub = torch.clamp(ub, d_lo, d_hi)
        if not bool(torch.all(lb <= ub + 1e-7)):
            raise ValueError("Box lower bounds exceed upper bounds")
        lb = torch.minimum(lb, ub)

        if eps is not None:
            eps_t = _broadcast_feature_tensor(eps, (x0_f.shape[0], x0_f.shape[1]), x0_f.device, "eps")
            exp_lb = torch.clamp(x0_f - eps_t, d_lo, d_hi)
            exp_ub = torch.clamp(x0_f + eps_t, d_lo, d_hi)
            if not (torch.allclose(lb, exp_lb, atol=1e-6) and torch.allclose(ub, exp_ub, atol=1e-6)):
                raise ValueError("Provided (x_L, x_U) bounds are inconsistent with eps")
        return lb, ub

    if eps is None:
        raise ValueError("Either eps or (x_L, x_U) must be provided")

    eps_t = _broadcast_feature_tensor(eps, (x0_f.shape[0], x0_f.shape[1]), x0_f.device, "eps")
    lb = torch.clamp(x0_f - eps_t, d_lo, d_hi)
    ub = torch.clamp(x0_f + eps_t, d_lo, d_hi)
    lb = torch.minimum(lb, ub)
    return lb, ub


def fgsm_attack(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    target_class: torch.Tensor | None,
    eps: float | Sequence[float] | torch.Tensor | None = None,
    x_L: torch.Tensor | None = None,
    x_U: torch.Tensor | None = None,
    delta: float = 0.0,
    objective: str = "margin",
    spec_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    domain: tuple[float, float] = (0.0, 1.0),
) -> AttackResult:
    """Single-step signed-gradient attack projected onto [x_L, x_U]."""
    if delta < 0.0:
        raise ValueError(f"delta must be non-negative, got {delta}")

    t0 = time.perf_counter()
    device = _infer_device(model, x0)
    x0_d = x0.detach().to(device=device, dtype=torch.float32)
    lb, ub = resolve_box_bounds(x0_d, eps=eps, x_L=x_L, x_U=x_U, domain=domain)
    y_d = None if target_class is None else target_class.detach().to(device=device, dtype=torch.long).view(-1)
    if y_d is not None and y_d.shape[0] != x0_d.shape[0]:
        raise ValueError(f"target_class length {y_d.shape[0]} does not match batch size {x0_d.shape[0]}")

    margin_fn = _resolve_margin_fn(y_d, spec_fn)

    with torch.no_grad():
        clean_margin = margin_fn(model(x0_d), y_d).detach().to(dtype=torch.float32)

    x_in = x0_d.clone().requires_grad_(True)
    logits = model(x_in)
    if objective == "margin":
        margin_val = margin_fn(logits, y_d)
        grad_x = torch.autograd.grad(margin_val.sum(), x_in)[0]
        direction = -grad_x.sign()
    elif objective == "ce":
        if y_d is None:
            raise ValueError("target_class is required when objective='ce'")
        loss = F.cross_entropy(logits, y_d, reduction="sum")
        grad_x = torch.autograd.grad(loss, x_in)[0]
        direction = grad_x.sign()
    else:
        raise ValueError(f"Unknown FGSM objective '{objective}'. Expected 'margin' or 'ce'")

    # Use full box width so asymmetric intervals (P2b, P3) step cleanly to the opposite face
    full_width = ub - lb
    x_adv = torch.min(torch.max(x0_d + direction * full_width, lb), ub).detach()

    with torch.no_grad():
        adv_margin = margin_fn(model(x_adv), y_d).detach().to(dtype=torch.float32)

    eta = (x_adv - x0_d).detach()
    falsified = adv_margin <= float(delta)
    elapsed = time.perf_counter() - t0

    return AttackResult(
        best_margin=adv_margin,
        x_adv=x_adv,
        eta=eta,
        falsified=falsified,
        clean_margin=clean_margin,
        steps_executed=1,
        elapsed_sec=elapsed,
        metadata={
            "method": f"fgsm_{objective}",
            "delta": float(delta),
            "domain": [float(domain[0]), float(domain[1])],
        },
    )


def pgd_falsify(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    target_class: torch.Tensor | None,
    eps: float | Sequence[float] | torch.Tensor | None = None,
    x_L: torch.Tensor | None = None,
    x_U: torch.Tensor | None = None,
    delta: float = 0.0,
    spec_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    steps: int = 50,
    restarts: int = 10,
    alpha: float | Sequence[float] | torch.Tensor | None = None,
    decay: float = 0.99,
    domain: tuple[float, float] = (0.0, 1.0),
    early_stop: bool = True,
    use_hinge: bool = True,
    random_start: bool = True,
    include_x0_start: bool = True,
    seed: int | None = 0,
) -> AttackResult:
    """Multi-restart PGD minimization of the specification margin over [x_L, x_U]."""
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if restarts < 1:
        raise ValueError(f"restarts must be at least 1, got {restarts}")
    if delta < 0.0:
        raise ValueError(f"delta must be non-negative, got {delta}")
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"decay must lie in (0, 1], got {decay}")

    t0 = time.perf_counter()
    device = _infer_device(model, x0)
    x0_d = x0.detach().to(device=device, dtype=torch.float32)
    b, d = x0_d.shape
    lb, ub = resolve_box_bounds(x0_d, eps=eps, x_L=x_L, x_U=x_U, domain=domain)
    y_d = None if target_class is None else target_class.detach().to(device=device, dtype=torch.long).view(-1)
    if y_d is not None and y_d.shape[0] != b:
        raise ValueError(f"target_class length {y_d.shape[0]} does not match batch size {b}")

    margin_fn = _resolve_margin_fn(y_d, spec_fn)

    with torch.no_grad():
        clean_margin = margin_fn(model(x0_d), y_d).detach().to(dtype=torch.float32)

    lb_r = lb.repeat_interleave(restarts, dim=0)
    ub_r = ub.repeat_interleave(restarts, dim=0)
    x0_r = x0_d.repeat_interleave(restarts, dim=0)
    y_r = None if y_d is None else y_d.repeat_interleave(restarts, dim=0)

    if alpha is None:
        # half-width / 4 matches eps / 4 on interior symmetric boxes while scaling per coordinate
        alpha_vec = 0.125 * (ub_r - lb_r)
    else:
        alpha_base = _broadcast_feature_tensor(alpha, (b, d), device, "alpha")
        alpha_vec = alpha_base.repeat_interleave(restarts, dim=0)
        alpha_vec = torch.where(ub_r > lb_r, alpha_vec, torch.zeros_like(alpha_vec))

    if random_start:
        gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None
        # sample restart-major so first R1 restarts match across larger restart budgets
        u = torch.rand((restarts, b, d), generator=gen, device=device, dtype=torch.float32)
        u = u.transpose(0, 1).reshape(b * restarts, d)
        x_init = lb_r + u * (ub_r - lb_r)
        if include_x0_start:
            inside_mask = ((x0_d >= lb - 1e-6) & (x0_d <= ub + 1e-6)).all(dim=1)
            x0_clamped = torch.min(torch.max(x0_d, lb), ub)
            x_init[0::restarts] = torch.where(inside_mask.unsqueeze(1), x0_clamped, x_init[0::restarts])
    else:
        x_init = torch.min(torch.max(x0_r, lb_r), ub_r)

    x_adv = x_init.detach().clone().requires_grad_(True)
    best_margin = torch.full((b * restarts,), float("inf"), device=device, dtype=torch.float32)
    best_x = x_adv.detach().clone()

    steps_executed = 0
    broke_early = False
    delta_f = float(delta)

    for t in range(steps):
        margin = margin_fn(model(x_adv), y_r)
        m_det = margin.detach()
        better = m_det < best_margin
        best_margin = torch.where(better, m_det, best_margin)
        best_x[better] = x_adv.detach()[better]

        if early_stop and bool((best_margin.view(b, restarts).min(dim=1).values <= delta_f).all().item()):
            steps_executed = t
            broke_early = True
            break

        # Hinge clamp stops already-falsified restarts from dominating batch gradients
        loss = margin.clamp(min=delta_f - 1e-5).sum() if use_hinge else margin.sum()
        grad_x = torch.autograd.grad(loss, x_adv)[0]

        # step directly in x-space to prevent float cancellation drift
        x_adv = torch.min(torch.max(x_adv - alpha_vec * grad_x.sign(), lb_r), ub_r).detach().requires_grad_(True)
        alpha_vec = alpha_vec * float(decay)
        steps_executed = t + 1

    # Evaluate final post-step iterate when loop completes without early stop
    if not broke_early:
        with torch.no_grad():
            final_margin = margin_fn(model(x_adv.detach()), y_r).detach()
            better = final_margin < best_margin
            best_margin = torch.where(better, final_margin, best_margin)
            best_x[better] = x_adv.detach()[better]

    _, best_idx = best_margin.view(b, restarts).min(dim=1)
    bx = best_x.view(b, restarts, d)[torch.arange(b, device=device), best_idx]
    bx = torch.min(torch.max(bx, lb), ub).detach()

    with torch.no_grad():
        eval_margin = margin_fn(model(bx), y_d).detach().to(dtype=torch.float32)

    eta = (bx - x0_d).detach()
    falsified = eval_margin <= delta_f
    elapsed = time.perf_counter() - t0

    return AttackResult(
        best_margin=eval_margin,
        x_adv=bx,
        eta=eta,
        falsified=falsified,
        clean_margin=clean_margin,
        steps_executed=steps_executed,
        elapsed_sec=elapsed,
        metadata={
            "method": "pgd_falsify",
            "steps": int(steps),
            "restarts": int(restarts),
            "decay": float(decay),
            "early_stop": bool(early_stop),
            "use_hinge": bool(use_hinge),
            "random_start": bool(random_start),
            "include_x0_start": bool(include_x0_start),
            "delta": delta_f,
            "seed": seed,
        },
    )


def fgsm_attack_spec(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    spec: BoxSpecification,
    **kwargs: Any,
) -> AttackResult:
    """Run FGSM attack directly from a BoxSpecification instance."""
    return fgsm_attack(
        model=model,
        x0=spec.x0,
        target_class=spec.target_class,
        x_L=spec.x_L,
        x_U=spec.x_U,
        delta=spec.delta,
        **kwargs,
    )


def pgd_falsify_spec(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    spec: BoxSpecification,
    **kwargs: Any,
) -> AttackResult:
    """Run PGD falsification directly from a BoxSpecification instance."""
    return pgd_falsify(
        model=model,
        x0=spec.x0,
        target_class=spec.target_class,
        x_L=spec.x_L,
        x_U=spec.x_U,
        delta=spec.delta,
        **kwargs,
    )


def random_box_search(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    target_class: torch.Tensor | None,
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    delta: float = 0.0,
    num_samples: int = 500,
    spec_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    domain: tuple[float, float] = (0.0, 1.0),
    seed: int | None = 0,
) -> AttackResult:
    """Gradient-free uniform random sampling baseline inside [x_L, x_U]."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}")
    if delta < 0.0:
        raise ValueError(f"delta must be non-negative, got {delta}")

    t0 = time.perf_counter()
    device = _infer_device(model, x0)
    x0_d = x0.detach().to(device=device, dtype=torch.float32)
    b, d = x0_d.shape
    lb, ub = resolve_box_bounds(x0_d, x_L=x_L, x_U=x_U, domain=domain)
    y_d = None if target_class is None else target_class.detach().to(device=device, dtype=torch.long).view(-1)
    if y_d is not None and y_d.shape[0] != b:
        raise ValueError(f"target_class length {y_d.shape[0]} does not match batch size {b}")

    margin_fn = _resolve_margin_fn(y_d, spec_fn)

    with torch.no_grad():
        clean_margin = margin_fn(model(x0_d), y_d).detach().to(dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None
    u = torch.rand((b, num_samples, d), generator=gen, device=device, dtype=torch.float32)
    candidates = lb.unsqueeze(1) + u * (ub - lb).unsqueeze(1)

    inside_mask = ((x0_d >= lb - 1e-6) & (x0_d <= ub + 1e-6)).all(dim=1)
    x0_clamped = torch.min(torch.max(x0_d, lb), ub)
    candidates[:, 0, :] = torch.where(inside_mask.unsqueeze(1), x0_clamped, candidates[:, 0, :])

    best_margin = torch.full((b,), float("inf"), device=device, dtype=torch.float32)
    best_x = candidates[:, 0, :].clone()

    chunk_size = 100
    with torch.no_grad():
        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            k = end - start
            c_chunk = candidates[:, start:end, :].reshape(b * k, d)
            y_chunk = None if y_d is None else y_d.repeat_interleave(k, dim=0)
            m_chunk = margin_fn(model(c_chunk), y_chunk).view(b, k)
            m_min, idx_min = m_chunk.min(dim=1)
            x_min = candidates[torch.arange(b, device=device), start + idx_min, :]
            better = m_min < best_margin
            best_margin = torch.where(better, m_min, best_margin)
            best_x = torch.where(better.unsqueeze(1), x_min, best_x)

        bx = torch.min(torch.max(best_x, lb), ub).detach()
        eval_margin = margin_fn(model(bx), y_d).detach().to(dtype=torch.float32)

    eta = (bx - x0_d).detach()
    falsified = eval_margin <= float(delta)
    elapsed = time.perf_counter() - t0

    return AttackResult(
        best_margin=eval_margin,
        x_adv=bx,
        eta=eta,
        falsified=falsified,
        clean_margin=clean_margin,
        steps_executed=1,
        elapsed_sec=elapsed,
        metadata={
            "method": "random_box_search",
            "num_samples": int(num_samples),
            "delta": float(delta),
            "seed": seed,
        },
    )


def verify_attack_result(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    result: AttackResult,
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    target_class: torch.Tensor | None,
    delta: float = 0.0,
    domain: tuple[float, float] = (0.0, 1.0),
    spec_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    frozen_indices: Sequence[int] | None = None,
    x0_ref: torch.Tensor | None = None,
    atol: float = 1e-5,
) -> dict[str, float]:
    """Independently check box containment, frozen coordinates and forward-pass margin."""
    device = _infer_device(model, result.x_adv)
    x_adv = result.x_adv.detach().to(device=device, dtype=torch.float32)
    lb = x_L.detach().to(device=device, dtype=torch.float32)
    ub = x_U.detach().to(device=device, dtype=torch.float32)

    assert bool(torch.isfinite(x_adv).all().item()), "x_adv contains non-finite values"

    box_viol_lo = (lb - x_adv).clamp(min=0.0)
    box_viol_hi = (x_adv - ub).clamp(min=0.0)
    max_box_violation = float(torch.maximum(box_viol_lo, box_viol_hi).max().item())
    assert max_box_violation <= 1e-6, f"x_adv leaves [x_L, x_U] box: max_viol={max_box_violation:.3e}"

    dom_viol_lo = (float(domain[0]) - x_adv).clamp(min=0.0)
    dom_viol_hi = (x_adv - float(domain[1])).clamp(min=0.0)
    max_domain_violation = float(torch.maximum(dom_viol_lo, dom_viol_hi).max().item())
    assert max_domain_violation <= 1e-6, f"x_adv leaves domain {domain}: max_viol={max_domain_violation:.3e}"

    max_frozen_violation = 0.0
    if frozen_indices is not None and len(frozen_indices) > 0 and x0_ref is not None:
        x0_d = x0_ref.detach().to(device=device, dtype=torch.float32)
        idx_list = [int(i) for i in frozen_indices]
        max_frozen_violation = float(torch.max(torch.abs(x_adv[:, idx_list] - x0_d[:, idx_list])).item())
        assert max_frozen_violation <= 1e-7, (
            f"Frozen coordinates modified: max_diff={max_frozen_violation:.3e}"
        )

    y_d = None if target_class is None else target_class.detach().to(device=device, dtype=torch.long).view(-1)
    margin_fn = _resolve_margin_fn(y_d, spec_fn)

    with torch.no_grad():
        recomputed = margin_fn(model(x_adv), y_d).detach().to(dtype=torch.float32)

    recorded = result.best_margin.detach().to(device=device, dtype=torch.float32)
    max_margin_diff = float(torch.max(torch.abs(recomputed - recorded)).item())
    assert max_margin_diff <= atol, f"Margin mismatch vs forward pass: max_diff={max_margin_diff:.3e}"

    expected_falsified = recomputed <= float(delta)
    assert torch.equal(result.falsified.to(device=device), expected_falsified), (
        "falsified flags do not match recomputed margin <= delta"
    )

    return {
        "max_box_violation": max_box_violation,
        "max_domain_violation": max_domain_violation,
        "max_frozen_violation": max_frozen_violation,
        "max_margin_diff": max_margin_diff,
    }


@dataclass
class FirstFalsifyingResult:
    """Smallest falsifying budget and corresponding counterexample per input across a grid."""

    first_budget: torch.Tensor
    first_x_adv: torch.Tensor
    first_eta: torch.Tensor
    first_margin: torch.Tensor
    clean_margin: torch.Tensor
    budgets: list[float]
    margins_by_budget: torch.Tensor
    falsified_by_budget: torch.Tensor
    elapsed_sec: float


def first_falsifying_eps(
    model: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    specs: Sequence[tuple[float, BoxSpecification]] | None = None,
    *,
    x0: torch.Tensor | None = None,
    target_class: torch.Tensor | None = None,
    eps_grid: Sequence[float] | None = None,
    delta: float = 0.0,
    domain: tuple[float, float] = (0.0, 1.0),
    steps: int = 50,
    restarts: int = 50,
    use_hinge: bool = True,
    early_stop: bool = True,
    seed: int | None = 0,
    verify_each_step: bool = True,
    frozen_indices: Sequence[int] | None = None,
) -> FirstFalsifyingResult:
    """Find the smallest grid budget at which PGD falsifies each instance."""
    t0 = time.perf_counter()

    if specs is not None:
        resolved_specs = [(float(b_val), sp) for b_val, sp in specs]
    else:
        if x0 is None or target_class is None or eps_grid is None:
            raise ValueError("Provide either specs or all of (x0, target_class, eps_grid)")
        resolved_specs = [
            (
                float(eps_val),
                build_p1_local_robustness(
                    x0,
                    target_class,
                    eps=float(eps_val),
                    delta=delta,
                    domain_min=domain[0],
                    domain_max=domain[1],
                ),
            )
            for eps_val in eps_grid
        ]

    if len(resolved_specs) == 0:
        raise ValueError("Budget grid must contain at least one element")

    budgets = [b_val for b_val, _ in resolved_specs]
    for k in range(len(budgets) - 1):
        if budgets[k + 1] <= budgets[k]:
            raise ValueError(f"Budget grid must be strictly increasing, got {budgets}")

    ref_spec = resolved_specs[0][1]
    batch_size = ref_spec.x0.shape[0]
    x0_ref = ref_spec.x0.detach().cpu().clone()
    device = _infer_device(model, ref_spec.x0)

    with torch.no_grad():
        clean_logits = model(ref_spec.x0.to(device=device, dtype=torch.float32))
        clean_margin = spec_class_margin(clean_logits, ref_spec.target_class.to(device=device)).detach().cpu()

    first_budget = torch.full((batch_size,), float("inf"), dtype=torch.float32)
    first_x_adv = x0_ref.clone()
    first_margin = torch.full((batch_size,), float("inf"), dtype=torch.float32)

    margins_rows: list[torch.Tensor] = []
    falsified_rows: list[torch.Tensor] = []

    for b_val, spec in resolved_specs:
        res = pgd_falsify_spec(
            model,
            spec,
            steps=steps,
            restarts=restarts,
            domain=domain,
            early_stop=early_stop,
            use_hinge=use_hinge,
            seed=seed,
        )
        if verify_each_step:
            verify_attack_result(
                model,
                res,
                spec.x_L,
                spec.x_U,
                spec.target_class,
                delta=spec.delta,
                domain=domain,
                frozen_indices=frozen_indices,
                x0_ref=spec.x0,
            )

        fals_cpu = res.falsified.detach().cpu()
        margins_cpu = res.best_margin.detach().cpu()
        x_adv_cpu = res.x_adv.detach().cpu()

        newly = fals_cpu & torch.isinf(first_budget)
        first_budget[newly] = float(b_val)
        first_x_adv[newly] = x_adv_cpu[newly]
        first_margin[newly] = margins_cpu[newly]

        margins_rows.append(margins_cpu)
        falsified_rows.append(fals_cpu)

    margins_by_budget = torch.stack(margins_rows, dim=0)
    falsified_by_budget = torch.stack(falsified_rows, dim=0)

    never_mask = torch.isinf(first_budget)
    if bool(never_mask.any().item()):
        first_margin[never_mask] = clean_margin[never_mask]

    first_eta = (first_x_adv - x0_ref).detach()
    elapsed = time.perf_counter() - t0

    return FirstFalsifyingResult(
        first_budget=first_budget,
        first_x_adv=first_x_adv,
        first_eta=first_eta,
        first_margin=first_margin,
        clean_margin=clean_margin,
        budgets=budgets,
        margins_by_budget=margins_by_budget,
        falsified_by_budget=falsified_by_budget,
        elapsed_sec=elapsed,
    )
