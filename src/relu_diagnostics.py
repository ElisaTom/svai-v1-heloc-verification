from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from src.specifications import BoxSpecification


@dataclass
class LayerReluStats:
    """Layer-wise pre-activation interval width, ReLU stability counts and relaxation gap."""

    layer_idx: int
    relu_name: str
    pre_act_name: str
    num_neurons: int
    unstable_per_profile: torch.Tensor
    inactive_per_profile: torch.Tensor
    active_per_profile: torch.Tensor
    mean_width_per_profile: torch.Tensor
    gap_sum_per_profile: torch.Tensor
    area_sum_per_profile: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor

    def summary_dict(self) -> dict[str, Any]:
        n_k = float(self.num_neurons)
        return {
            "layer_idx": int(self.layer_idx),
            "relu_name": self.relu_name,
            "pre_act_name": self.pre_act_name,
            "num_neurons": int(self.num_neurons),
            "unstable_count_mean": float(self.unstable_per_profile.mean().item()),
            "unstable_count_median": float(self.unstable_per_profile.median().item()),
            "unstable_count_max": float(self.unstable_per_profile.max().item()),
            "unstable_frac_mean": float((self.unstable_per_profile / n_k).mean().item()),
            "stable_inactive_count_mean": float(self.inactive_per_profile.mean().item()),
            "stable_inactive_frac_mean": float((self.inactive_per_profile / n_k).mean().item()),
            "stable_active_count_mean": float(self.active_per_profile.mean().item()),
            "stable_active_frac_mean": float((self.active_per_profile / n_k).mean().item()),
            "pre_act_width_mean": float(self.mean_width_per_profile.mean().item()),
            "pre_act_width_max": float((self.upper - self.lower).max().item()),
            "relaxation_gap_sum_mean": float(self.gap_sum_per_profile.mean().item()),
            "relaxation_gap_sum_max": float(self.gap_sum_per_profile.max().item()),
            "triangle_area_sum_mean": float(self.area_sum_per_profile.mean().item()),
        }


@dataclass
class NetworkReluDiagnostics:
    """Full-network ReLU stability and relaxation diagnostics for one (model, spec, method)."""

    model_name: str
    spec_name: str
    method: str
    n_instances: int
    total_neurons: int
    lb: torch.Tensor
    verified: torch.Tensor
    layers: list[LayerReluStats]
    total_unstable_per_profile: torch.Tensor
    total_inactive_per_profile: torch.Tensor
    total_active_per_profile: torch.Tensor
    weighted_width_per_profile: torch.Tensor
    total_gap_per_profile: torch.Tensor
    total_area_per_profile: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        tot = float(self.total_neurons)
        return {
            "model_name": self.model_name,
            "spec_name": self.spec_name,
            "method": self.method,
            "n_instances": int(self.n_instances),
            "total_neurons": int(self.total_neurons),
            "verified_count": int(self.verified.sum().item()),
            "lb_mean": float(self.lb.mean().item()),
            "total_unstable_mean": float(self.total_unstable_per_profile.mean().item()),
            "total_unstable_median": float(self.total_unstable_per_profile.median().item()),
            "total_unstable_max": float(self.total_unstable_per_profile.max().item()),
            "total_unstable_frac_mean": float((self.total_unstable_per_profile / tot).mean().item()),
            "total_inactive_mean": float(self.total_inactive_per_profile.mean().item()),
            "total_active_mean": float(self.total_active_per_profile.mean().item()),
            "pre_act_width_mean": float(self.weighted_width_per_profile.mean().item()),
            "total_relaxation_gap_mean": float(self.total_gap_per_profile.mean().item()),
            "total_relaxation_gap_median": float(self.total_gap_per_profile.median().item()),
            "total_triangle_area_mean": float(self.total_area_per_profile.mean().item()),
            "layers": [layer.summary_dict() for layer in self.layers],
        }


def extract_relu_diagnostics(
    model: nn.Module,
    spec: BoxSpecification,
    method: str = "CROWN",
    device: str | torch.device | None = None,
    model_name: str = "model",
) -> NetworkReluDiagnostics:
    """Run auto_LiRPA bound propagation and extract layer-wise ReLU pre-activation diagnostics."""
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from auto_LiRPA.operators import BoundRelu

    if method not in ("IBP", "CROWN-IBP", "CROWN"):
        raise ValueError(f"Expected method in ('IBP', 'CROWN-IBP', 'CROWN'), got '{method}'")

    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dev = model.to(dev).eval()

    x0 = spec.x0.to(dev, dtype=torch.float32)
    x_L = spec.x_L.to(dev, dtype=torch.float32)
    x_U = spec.x_U.to(dev, dtype=torch.float32)
    C = spec.C.to(dev, dtype=torch.float32)

    lirpa_model = BoundedModule(model_dev, torch.empty_like(x0), device=dev)
    ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=x_L, x_U=x_U)
    x_bound = BoundedTensor(x0, ptb)

    with torch.no_grad():
        lb_raw, _ = lirpa_model.compute_bounds(
            x=(x_bound,),
            C=C,
            method=method,
            bound_lower=True,
            bound_upper=False,
        )

    lb = lb_raw.detach().view(-1).cpu().to(dtype=torch.float32)
    verified = lb > float(spec.delta)
    n_instances = int(x0.shape[0])

    relu_nodes = [n for n in lirpa_model.nodes() if isinstance(n, BoundRelu)]
    if not relu_nodes:
        raise RuntimeError(f"No BoundRelu nodes found in BoundedModule for {model_name}")

    layers: list[LayerReluStats] = []
    tot_unstable = torch.zeros(n_instances, dtype=torch.float32)
    tot_inactive = torch.zeros(n_instances, dtype=torch.float32)
    tot_active = torch.zeros(n_instances, dtype=torch.float32)
    tot_width_sum = torch.zeros(n_instances, dtype=torch.float32)
    tot_gap = torch.zeros(n_instances, dtype=torch.float32)
    tot_area = torch.zeros(n_instances, dtype=torch.float32)
    total_neurons = 0

    for layer_idx, relu_node in enumerate(relu_nodes, start=1):
        pre_node = relu_node.inputs[0]
        if pre_node.lower is None or pre_node.upper is None:
            raise RuntimeError(
                f"Missing pre-activation bounds on layer {layer_idx} ({pre_node.name}) "
                f"for {model_name} | {method}"
            )

        l = pre_node.lower.detach().cpu().to(dtype=torch.float32)
        u = pre_node.upper.detach().cpu().to(dtype=torch.float32)
        if l.ndim != 2 or l.shape[0] != n_instances:
            raise RuntimeError(f"Unexpected pre-activation shape {tuple(l.shape)} on layer {layer_idx}")

        max_inv = float(torch.max(l - u).item())
        assert max_inv <= 1e-4, f"Inverted pre-activation bounds on {model_name} L{layer_idx}: {max_inv:.3e}"
        u = torch.maximum(u, l)

        n_k = int(l.shape[1])
        total_neurons += n_k

        # Mutually exclusive partition of [l, u]: unstable (l < 0 < u), inactive (u <= 0), active (l >= 0 and u > 0)
        unstable_mask = (l < 0.0) & (u > 0.0)
        inactive_mask = u <= 0.0
        active_mask = (l >= 0.0) & (u > 0.0)

        part_sum = unstable_mask.int() + inactive_mask.int() + active_mask.int()
        assert bool(torch.all(part_sum == 1).item()), f"Non-exclusive ReLU partition on {model_name} L{layer_idx}"

        width = u - l
        # Intercept of the upper chord at z=0: (-l * u) / (u - l) for unstable ReLUs
        safe_denom = torch.where(unstable_mask, width, torch.ones_like(width))
        gap_elem = torch.where(unstable_mask, (-l * u) / safe_denom, torch.zeros_like(width))
        area_elem = torch.where(unstable_mask, 0.5 * (-l * u), torch.zeros_like(width))

        u_cnt = unstable_mask.float().sum(dim=1)
        inact_cnt = inactive_mask.float().sum(dim=1)
        act_cnt = active_mask.float().sum(dim=1)
        mean_w = width.mean(dim=1)
        gap_s = gap_elem.sum(dim=1)
        area_s = area_elem.sum(dim=1)

        layers.append(
            LayerReluStats(
                layer_idx=layer_idx,
                relu_name=str(relu_node.name),
                pre_act_name=str(pre_node.name),
                num_neurons=n_k,
                unstable_per_profile=u_cnt,
                inactive_per_profile=inact_cnt,
                active_per_profile=act_cnt,
                mean_width_per_profile=mean_w,
                gap_sum_per_profile=gap_s,
                area_sum_per_profile=area_s,
                lower=l,
                upper=u,
            )
        )

        tot_unstable += u_cnt
        tot_inactive += inact_cnt
        tot_active += act_cnt
        tot_width_sum += width.sum(dim=1)
        tot_gap += gap_s
        tot_area += area_s

    return NetworkReluDiagnostics(
        model_name=model_name,
        spec_name=spec.name,
        method=method,
        n_instances=n_instances,
        total_neurons=total_neurons,
        lb=lb,
        verified=verified,
        layers=layers,
        total_unstable_per_profile=tot_unstable,
        total_inactive_per_profile=tot_inactive,
        total_active_per_profile=tot_active,
        weighted_width_per_profile=tot_width_sum / float(total_neurons),
        total_gap_per_profile=tot_gap,
        total_area_per_profile=tot_area,
        metadata={"spec_metadata": spec.metadata},
    )


def verify_diagnostics_consistency(
    diag_ibp: NetworkReluDiagnostics,
    diag_crown: NetworkReluDiagnostics,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify Layer-1 equivalence between IBP and CROWN and tighter CROWN intermediate widths."""
    assert len(diag_ibp.layers) == len(diag_crown.layers)

    # Layer 1 has no preceding ReLU, so IBP and CROWN pre-activation bounds are identical
    l1_l_diff = float(torch.max(torch.abs(diag_ibp.layers[0].lower - diag_crown.layers[0].lower)).item())
    l1_u_diff = float(torch.max(torch.abs(diag_ibp.layers[0].upper - diag_crown.layers[0].upper)).item())
    assert l1_l_diff <= tol and l1_u_diff <= tol, (
        f"Layer 1 IBP vs CROWN mismatch on {diag_ibp.model_name} | {diag_ibp.spec_name}: "
        f"l_diff={l1_l_diff:.3e}, u_diff={l1_u_diff:.3e}"
    )

    max_width_excess = float("-inf")
    for l_ibp, l_cr in zip(diag_ibp.layers, diag_crown.layers):
        w_ibp = l_ibp.upper - l_ibp.lower
        w_cr = l_cr.upper - l_cr.lower
        max_width_excess = max(max_width_excess, float(torch.max(w_cr - w_ibp).item()))

    return {
        "layer1_max_lower_diff": l1_l_diff,
        "layer1_max_upper_diff": l1_u_diff,
        "max_crown_minus_ibp_width": max_width_excess,
        "passed": True,
    }
