from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models import classification_margin
from src.specifications import BoxSpecification, INPUT_DIM


@dataclass
class CounterexampleVerification:
    """Independent PyTorch forward-pass check on a verifier counterexample."""

    valid: bool
    inside_box: bool
    inside_unit_domain: bool
    violates_spec: bool
    max_box_violation: float
    max_domain_violation: float
    margin: float
    x_cex: list[float] = field(default_factory=list)
    onnx_margin: float | None = None
    onnx_violates_spec: bool | None = None
    onnx_max_logit_diff: float | None = None


@dataclass
class AbCrownInstanceResult:
    """Complete verification outcome for one instance (either via cascade or BaB)."""

    instance_id: int
    model_name: str
    spec_name: str
    split_mode: str
    stage: str
    status: str
    raw_status: str
    elapsed_sec: float
    visited_domains: int
    bab_min_lb: float | None
    pgd_margin: float | None = None
    alpha_lb: float | None = None
    cex_check: CounterexampleVerification | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": int(self.instance_id),
            "model_name": self.model_name,
            "spec_name": self.spec_name,
            "split_mode": self.split_mode,
            "stage": self.stage,
            "status": self.status,
            "raw_status": self.raw_status,
            "elapsed_sec": float(self.elapsed_sec),
            "visited_domains": int(self.visited_domains),
            "bab_min_lb": self.bab_min_lb,
            "pgd_margin": self.pgd_margin,
            "alpha_lb": self.alpha_lb,
            "cex_valid": self.cex_check.valid if self.cex_check is not None else None,
            "cex_margin": self.cex_check.margin if self.cex_check is not None else None,
            "cex_max_box_violation": self.cex_check.max_box_violation if self.cex_check is not None else None,
            "cex_onnx_margin": self.cex_check.onnx_margin if self.cex_check is not None else None,
            "cex_onnx_max_logit_diff": self.cex_check.onnx_max_logit_diff if self.cex_check is not None else None,
            "metadata": _sanitize_json(self.metadata),
        }


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors and numpy scalars into plain JSON-serializable values."""
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    return obj


def parse_cex_file(cex_path: str | Path, input_dim: int = INPUT_DIM) -> torch.Tensor | None:
    """Parse an alpha-beta-CROWN VNN-LIB counterexample file into a 1D tensor."""
    p = Path(cex_path)
    if not p.exists() or p.stat().st_size == 0:
        return None
    text = p.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"\(\s*X_(\d+)\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\)", text)
    if not matches:
        return None
    vals = torch.full((input_dim,), float("nan"), dtype=torch.float32)
    for idx_s, val_s in matches:
        idx = int(idx_s)
        if 0 <= idx < input_dim:
            vals[idx] = float(val_s)
    if bool(torch.isnan(vals).any().item()):
        return None
    return vals


def verify_counterexample_pytorch(
    model: nn.Module,
    x_cex: torch.Tensor,
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    target_class: int,
    delta: float = 0.0,
    box_tol: float = 1e-6,
    margin_tol: float = 0.0,
    onnx_path: str | Path | None = None,
    onnx_atol: float = 1e-5,
) -> CounterexampleVerification:
    """Independently check box containment, margin violation and optional ONNX parity."""
    x_vec = x_cex.detach().cpu().view(-1).to(dtype=torch.float32)
    lb = x_L.detach().cpu().view(-1).to(dtype=torch.float32)
    ub = x_U.detach().cpu().view(-1).to(dtype=torch.float32)

    is_finite = bool(torch.isfinite(x_vec).all().item())
    box_lo_viol = float(torch.clamp(lb - x_vec, min=0.0).max().item())
    box_hi_viol = float(torch.clamp(x_vec - ub, min=0.0).max().item())
    max_box_viol = max(box_lo_viol, box_hi_viol)

    dom_lo_viol = float(torch.clamp(0.0 - x_vec, min=0.0).max().item())
    dom_hi_viol = float(torch.clamp(x_vec - 1.0, min=0.0).max().item())
    max_dom_viol = max(dom_lo_viol, dom_hi_viol)

    inside_box = is_finite and (max_box_viol <= float(box_tol))
    inside_dom = is_finite and (max_dom_viol <= float(box_tol))

    # Evaluate on the model's current device without mutating model placement
    model_dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(x_vec.unsqueeze(0).to(model_dev))
        c_t = torch.tensor([int(target_class)], dtype=torch.long, device=model_dev)
        margin = float(classification_margin(logits, c_t).item())

    violates_spec = is_finite and (margin <= float(delta) + float(margin_tol))

    onnx_margin: float | None = None
    onnx_violates_spec: bool | None = None
    onnx_max_logit_diff: float | None = None
    onnx_ok = True

    if onnx_path is not None and is_finite:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: x_vec.unsqueeze(0).numpy().astype(np.float32)})
        onnx_logits = np.asarray(out[0], dtype=np.float32).reshape(-1)
        pt_logits = logits[0].detach().cpu().numpy().astype(np.float32)
        onnx_max_logit_diff = float(np.max(np.abs(onnx_logits - pt_logits)))
        c = int(target_class)
        onnx_margin = float(onnx_logits[c] - onnx_logits[1 - c])
        onnx_violates_spec = onnx_margin <= float(delta) + float(margin_tol)
        onnx_ok = bool(onnx_violates_spec) and (onnx_max_logit_diff <= float(onnx_atol))

    valid = inside_box and inside_dom and violates_spec and onnx_ok

    return CounterexampleVerification(
        valid=valid,
        inside_box=inside_box,
        inside_unit_domain=inside_dom,
        violates_spec=violates_spec,
        max_box_violation=max_box_viol,
        max_domain_violation=max_dom_viol,
        margin=margin,
        x_cex=[float(v) for v in x_vec.tolist()],
        onnx_margin=onnx_margin,
        onnx_violates_spec=onnx_violates_spec,
        onnx_max_logit_diff=onnx_max_logit_diff,
    )


def _extract_cex_tensor(
    solve_res: Any,
    cex_file: Path | None,
    input_dim: int = INPUT_DIM,
) -> tuple[torch.Tensor | None, str | None]:
    """Extract a counterexample tensor and its source from saved cex file, stats or reference dict."""
    if cex_file is not None:
        parsed = parse_cex_file(cex_file, input_dim=input_dim)
        if parsed is not None:
            return parsed, "cex_file"

    stats = getattr(solve_res, "stats", None) or {}
    atk_ex = stats.get("attack_examples")
    if torch.is_tensor(atk_ex) and atk_ex.numel() >= input_dim:
        return atk_ex.detach().cpu().reshape(-1, input_dim)[0].to(dtype=torch.float32), "stats.attack_examples"

    ref = getattr(solve_res, "reference", None) or {}
    for key in ("adv_example", "cex", "counterexample", "attack_examples"):
        val = ref.get(key)
        if torch.is_tensor(val) and val.numel() >= input_dim:
            return val.detach().cpu().reshape(-1, input_dim)[0].to(dtype=torch.float32), f"reference.{key}"

    return None, None


def _parse_bab_stats(solve_res: Any) -> tuple[int, float | None, str]:
    """Extract visited domains, best lower bound and fine-grained status from SolveResult."""
    stats = getattr(solve_res, "stats", None) or {}
    bab_ret = stats.get("bab") or []
    visited = 0
    min_lb: float | None = None

    if isinstance(bab_ret, list) and len(bab_ret) > 0:
        # bab_ret entries are tuples/lists such as [idx, l, nodes, time, ...]
        for entry in bab_ret:
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                try:
                    if entry[1] is not None:
                        val_lb = float(entry[1])
                        min_lb = val_lb if min_lb is None else min(min_lb, val_lb)
                except (TypeError, ValueError):
                    pass
                try:
                    if entry[2] is not None:
                        visited += int(entry[2])
                except (TypeError, ValueError):
                    pass

    # Distinguish BaB split verification (visited > 0) from root-level closure (visited == 0)
    norm_status = str(getattr(solve_res, "status", "unknown"))
    if norm_status == "verified":
        fine_status = "safe" if visited > 0 else "safe-incomplete-root"
    elif norm_status == "falsified":
        fine_status = "unsafe-bab" if visited > 0 else "unsafe-pgd"
    else:
        fine_status = "unknown"

    return visited, min_lb, fine_status


def build_abcrown_config(
    device: str = "cuda",
    split_mode: str = "relu_split",
    timeout: float = 60.0,
    pgd_order: str = "before",
    cex_path: str | Path | None = None,
    seed: int = 0,
) -> Any:
    """Build an ABCrownSolver ConfigBuilder for ReLU splitting or input splitting."""
    from abcrown import ConfigBuilder

    if split_mode not in ("relu_split", "input_split"):
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected 'relu_split' or 'input_split'")

    cfg = (
        ConfigBuilder.from_defaults()
        .set("general/device", str(device))
        .set("general/seed", int(seed))
        .set("general/complete_verifier", "bab")
        .set("bab/timeout", float(timeout))
        .set("attack/pgd_order", str(pgd_order))
    )

    if cex_path is not None:
        cfg = cfg.set("general/save_adv_example", True).set("attack/cex_path", str(cex_path))

    if split_mode == "input_split":
        cfg = cfg.set("bab/branching/input_split/enable", True).set("bab/branching/method", "sb")
    else:
        cfg = cfg.set("bab/branching/input_split/enable", False).set("bab/branching/method", "kfsb")

    return cfg


def verify_single_instance_abcrown(
    model: nn.Module,
    x_L: torch.Tensor,
    x_U: torch.Tensor,
    target_class: int,
    delta: float = 0.0,
    split_mode: str = "relu_split",
    timeout: float = 60.0,
    device: str = "cuda",
    pgd_order: str = "before",
    model_name: str = "model",
    spec_name: str = "spec",
    instance_id: int = 0,
    pgd_margin: float | None = None,
    alpha_lb: float | None = None,
    seed: int = 0,
    onnx_path: str | Path | None = None,
) -> AbCrownInstanceResult:
    """Run ABCrownSolver on a single box instance and independently verify any counterexample."""
    from abcrown import ABCrownSolver, IOConstraints, input_vars, output_vars

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model_dev = model.to(dev).eval()

    lb_vec = x_L.detach().view(-1).to(dev, dtype=torch.float32)
    ub_vec = x_U.detach().view(-1).to(dev, dtype=torch.float32)
    c = int(target_class)
    rival = 1 - c

    x, y = input_vars(INPUT_DIM), output_vars(2)
    box = (x >= lb_vec) & (x <= ub_vec)
    out_cond = (y[c] - y[rival]) > float(delta)

    fd, tmp_cex_str = tempfile.mkstemp(prefix="svai_cex_", suffix=".txt")
    os.close(fd)
    tmp_cex = Path(tmp_cex_str)

    try:
        cfg = build_abcrown_config(
            device=str(dev),
            split_mode=split_mode,
            timeout=timeout,
            pgd_order=pgd_order,
            cex_path=tmp_cex,
            seed=seed,
        )
        solver = ABCrownSolver(model_dev, x, y, config=cfg)
        constraints = IOConstraints(
            input_vars=x,
            output_vars=y,
            input_constraint=box,
            output_constraint=out_cond,
        )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        res = solver.verify(constraints=constraints)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

        visited, min_lb, fine_status = _parse_bab_stats(res)
        cex_check: CounterexampleVerification | None = None
        cex_source: str | None = None

        if res.status == "falsified":
            x_cex, cex_source = _extract_cex_tensor(res, tmp_cex, input_dim=INPUT_DIM)
            assert x_cex is not None, (
                f"ABCrownSolver reported falsified on {model_name} | {spec_name}[{instance_id}] "
                f"but no counterexample tensor could be extracted"
            )
            cex_check = verify_counterexample_pytorch(
                model=model_dev,
                x_cex=x_cex,
                x_L=lb_vec,
                x_U=ub_vec,
                target_class=c,
                delta=delta,
                onnx_path=onnx_path,
            )
            assert cex_check.valid, (
                f"Counterexample failed independent check on {model_name} | {spec_name}[{instance_id}]: "
                f"inside_box={cex_check.inside_box} (viol={cex_check.max_box_violation:.3e}), "
                f"margin={cex_check.margin:+.6f} vs delta={delta}, "
                f"onnx_margin={cex_check.onnx_margin}, onnx_violates={cex_check.onnx_violates_spec}"
            )

        inst_metadata: dict[str, Any] = {"bab_raw": res.stats.get("bab")}
        if cex_source is not None:
            inst_metadata["cex_source"] = cex_source

        return AbCrownInstanceResult(
            instance_id=instance_id,
            model_name=model_name,
            spec_name=spec_name,
            split_mode=split_mode,
            stage="bab",
            status=fine_status,
            raw_status=str(res.status),
            elapsed_sec=float(elapsed),
            visited_domains=visited,
            bab_min_lb=min_lb,
            pgd_margin=pgd_margin,
            alpha_lb=alpha_lb,
            cex_check=cex_check,
            metadata=inst_metadata,
        )
    finally:
        if tmp_cex.exists():
            try:
                tmp_cex.unlink()
            except OSError:
                pass


def run_cascade_verification(
    model: nn.Module,
    spec: BoxSpecification,
    pgd_margins: torch.Tensor,
    pgd_falsified: torch.Tensor,
    alpha_lb: torch.Tensor,
    alpha_verified: torch.Tensor,
    split_mode: str = "relu_split",
    timeout: float = 60.0,
    device: str = "cuda",
    pgd_order: str = "before",
    model_name: str = "model",
    seed: int = 0,
    onnx_path: str | Path | None = None,
) -> tuple[list[AbCrownInstanceResult], dict[str, Any]]:
    """Apply cascade filter (PGD -> alpha-CROWN -> alpha,beta-CROWN BaB) across a BoxSpecification."""
    n = int(spec.x0.shape[0])
    pgd_m = pgd_margins.detach().cpu().view(-1)
    pgd_f = pgd_falsified.detach().cpu().bool().view(-1)
    a_lb = alpha_lb.detach().cpu().view(-1)
    a_ver = alpha_verified.detach().cpu().bool().view(-1)

    assert int((pgd_f & a_ver).sum().item()) == 0, "Cascade input soundness violation: PGD & alpha-CROWN overlap"

    results: list[AbCrownInstanceResult] = []
    bab_times: list[float] = []
    bab_domains: list[int] = []
    bab_called = 0

    for i in range(n):
        # Stage 1: skip BaB when Phase 4.1 PGD already falsified the instance
        if bool(pgd_f[i].item()):
            results.append(
                AbCrownInstanceResult(
                    instance_id=i,
                    model_name=model_name,
                    spec_name=spec.name,
                    split_mode=split_mode,
                    stage="pgd_cascade",
                    status="unsafe-pgd",
                    raw_status="falsified",
                    elapsed_sec=0.0,
                    visited_domains=0,
                    bab_min_lb=None,
                    pgd_margin=float(pgd_m[i].item()),
                    alpha_lb=float(a_lb[i].item()),
                )
            )
        # Stage 2: skip BaB when Phase 4.1 alpha-CROWN already proved margin > delta
        elif bool(a_ver[i].item()):
            results.append(
                AbCrownInstanceResult(
                    instance_id=i,
                    model_name=model_name,
                    spec_name=spec.name,
                    split_mode=split_mode,
                    stage="alpha_crown_cascade",
                    status="safe-incomplete",
                    raw_status="verified",
                    elapsed_sec=0.0,
                    visited_domains=0,
                    bab_min_lb=float(a_lb[i].item()),
                    pgd_margin=float(pgd_m[i].item()),
                    alpha_lb=float(a_lb[i].item()),
                )
            )
        # Stage 3: invoke complete BaB only on unresolved unknown cases
        else:
            bab_called += 1
            inst_res = verify_single_instance_abcrown(
                model=model,
                x_L=spec.x_L[i],
                x_U=spec.x_U[i],
                target_class=int(spec.target_class[i].item()),
                delta=float(spec.delta),
                split_mode=split_mode,
                timeout=timeout,
                device=device,
                pgd_order=pgd_order,
                model_name=model_name,
                spec_name=spec.name,
                instance_id=i,
                pgd_margin=float(pgd_m[i].item()),
                alpha_lb=float(a_lb[i].item()),
                seed=seed,
                onnx_path=onnx_path,
            )
            results.append(inst_res)
            bab_times.append(inst_res.elapsed_sec)
            bab_domains.append(inst_res.visited_domains)

    counts = {
        "safe-incomplete": sum(1 for r in results if r.status == "safe-incomplete"),
        "safe-incomplete-root": sum(1 for r in results if r.status == "safe-incomplete-root"),
        "safe": sum(1 for r in results if r.status == "safe"),
        "unsafe-pgd": sum(1 for r in results if r.status == "unsafe-pgd"),
        "unsafe-bab": sum(1 for r in results if r.status == "unsafe-bab"),
        "unknown": sum(1 for r in results if r.status == "unknown"),
    }
    bab_split_domains = [d for d in bab_domains if d > 0]
    summary = {
        "model_name": model_name,
        "spec_name": spec.name,
        "split_mode": split_mode,
        "total": n,
        "bab_called": bab_called,
        "counts": counts,
        "verified_total": counts["safe-incomplete"] + counts["safe-incomplete-root"] + counts["safe"],
        "falsified_total": counts["unsafe-pgd"] + counts["unsafe-bab"],
        "unknown_total": counts["unknown"],
        "bab_resolved": sum(1 for r in results if r.stage == "bab" and r.status != "unknown"),
        "bab_total_time_sec": float(sum(bab_times)),
        "bab_mean_time_sec": float(sum(bab_times) / len(bab_times)) if bab_times else 0.0,
        "bab_mean_domains": float(sum(bab_split_domains) / len(bab_split_domains)) if bab_split_domains else 0.0,
        "bab_max_domains": int(max(bab_split_domains)) if bab_split_domains else 0,
    }
    return results, summary
