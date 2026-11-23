from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models import classification_margin


@dataclass
class BenchmarkData:
    """Container for the stratified verification benchmark dataset."""

    X: torch.Tensor
    X_raw: torch.Tensor
    y_true: torch.Tensor
    y_pred_shallow: torch.Tensor
    y_pred_deep: torch.Tensor
    margin_shallow: torch.Tensor
    margin_deep: torch.Tensor
    margin_mean: torch.Tensor
    test_indices: torch.Tensor
    strata: list[str]
    strata_group: list[str]
    boundary_distance: list[str]
    feature_names: list[str]
    strata_counts: dict[str, int]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert container to a clean dictionary serializable with torch.save."""
        return {
            "X": self.X,
            "X_raw": self.X_raw,
            "y_true": self.y_true,
            "y_pred_shallow": self.y_pred_shallow,
            "y_pred_deep": self.y_pred_deep,
            "margin_shallow": self.margin_shallow,
            "margin_deep": self.margin_deep,
            "margin_mean": self.margin_mean,
            "test_indices": self.test_indices,
            "strata": self.strata,
            "strata_group": self.strata_group,
            "boundary_distance": self.boundary_distance,
            "feature_names": self.feature_names,
            "strata_counts": self.strata_counts,
            "metadata": self.metadata,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Export benchmark metadata and raw financial features as a pandas DataFrame."""
        rows = []
        for i in range(len(self.y_true)):
            row = {
                "benchmark_id": i,
                "test_idx": int(self.test_indices[i].item()),
                "stratum": self.strata[i],
                "stratum_group": self.strata_group[i],
                "boundary_distance": self.boundary_distance[i],
                "y_true": int(self.y_true[i].item()),
                "y_pred_shallow": int(self.y_pred_shallow[i].item()),
                "y_pred_deep": int(self.y_pred_deep[i].item()),
                "margin_shallow": float(self.margin_shallow[i].item()),
                "margin_deep": float(self.margin_deep[i].item()),
                "margin_mean": float(self.margin_mean[i].item()),
            }
            for feat_idx, feat_name in enumerate(self.feature_names):
                row[feat_name] = float(self.X_raw[i, feat_idx].item())
            rows.append(row)
        return pd.DataFrame(rows)


def select_verification_benchmark(
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    X_test_raw: torch.Tensor,
    model_shallow: nn.Module,
    model_deep: nn.Module,
    feature_names: list[str],
    seed: int = 0,
) -> BenchmarkData:
    """Select 100 benchmark instances stratified by ground truth class and boundary distance.

    Selection strategy:
    1. Evaluate predictions and margins f_y(x) - f_{1-y}(x) for both MLP-Shallow and MLP-Deep.
    2. Filter candidates based on architectural consensus:
       - Good correct (both correct, y=1): 40 profiles (20 near-boundary <= Q25, 20 far-from-boundary >= Q75)
       - Bad correct (both correct, y=0): 40 profiles (20 near-boundary <= Q25, 20 far-from-boundary >= Q75)
       - False Positives (both wrong, y=0, y_hat=1): 10 profiles (5 near-boundary, 5 far-from-boundary)
       - False Negatives (both wrong, y=1, y_hat=0): 10 profiles (5 near-boundary, 5 far-from-boundary)
    3. Use fixed seed for deterministic sampling without replacement.
    """
    model_shallow.eval()
    model_deep.eval()

    with torch.no_grad():
        logits_shallow = model_shallow(X_test)
        logits_deep = model_deep(X_test)

    margin_shallow = classification_margin(logits_shallow, y_test).cpu()
    margin_deep = classification_margin(logits_deep, y_test).cpu()
    margin_mean = 0.5 * (margin_shallow + margin_deep)

    pred_shallow = logits_shallow.argmax(dim=1).cpu()
    pred_deep = logits_deep.argmax(dim=1).cpu()
    y_true_cpu = y_test.cpu()

    both_correct = (pred_shallow == y_true_cpu) & (pred_deep == y_true_cpu)
    both_wrong = (pred_shallow != y_true_cpu) & (pred_deep != y_true_cpu)

    # Candidate pools
    idx_good_correct = np.where(both_correct & (y_true_cpu == 1))[0]
    idx_bad_correct = np.where(both_correct & (y_true_cpu == 0))[0]
    idx_false_positives = np.where(both_wrong & (y_true_cpu == 0) & (pred_shallow == 1))[0]
    idx_false_negatives = np.where(both_wrong & (y_true_cpu == 1) & (pred_shallow == 0))[0]

    rng = np.random.default_rng(seed=seed)

    def sample_strata_indices(
        candidates: np.ndarray,
        n_near: int,
        n_far: int,
        negative_margin: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        margins = margin_mean[candidates].numpy()
        if not negative_margin:
            # Positive margins: small margin is near boundary, large is far
            q_near = float(np.percentile(margins, 25))
            q_far = float(np.percentile(margins, 75))
            near_pool = candidates[margins <= q_near]
            far_pool = candidates[margins >= q_far]
        else:
            # Negative margins: closer to 0 is near boundary, more negative is far
            q_near = float(np.percentile(margins, 75))
            q_far = float(np.percentile(margins, 25))
            near_pool = candidates[margins >= q_near]
            far_pool = candidates[margins <= q_far]

        chosen_near = rng.choice(near_pool, size=n_near, replace=False)
        chosen_far = rng.choice(far_pool, size=n_far, replace=False)
        return chosen_near, chosen_far, q_near, q_far

    # Sample strata
    good_near, good_far, q_gn, q_gf = sample_strata_indices(idx_good_correct, 20, 20)
    bad_near, bad_far, q_bn, q_bf = sample_strata_indices(idx_bad_correct, 20, 20)
    fp_near, fp_far, q_fpn, q_fpf = sample_strata_indices(idx_false_positives, 5, 5, negative_margin=True)
    fn_near, fn_far, q_fnn, q_fnf = sample_strata_indices(idx_false_negatives, 5, 5, negative_margin=True)

    ordered_groups = [
        ("good_correct_near", "good_correct", "near", good_near),
        ("good_correct_far", "good_correct", "far", good_far),
        ("bad_correct_near", "bad_correct", "near", bad_near),
        ("bad_correct_far", "bad_correct", "far", bad_far),
        ("fp_near", "false_positive", "near", fp_near),
        ("fp_far", "false_positive", "far", fp_far),
        ("fn_near", "false_negative", "near", fn_near),
        ("fn_far", "false_negative", "far", fn_far),
    ]

    selected_indices = []
    strata_labels = []
    strata_groups = []
    boundary_dists = []
    strata_counts = {}

    for stratum_name, grp_name, dist_name, idxs in ordered_groups:
        selected_indices.extend(idxs.tolist())
        strata_labels.extend([stratum_name] * len(idxs))
        strata_groups.extend([grp_name] * len(idxs))
        boundary_dists.extend([dist_name] * len(idxs))
        strata_counts[stratum_name] = len(idxs)

    indices_tensor = torch.tensor(selected_indices, dtype=torch.long)

    # Sanity checks
    assert len(indices_tensor) == 100, f"Expected 100 samples, got {len(indices_tensor)}"
    assert len(torch.unique(indices_tensor)) == 100, "Duplicate test indices found in benchmark"

    metadata = {
        "seed": seed,
        "total_instances": 100,
        "selection_strategy": "consensus_stratified_quartiles",
        "test_accuracy_shallow": float((pred_shallow == y_true_cpu).float().mean()),
        "test_accuracy_deep": float((pred_deep == y_true_cpu).float().mean()),
        "concordant_both_correct_rate": float(both_correct.float().mean()),
        "pairwise_test_agreement": float((pred_shallow == pred_deep).float().mean()),
        "candidate_pool_sizes": {
            "good_correct": len(idx_good_correct),
            "bad_correct": len(idx_bad_correct),
            "false_positives": len(idx_false_positives),
            "false_negatives": len(idx_false_negatives),
        },
        "quartile_thresholds": {
            "good_correct_near_q25": q_gn,
            "good_correct_far_q75": q_gf,
            "bad_correct_near_q25": q_bn,
            "bad_correct_far_q75": q_bf,
            "fp_near_q75": q_fpn,
            "fp_far_q25": q_fpf,
            "fn_near_q75": q_fnn,
            "fn_far_q25": q_fnf,
        },
    }

    return BenchmarkData(
        X=X_test[indices_tensor].clone(),
        X_raw=X_test_raw[indices_tensor].clone(),
        y_true=y_test[indices_tensor].clone(),
        y_pred_shallow=pred_shallow[indices_tensor].clone(),
        y_pred_deep=pred_deep[indices_tensor].clone(),
        margin_shallow=margin_shallow[indices_tensor].clone(),
        margin_deep=margin_deep[indices_tensor].clone(),
        margin_mean=margin_mean[indices_tensor].clone(),
        test_indices=indices_tensor,
        strata=strata_labels,
        strata_group=strata_groups,
        boundary_distance=boundary_dists,
        feature_names=list(feature_names),
        strata_counts=strata_counts,
        metadata=metadata,
    )


def load_benchmark(path: str | Path = "data/benchmark_100.pt") -> dict[str, Any]:
    """Load benchmark data dictionary with weights_only safety."""
    path = Path(path)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[1]
        path = project_root / path
    return torch.load(path, map_location="cpu", weights_only=True)
