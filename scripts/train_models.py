import argparse
import copy
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import (
    build_model,
    classification_margin,
    count_parameters,
    count_relu_units,
    export_model_onnx,
    load_trained_model,
    verify_onnx_equivalence,
)


def set_seed(seed: int = 0) -> None:
    """Fix random seeds for Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _margin_stats(values: np.ndarray) -> dict:
    """Compute summary quantiles, mean and standard deviation for a margin array."""
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "q10": float(np.percentile(values, 10)),
        "q25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q75": float(np.percentile(values, 75)),
        "q90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def evaluate_model(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> dict:
    """Compute loss, classification metrics, confusion matrix and margin summaries."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(X)
        loss = float(criterion(logits, y).item())
        probs_good = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        y_pred = logits.argmax(dim=1).cpu().numpy()
        margins = classification_margin(logits, y).cpu().numpy()

    y_true = y.cpu().numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    correct_mask = y_pred == y_true
    good_correct_mask = correct_mask & (y_true == 1)
    bad_correct_mask = correct_mask & (y_true == 0)
    misclassified_mask = ~correct_mask

    return {
        "loss": loss,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probs_good)),
        "precision_good": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_good": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_good": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "margins": {
            "all": _margin_stats(margins),
            "correct_all": _margin_stats(margins[correct_mask]),
            "correct_good": _margin_stats(margins[good_correct_mask]),
            "correct_bad": _margin_stats(margins[bad_correct_mask]),
            "misclassified": _margin_stats(margins[misclassified_mask]),
        },
        "_raw_margins": margins,
        "_y_pred": y_pred,
    }


def train_single_model(
    model_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 150,
    patience: int = 20,
) -> tuple[nn.Sequential, dict, int]:
    """Train one MLP with AdamW and early stopping on validation loss."""
    set_seed(seed)
    model = build_model(model_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_logits = model(X_train)
            train_loss = float(criterion(train_logits, y_train).item())
            train_acc = float((train_logits.argmax(dim=1) == y_train).float().mean().item())

            val_logits = model(X_val)
            val_loss = float(criterion(val_logits, y_val).item())
            val_acc = float((val_logits.argmax(dim=1) == y_val).float().mean().item())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # early stopping on validation cross-entropy loss
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    # restore best checkpoint
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def plot_training_curves(histories: dict, best_epochs: dict, out_path: Path) -> None:
    """Save side-by-side training and validation loss and accuracy curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    styles = {
        "mlp_shallow": {"label": "MLP-Shallow (64-64)", "color": "#1f77b4"},
        "mlp_deep": {"label": "MLP-Deep (32-32-32-32)", "color": "#d62728"},
    }

    for key, st in styles.items():
        hist = histories[key]
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        best_ep = best_epochs[key]

        axes[0].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.65, color=st["color"], label=f"{st['label']} train")
        axes[0].plot(epochs, hist["val_loss"], linestyle="-", linewidth=2.0, color=st["color"], label=f"{st['label']} val")
        axes[0].axvline(best_ep, linestyle=":", alpha=0.75, color=st["color"], label=f"{st['label']} best (ep {best_ep})")

        axes[1].plot(epochs, hist["train_acc"], linestyle="--", alpha=0.65, color=st["color"], label=f"{st['label']} train")
        axes[1].plot(epochs, hist["val_acc"], linestyle="-", linewidth=2.0, color=st["color"], label=f"{st['label']} val")
        axes[1].axvline(best_ep, linestyle=":", alpha=0.75, color=st["color"])

    axes[0].set_title("Cross-entropy loss during training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")

    axes[1].set_title("Classification accuracy during training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_margin_distributions(test_results: dict, y_test: torch.Tensor, out_path: Path) -> None:
    """Plot test-set classification margin histograms for both trained models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, constrained_layout=True)

    y_np = y_test.cpu().numpy()
    panels = [
        ("mlp_shallow", "MLP-Shallow (2 hidden layers, 128 ReLU)"),
        ("mlp_deep", "MLP-Deep (4 hidden layers, 128 ReLU)"),
    ]

    all_margins = np.concatenate([test_results[k]["_raw_margins"] for k, _ in panels])
    m_min = float(np.percentile(all_margins, 0.5))
    m_max = float(np.percentile(all_margins, 99.5))
    bins = np.linspace(min(m_min, -1.5), max(m_max, 1.5), 40)

    for ax, (key, title) in zip(axes, panels):
        res = test_results[key]
        margins = res["_raw_margins"]

        ax.hist(margins[y_np == 1], bins=bins, alpha=0.55, color="#2ca02c", edgecolor="white", label="True class: Good (y=1)")
        ax.hist(margins[y_np == 0], bins=bins, alpha=0.55, color="#ff7f0e", edgecolor="white", label="True class: Bad (y=0)")
        ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.6, label="Decision boundary (m = 0)")

        med_corr = res["margins"]["correct_all"]["median"]
        info_text = (
            f"Test acc: {res['accuracy'] * 100:.2f}%\n"
            f"ROC-AUC: {res['roc_auc']:.3f}\n"
            f"Median correct m: {med_corr:.3f}"
        )
        ax.text(
            0.03,
            0.96,
            info_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )

        ax.set_title(title)
        ax.set_xlabel(r"Classification margin $m(x_0) = f_y(x_0) - f_{1-y}(x_0)$")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    y_top = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, y_top * 1.18)

    axes[0].set_ylabel("Number of test profiles")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Train both MLPs, export ONNX models, verify parity and save evaluation outputs."""
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "output" / "results"
    figures_dir = PROJECT_ROOT / "output" / "figures"

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train = torch.load(data_dir / "X_train.pt", weights_only=True)
    y_train = torch.load(data_dir / "y_train.pt", weights_only=True)
    X_val = torch.load(data_dir / "X_val.pt", weights_only=True)
    y_val = torch.load(data_dir / "y_val.pt", weights_only=True)
    X_test = torch.load(data_dir / "X_test.pt", weights_only=True)
    y_test = torch.load(data_dir / "y_test.pt", weights_only=True)

    hyperparams = {
        "seed": 0,
        "optimizer": "Adam",
        "lr": 1e-3,
        "weight_decay": 1e-3,
        "batch_size": 128,
        "max_epochs": 150,
        "patience": 20,
        "loss": "CrossEntropyLoss",
        "opset_version": 13,
    }

    summary = {
        "hyperparameters": hyperparams,
        "splits": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test": int(X_test.shape[0]),
        },
        "models": {},
    }

    histories = {}
    best_epochs = {}
    test_results = {}

    for model_name in ["mlp_shallow", "mlp_deep"]:
        model, history, best_epoch = train_single_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            seed=hyperparams["seed"],
            lr=hyperparams["lr"],
            weight_decay=hyperparams["weight_decay"],
            batch_size=hyperparams["batch_size"],
            max_epochs=hyperparams["max_epochs"],
            patience=hyperparams["patience"],
        )

        n_params = count_parameters(model)
        n_relus = count_relu_units(model)

        pt_path = models_dir / f"{model_name}.pt"
        torch.save(model.state_dict(), pt_path)

        # verify ONNX logits match PyTorch on test set
        onnx_path = models_dir / f"{model_name}.onnx"
        export_model_onnx(model, onnx_path, opset_version=hyperparams["opset_version"])
        onnx_max_diff = verify_onnx_equivalence(model, onnx_path, X_test, atol=1e-5)

        eval_train = evaluate_model(model, X_train, y_train)
        eval_val = evaluate_model(model, X_val, y_val)
        eval_test = evaluate_model(model, X_test, y_test)

        histories[model_name] = history
        best_epochs[model_name] = best_epoch
        test_results[model_name] = eval_test

        def _strip_private(d: dict) -> dict:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        summary["models"][model_name] = {
            "architecture": str(model),
            "num_parameters": n_params,
            "num_relu_units": n_relus,
            "best_epoch": best_epoch,
            "total_epochs_run": len(history["train_loss"]),
            "pt_path": str(pt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "onnx_path": str(onnx_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "onnx_max_abs_diff_test": onnx_max_diff,
            "metrics": {
                "train": _strip_private(eval_train),
                "val": _strip_private(eval_val),
                "test": _strip_private(eval_test),
            },
        }

        cm = eval_test["confusion_matrix"]
        print(
            f"[{model_name}] params={n_params}, relus={n_relus}, best_ep={best_epoch}/{len(history['train_loss'])} | "
            f"acc train/val/test = {eval_train['accuracy']:.4f}/{eval_val['accuracy']:.4f}/{eval_test['accuracy']:.4f} | "
            f"test AUC={eval_test['roc_auc']:.4f} | CM(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}) | "
            f"ONNX max diff={onnx_max_diff:.2e}"
        )

    agreement = float(
        np.mean(test_results["mlp_shallow"]["_y_pred"] == test_results["mlp_deep"]["_y_pred"])
    )
    summary["pairwise_test_agreement"] = agreement
    print(f"Pairwise test prediction agreement (Shallow vs Deep): {agreement:.4f}")

    summary_path = results_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved training summary to {summary_path}")

    curves_path = figures_dir / "training_curves.png"
    plot_training_curves(histories, best_epochs, curves_path)
    print(f"Saved training curves to {curves_path}")

    margins_path = figures_dir / "margin_distributions.png"
    plot_margin_distributions(test_results, y_test, margins_path)
    print(f"Saved margin distributions to {margins_path}")


def replot_margin_distributions() -> None:
    """Regenerate margin_distributions.png from saved model checkpoints and test split."""
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    figures_dir = PROJECT_ROOT / "output" / "figures"

    X_test = torch.load(data_dir / "X_test.pt", weights_only=True)
    y_test = torch.load(data_dir / "y_test.pt", weights_only=True)
    test_results = {}
    for model_name in ["mlp_shallow", "mlp_deep"]:
        model = load_trained_model(model_name, models_dir / f"{model_name}.pt", map_location="cpu")
        test_results[model_name] = evaluate_model(model, X_test, y_test)

    margins_path = figures_dir / "margin_distributions.png"
    plot_margin_distributions(test_results, y_test, margins_path)
    print(f"Regenerated margin distributions to {margins_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HELOC MLP models.")
    parser.add_argument(
        "--replot-margins",
        action="store_true",
        help="Regenerate margin_distributions.png from saved checkpoints.",
    )
    args = parser.parse_args()
    if args.replot_margins:
        replot_margin_distributions()
    else:
        main()
