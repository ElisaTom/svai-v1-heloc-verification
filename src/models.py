from pathlib import Path
import warnings
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn

INPUT_DIM = 23
NUM_CLASSES = 2


# raw logits without softmax (monotone, does not change margin sign)
def build_mlp_shallow(
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> nn.Sequential:
    """Build the 2-hidden-layer MLP (64-64, 128 ReLU units) returning raw logits."""
    return nn.Sequential(
        nn.Linear(input_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )


def build_mlp_deep(
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> nn.Sequential:
    """Build the 4-hidden-layer MLP (32-32-32-32, 128 ReLU units) returning raw logits."""
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, num_classes),
    )


MODEL_BUILDERS = {
    "mlp_shallow": build_mlp_shallow,
    "mlp_deep": build_mlp_deep,
}


def build_model(
    name: str,
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> nn.Sequential:
    """Instantiate a registered MLP architecture by name."""
    if name not in MODEL_BUILDERS:
        available = ", ".join(MODEL_BUILDERS.keys())
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_BUILDERS[name](input_dim=input_dim, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """Return the total number of parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())


def count_relu_units(model: nn.Sequential) -> int:
    """Count ReLU activation units following linear layers in a sequential model."""
    total_units = 0
    layers = list(model.children())
    for idx, layer in enumerate(layers):
        if isinstance(layer, nn.ReLU) and idx > 0 and isinstance(layers[idx - 1], nn.Linear):
            total_units += layers[idx - 1].out_features
    return total_units


def classification_margin(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute the binary classification margin f_y(x) - f_{1-y}(x)."""
    # binary margin f_y(x) - f_{1-y}(x)
    y_long = y.long()
    true_logits = logits.gather(1, y_long.unsqueeze(1)).squeeze(1)
    rival_logits = logits.gather(1, (1 - y_long).unsqueeze(1)).squeeze(1)
    return true_logits - rival_logits


def load_trained_model(
    name: str,
    weights_path: str | Path,
    map_location: str = "cpu",
) -> nn.Sequential:
    """Load saved weights into the named model and switch it to evaluation mode."""
    model = build_model(name)
    state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_model_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    input_dim: int = INPUT_DIM,
    opset_version: int = 13,
) -> None:
    """Export a PyTorch model to ONNX (opset 13) and validate the resulting graph."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    dummy_input = torch.zeros(1, input_dim, dtype=torch.float32)

    # use TorchScript exporter (onnxscript not installed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            cpu_model,
            (dummy_input,),
            str(onnx_path),
            dynamo=False,
            opset_version=opset_version,
            export_params=True,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)


def _run_onnx_numpy(onnx_model: onnx.ModelProto, x_np: np.ndarray) -> np.ndarray:
    """Evaluate a Gemm/Relu ONNX graph directly in float32 NumPy."""
    # direct float32 evaluation for Gemm/Relu ONNX graphs
    env = {
        init.name: numpy_helper.to_array(init).astype(np.float32)
        for init in onnx_model.graph.initializer
    }
    input_name = onnx_model.graph.input[0].name
    env[input_name] = np.asarray(x_np, dtype=np.float32)

    for node in onnx_model.graph.node:
        if node.op_type == "Gemm":
            attrs = {a.name: a for a in node.attribute}
            alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
            beta = attrs["beta"].f if "beta" in attrs else 1.0
            trans_a = attrs["transA"].i if "transA" in attrs else 0
            trans_b = attrs["transB"].i if "transB" in attrs else 0

            a_mat = env[node.input[0]].T if trans_a else env[node.input[0]]
            b_mat = env[node.input[1]].T if trans_b else env[node.input[1]]
            out = np.float32(alpha) * (a_mat @ b_mat)
            if len(node.input) > 2:
                out = out + np.float32(beta) * env[node.input[2]]
            env[node.output[0]] = out.astype(np.float32)
        elif node.op_type == "Relu":
            env[node.output[0]] = np.maximum(env[node.input[0]], np.float32(0.0))
        else:
            raise ValueError(f"Unsupported ONNX operator in NumPy verifier: {node.op_type}")

    output_name = onnx_model.graph.output[0].name
    return env[output_name]


def verify_onnx_equivalence(
    model: nn.Module,
    onnx_path: str | Path,
    X_sample: torch.Tensor,
    atol: float = 1e-5,
) -> float:
    """Assert that ONNX and PyTorch logits match within absolute tolerance atol."""
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    cpu_model = model.to("cpu").eval()
    x_cpu = X_sample.detach().to("cpu", dtype=torch.float32)
    with torch.no_grad():
        torch_logits = cpu_model(x_cpu).numpy()

    onnx_logits = _run_onnx_numpy(onnx_model, x_cpu.numpy())
    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    assert max_abs_diff < atol, f"ONNX equivalence mismatch: max_abs_diff={max_abs_diff:.3e} >= {atol}"
    return max_abs_diff
