# check Python version, required packages and PyTorch setup
import sys

def fail(msg):
    print("\n[ERROR]", msg)
    sys.exit(1)

print("Python", sys.version.split()[0])
if sys.version_info < (3, 10):
    fail("Python 3.10 or newer is required.")

required = ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "torch", "onnx"]
imported = {}
for pkg in required:
    try:
        mod = __import__(pkg)
        imported[pkg] = getattr(mod, "__version__", "ok")
    except ImportError as e:
        fail(f"Missing package ({e.name}). Run: pip install -r requirements.txt")

summary = " | ".join(f"{k} {v}" for k, v in imported.items())
print(summary)

import torch
x = torch.randn(2, 23)
linear = torch.nn.Linear(23, 2)
y = linear(x)
if y.shape != (2, 2):
    fail("PyTorch forward pass test failed.")

print("PyTorch device check:", "CUDA available" if torch.cuda.is_available() else "CPU mode")

optional_verification_pkgs = ["auto_LiRPA", "onnxruntime"]
missing_optional = []
for pkg in optional_verification_pkgs:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"Optional verification package {pkg}: {ver}")
    except ImportError:
        missing_optional.append(pkg)

if missing_optional:
    print(
        f"Note: {', '.join(missing_optional)} not installed in this Python {sys.version.split()[0]} environment. "
        "Phase 4 incomplete/complete verification runs require Python 3.11 with auto_LiRPA and alpha-beta-CROWN 0.8.0 (GPU machine or Colab)."
    )

print("\nAll good. Environment is ready.")
