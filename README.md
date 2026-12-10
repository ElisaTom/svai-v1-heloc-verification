# Formal verification of neural networks on FICO HELOC (Track V1)

Course project for Safe and Verified AI, Track V1.

The project studies empirical falsification and formal verification of neural networks trained for credit scoring on the FICO HELOC dataset. It compares a shallow network (`MLP-Shallow`, two hidden layers of 64 ReLU units, 5,826 parameters) and a deep network (`MLP-Deep`, four hidden layers of 32 ReLU units, 4,002 parameters) under a fixed budget of 128 ReLU neurons to analyze how depth, bound propagation and unstable ReLUs affect certification.

## Project structure

- `src/`: core library modules (`preprocessing.py`, `models.py`, `benchmark.py`, `specifications.py`, `attacks.py`, `verify_incomplete.py`, `relu_diagnostics.py`, `verify_abcrown.py`)
- `scripts/`: runnable pipeline scripts for training, specification export, attacks, incomplete verification, ReLU diagnostics and complete verification
- `data/`: FICO HELOC CSV, normalized train/val/test tensors, `scaler_params.json`, `heloc_domain_meta.json`, `benchmark_100.pt` and exported `.vnnlib` queries
- `models/`: trained PyTorch checkpoints (`mlp_shallow.pt`, `mlp_deep.pt`) and ONNX exports (`mlp_shallow.onnx`, `mlp_deep.onnx`)
- `output/`: summary JSON files, CSV tables and figures under `output/results/` and `output/figures/`
- `report/`: project report files
- `check_setup.py`: environment sanity check script

## Environment setup

Preprocessing, training, specification export and attack scripts require Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python check_setup.py
```

Incomplete and complete verification scripts require Python 3.11 with PyTorch (CUDA recommended), `onnxruntime`, `auto_LiRPA` and `alpha-beta-CROWN` 0.8.0. When `auto_LiRPA` is installed from a local clone of `alpha-beta-CROWN`, add it to `PYTHONPATH` before running verification scripts:

```powershell
$env:PYTHONPATH = "C:\path\to\alpha-beta-CROWN\auto_LiRPA"
python scripts/smoke_test_abcrown.py
```

## Reproducing the pipeline

Run the scripts in order from `project/`:

1. **Preprocessing, domain metadata and delinquency label audit**
   ```bash
   python src/preprocessing.py
   ```
2. **Model training and ONNX export**
   ```bash
   python scripts/train_models.py
   ```
3. **Stratified 100-profile benchmark construction**
   ```bash
   python scripts/build_benchmark.py
   ```
4. **Formal property construction (P1a, P1b, P2a, P2b, P3) and VNN-LIB export**
   ```bash
   python scripts/build_specifications.py
   ```
5. **Empirical attacks (FGSM, PGD, random search, transfer) and gradient masking checks**
   ```bash
   python scripts/run_attacks.py
   ```
6. **Per-feature scale and isotropic radius sweeps**
   ```bash
   python scripts/run_eps_sweep.py
   ```
7. **Incomplete verification (IBP, CROWN-IBP, CROWN, alpha-CROWN)**
   ```bash
   python scripts/run_verify_incomplete.py
   ```
8. **Layer-wise ReLU stability and relaxation diagnostics**
   ```bash
   python scripts/run_relu_diagnostics.py
   ```
9. **Complete verification mini-test and full cascade (`PGD -> alpha-CROWN -> alpha,beta-CROWN BaB`)**
   ```bash
   python scripts/test_abcrown_mini.py
   python scripts/run_verify_abcrown.py
   ```

## Fast figure regeneration

To regenerate figures from saved results without re-running training or full BaB verification:

```bash
python scripts/train_models.py --replot-margins
python scripts/run_verify_incomplete.py --replot
python scripts/run_relu_diagnostics.py --replot
python scripts/run_verify_abcrown.py --recompute-radii
```

## Compiling the report

Compile the Typst source from `project/` so figure paths rooted at `/output/figures/` resolve correctly:

```bash
typst compile --root . report/report_v1_heloc.typ
```

## Use of LLMs

An AI coding assistant was used during development for code scaffolding, plotting, debugging and language editing. All experimental choices, verification runs, numerical checks and interpretations were designed, audited and verified by the author.
