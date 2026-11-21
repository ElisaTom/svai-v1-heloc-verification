# Formal verification of neural networks on FICO HELOC (Track V1)

Course project for Safe and Verified AI, Track V1.

The project evaluates empirical robustness and formal verification on neural networks trained for credit scoring using the FICO HELOC dataset. It compares a shallow network (MLP-Shallow) and a deep network (MLP-Deep) with a fixed budget of 128 ReLU neurons to study the relationship between network depth, unstable ReLUs and certification bounds.

## Project structure

- `data/`: data preprocessing scripts, domain metadata and evaluation benchmark
- `models/`: PyTorch models and ONNX exports
- `src/`: data loading, network definitions, specifications and verification wrappers
- `scripts/`: training, attack and verification pipelines
- `output/`: logs, summary tables and plots
- `report/`: project report

## Setup

```bash
pip install -r requirements.txt
```
