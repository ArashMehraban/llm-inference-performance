# Experimental environment

All measurements were made on one laptop on December 16, 2026.

## Hardware

| Component | Configuration |
|---|---|
| Computer | Lenovo Legion Pro 5 |
| CPU | Intel Core Ultra 7 251HX, 18 logical CPUs reported to Ray |
| System memory | 32 GB installed |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (GB206) |
| GPU memory | 12,231 MiB reported |
| GPU details | 36 streaming multiprocessors, compute capability 12.0, 80 W reported power limit |

## Software

| Component | Version |
|---|---|
| Operating system | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic |
| NVIDIA driver | 595.112.07 |
| CUDA supported by the driver | 13.2 |
| CUDA toolkit installed | 13.1 (V13.1.115) |
| CUDA used by the PyTorch build | 13.0 |
| Python | 3.14.4 |
| Ray / Ray Serve | 2.61.0 |
| PyTorch | 2.14.0+cu130 |
| Transformers | 5.27.1 |
| Nsight Systems | 2025.5.2 (2025.5.2.266) |
| Nsight Compute | 2025.4.1 (build 37053803) |

The three CUDA versions are different things: what the driver supports, what is
installed as a toolkit, and what PyTorch was built with.

[`requirements.lock`](../requirements.lock) is the original list of every
Python package. It was written just before the experiments began.

## Model

| Item | Value |
|---|---|
| Model | [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2), about 124 million parameters |
| Revision | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |

The weights are not included here.
[`scripts/download_model.py`](../scripts/download_model.py) downloads this
revision from Hugging Face.

## What was not controlled or recorded

- GPU clocks, power draw and temperature were not fixed or logged.
- Threads were not pinned to CPU cores.
- Configurations ran in a fixed order, once each.
- Other desktop programs were running during the measurements.
