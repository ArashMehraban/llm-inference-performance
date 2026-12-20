# Study II · Multi-GPU LLM inference on NCSA Delta

[Setup guide (PDF)](docs/setup/Study_II_Setup.pdf) · [LaTeX source](docs/setup/Study_II_Setup.tex) · [Launcher](scripts/delta)
[Performance report (PDF)](docs/performance/Study_II_Performance.pdf) · [LaTeX source](docs/performance/Study_II_Performance.tex)

The first milestone is a single-A100 Qwen3-8B reference. Multi-GPU commands currently probe topology only. No multi-GPU performance results are claimed.

## Workstation

Run from this directory. Use Bash, SSH and rsync. Configure the private OpenSSH control socket as described in the guide. Never store passwords or one-time codes here.

```bash
cp -n scripts/config.example scripts/config.local
vim scripts/config.local
bash scripts/delta help
bash scripts/delta init
bash scripts/delta sync
```

Use the NCSA login and project prefix from Delta's accounts command. The launcher assumes standard Delta account suffixes and an allocation with /work/nvme. It uses llm-inference/study_ii on Delta for compatibility with the original layout. Sync updates that tree. Do not sync over a running or queued experiment.

## Fresh allocation only

Verify project scope, available storage, Python module and service-unit balance before submission. For each step run `bash scripts/delta COMMAND` then `bash scripts/delta wait NUMBER` with the printed ID. Check success before continuing.

| Command | Work |
|---|---|
| setup | CPU. Create venv, install dependencies and freeze versions. Refuses an existing environment. |
| download | CPU. Download a pinned model and check five SHA-256 digests. |
| stage | CPU. Copy to shared NVMe and verify again. |
| cpu | CPU. Run tiny Qwen3 tests and verify staged weights. |
| inspect | One A100. Hardware and BF16 test. |
| gpu | One A100. Short answer and repeated IDs. |
| baseline | One A100 on an eight-GPU host. Fixed-length 3B pilot. |
| topology --gpus 2 | Two GPUs on an eight-GPU host. Inspect links only. Also accepts 1, 4 or 8. |

Use status, history, wait or fetch with a numeric job ID where applicable. Local output goes to results/logs/slurm and results/results/raw. The latest selector uses the largest matching ID in 14 days. Use explicit IDs for concurrent experiments. Setup, download, stage and inspect consolidate the original site-specific preparation commands. These portable wrappers need validation on a fresh allocation. The dependency list records observed versions where available and is not a full lockfile.

## Tests and compilation

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
cd docs/setup
latexmk -pdf -interaction=nonstopmode -halt-on-error Study_II_Setup.tex
cd ../performance
latexmk -pdf -interaction=nonstopmode -halt-on-error Study_II_Performance.tex
```

The CPU tests need PyTorch and Transformers with Qwen3 support. Keep generated logs, local account settings, model files and cluster inventories private. The model is obtained separately under its upstream terms.
