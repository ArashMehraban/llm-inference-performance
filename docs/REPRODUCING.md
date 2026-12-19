# Reproducing the study

There are three levels. The first needs no GPU and no installation.

**Status:** level 1 is tested. Levels 2 and 3 have not been tested from start to
finish in a fresh environment; see the
[status table in the README](../README.md#what-has-been-tested).

## Machine-specific paths and settings

The code in `original/` is kept exactly as it was run, so it still contains one
path from the original computer. **Do not edit `original/`.** Make changes in a
copy under `runs/`, as shown in level 2.

| Where | Original value | What to do |
|---|---|---|
| Notebook cell 28, first line | `%%writefile /home/arash/Development/Learning/Ray/experiments/gpt2_nsys.py` | Replace the path in your copy; the `sed` command in level 2 does this |
| Commands in the report's Appendix B | `cd ~/Development/Learning/Ray` | Use the folder where you cloned this repository |
| Commands in the report's Appendix B | `experiments/gpt2_nsys.py` | Use `original/gpt2_nsys.py` |
| Commands in the report's Appendix B | `experiments/profiles/` | Use `runs/profiles/`; the scripts in `scripts/` already do |
| Notebook metadata | Kernel `ray-learning` | Choose your own Python kernel when Jupyter asks |
| Notebook cells 2, 4, 5 and 7 | `127.0.0.1`, port 8000 | Works as is; if the port is taken, change it in all four cells of your copy |
| Notebook and `gpt2_nsys.py` | First GPU, `cuda:0` | To use another GPU, set `CUDA_VISIBLE_DEVICES` before starting |

Nothing else depends on the original folder layout. The notebook writes to
`benchmark_results/` beside itself, and the model is read from your Hugging Face
cache, which you can move with the `HF_HUB_CACHE` environment variable. The `~/`
paths and `<node-ip>` in saved outputs are old log text and have no effect.

## 1. Check the published data

```bash
python scripts/verify_results.py
```

This recalculates the summary files from the per-request records and compares
the headline and profiler results with the report. It needs only Python 3.

To confirm that the files themselves are unchanged:

```bash
sha256sum -c SHA256SUMS
```

## 2. Run the serving experiments

You need Linux, an NVIDIA GPU with a recent driver, and Python 3.14. The
experiments reserve up to 16 logical CPUs; with fewer, the 16-thread and
four-replica configurations cannot be scheduled.

Install the original environment:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.lock
```

`requirements.txt` lists only the direct dependencies, if you prefer a smaller
starting point.

Download the model revision used in the study:

```bash
python scripts/download_model.py
export HF_HUB_OFFLINE=1
```

Make a working copy of the notebook with the one machine-specific path replaced.
Git ignores `runs/`:

```bash
mkdir -p runs
sed 's#/home/arash/Development/Learning/Ray/experiments/##' \
    original/ray_serve_gpt2_study.ipynb > runs/ray_serve_gpt2_study.ipynb
jupyter notebook runs/ray_serve_gpt2_study.ipynb
```

The notebook remembers a kernel named `ray-learning` from the original computer. If
Jupyter asks for a kernel, choose the Python 3 kernel of the new environment.

Run the cells in order. Cells are counted from 0, as in the report.

| Cells | Experiment | Report section |
|---|---|---|
| 0–7 | Setup, first deployment and four-thread pilot | 3–4 |
| 8–10 | CPU thread scaling | 4.1 |
| 11–13 | Device and precision | 4.2 |
| 14–15 | Replicas and concurrency | 5 |
| 16–17 | Admission limit and dynamic batching | 6 |
| 18–21 | Token timing, prompt and output length | 7.1–7.2 |
| 22–26 | HTTP streaming | 7.3 |
| 27 | Removes the deployment and frees the GPU | – |
| 28 | Writes a copy of `gpt2_nsys.py`; optional | 8 |

Notes:

- Cell 28 writes the profiling script. You can skip it, because the same file is
  already here: [`original/gpt2_nsys.py`](../original/gpt2_nsys.py).
- The saved cell 14 is not the exact version used for the published replica
  results. See [PROVENANCE.md](../PROVENANCE.md#cell-14-was-modified-after-the-replica-experiment).
- The service listens only on this computer, at `127.0.0.1:8000`. Ray's
  dashboard uses port 8265.

## 3. Run the profiling

Install Nsight Systems and Nsight Compute, and finish cell 27 first so that the
GPU is free. With the environment still active:

```bash
scripts/profile_nsys.sh
scripts/profile_ncu.sh
```

Nsight Compute needs access to hardware counters. If it reports a permission
error, see NVIDIA's documentation on `RmProfilingAdminOnly`.

Results go to `runs/profiles/`.

> **Do not share the raw captures.** `.nsys-rep` and `.sqlite` files can contain
> login tokens and email addresses taken from any program you have running.
> `.ncu-rep` files contain the computer's name and network addresses. This
> repository's `.gitignore` excludes all three.

## How closely should results match?

Expect different absolute numbers, even on the same model of laptop.
Temperature, power limits, driver version and background programs all matter.
As an example from the study itself, the four-thread CPU pilot averaged 796 ms,
while the later four-thread run averaged 558 ms.

The broad patterns are the useful comparison:

- CPU latency improves up to a few threads, then worsens.
- With an admission limit of 1, GPU throughput drops at four or more clients;
  raising the limit recovers it.
- Batching gives the largest throughput gain, once enough clients are waiting.
- Profiling shows matrix–vector (GEMV) kernels at batch 1 and matrix–matrix
  (GEMM) kernels at batch 16.

These are the patterns observed in one study, not guaranteed results.
