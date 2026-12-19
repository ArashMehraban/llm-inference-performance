# LLM Inference Performance: GPT-2 with Ray Serve on One Laptop GPU

Code, measurements and profiler exports for the technical report
**[Performance Characterization and Optimization of Large Language Model Inference: From Ray Serve Scheduling to GPU Microarchitecture](https://arashmehraban.org/gpu-performance/llm-inference-performance/)**
by Arash Mehraban (version 1.0, December 16, 2026).

The study measures GPT-2 inference on an NVIDIA GeForce RTX 5070 Laptop GPU. It
starts with CPU threads and numerical precision, moves through Ray Serve
replicas, admission control and dynamic batching, and ends with GPU kernels
profiled in Nsight Systems and Nsight Compute.

> This is an independent experimental report, not a peer-reviewed publication.
> The results describe GPT-2 (about 124 million parameters) on one laptop GPU
> with short synthetic prompts. They should not be generalized to
> production-scale models, other hardware or multi-GPU serving.

## Main result

Same GPU, 32 clients, 256 requests, 50 generated tokens per request, FP16:

| Configuration | Output tokens/s | P95 latency (ms) | Speedup |
|---|---:|---:|---:|
| Batch 1, one ongoing request | 254.1 | 6,686.8 | 1.00× |
| Batch 1, 64 ongoing requests | 404.5 | 3,975.1 | 1.59× |
| Batch up to 16, 64 ongoing requests | 4,928.7 | 317.4 | 19.39× |

This is a serving-system improvement. It does not mean that individual tokens
are generated 19 times faster.

## Other results

| Investigation | Result | Measured with |
|---|---|---|
| CPU threads | Four was the best count tested: 1.78× vs. one thread | Ray Serve |
| Device and precision | FP16 on GPU: 3.94× vs. four-thread FP32 on CPU | Ray Serve |
| Replicas | Four CPU replicas: 1.675× peak throughput | Ray Serve |
| HTTP streaming | First token at the client in about 11 ms (warm, 50 tokens) | Ray Serve |
| Batch 16 vs. batch 1 | 15.62× throughput; GEMV kernels give way to GEMM | Nsight Systems |
| Attention kernel | 4.90× throughput per sequence, batch 16 vs. 1 | Nsight Compute |

The three measurement methods are not directly comparable, and these ratios
must not be multiplied together.

## Check the data

This needs only Python 3, with no GPU and nothing to install:

```bash
python scripts/verify_results.py
```

To re-run the experiments, see [docs/REPRODUCING.md](docs/REPRODUCING.md), which
also explains how to replace machine-specific paths without changing the
original code. The exact hardware and software are in
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

## What has been tested

The published results and the instructions for repeating them are at different
stages.

**Measured and checked**

| Item | Status |
|---|---|
| Published measurements | Recorded on December 16, 2026; each result comes from a single run |
| Summary files against per-request records | Recalculated; all match. Not possible for CPU thread scaling, where only summaries were saved |
| Headline serving results and main profiler values against the report | Recalculated from the files here; all match |
| Profiled wall time, throughput (including the 15.62× ratio) and peak memory | Recorded only in the report, because the terminal output was not saved. The text exports agree with the wall times to within 0.1 ms |

This confirms that the files here are consistent with the report. It is not an
independent replication of the experiments.

**Reproduction procedures: not yet fully tested**

| Item | Status |
|---|---|
| `original/gpt2_nsys.py` | Runs from this repository on the original computer, without a profiler attached |
| `scripts/download_model.py` | Tested with a model already in the cache; a first-time download has not been tested |
| `scripts/profile_nsys.sh`, `scripts/profile_ncu.sh` | Only the commands they issue were checked; not yet run with the Nsight tools |
| Installation in a fresh environment | Not tested |
| Complete notebook run from this repository | Not tested |
| Any other computer or GPU | Not tested |

## What is here

| Path | Contents | Status |
|---|---|---|
| `original/ray_serve_gpt2_study.ipynb` | The serving experiments, with saved outputs | Original; private details replaced in outputs |
| `original/gpt2_nsys.py` | The script that was profiled | Original |
| `data/benchmark_results/` | 75 files: summaries and per-request records | Original |
| `data/profiles/` | 7 text exports from Nsight | Original |
| `requirements.lock` | The complete Python environment | Original |
| `scripts/` | Model download, profiling wrappers, results check | **New**, written after the study |
| `docs/`, `requirements.txt` and other files | Documentation and setup | **New**, written after the study |

## Read before relying on this

- **Cell 14 of the notebook was modified after the replica experiment.** The
  saved version is not the exact code that produced the published replica and
  concurrency results. The earlier version was not kept. The batching results
  are not affected.
  [Details](PROVENANCE.md#cell-14-was-modified-after-the-replica-experiment)
- **The raw Nsight captures are withheld for privacy and security reasons.**
  They record environment variables, credentials and network details from the
  computer. The text exports used in the report are included.
  [Details](PROVENANCE.md#raw-profiler-captures-are-withheld)
- **If you run the profiling yourself, do not share your raw captures**, for the
  same reason.
- Each configuration ran once, in a fixed order, without fixed GPU clocks.

[PROVENANCE.md](PROVENANCE.md) records the source of every file, every change,
and the other known limits.

## Citation

> Arash Mehraban. *Performance Characterization and Optimization of Large
> Language Model Inference: From Ray Serve Scheduling to GPU
> Microarchitecture.* Independent experimental technical report, version 1.0,
> December 16, 2026. Not peer-reviewed.
> <https://arashmehraban.org/gpu-performance/llm-inference-performance/>

[CITATION.cff](CITATION.cff) has the same information in a machine-readable
form.

## License

The author's code is under the [MIT License](LICENSE). The author's measurements
and documentation are under [CC BY 4.0](LICENSE-DATA).

These licenses cover only the author's own work. GPT-2, the text it generated,
NVIDIA's tools and all other software remain under their owners' terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgment

*Learning Ray* by Max Pumperla, Edward Oakes and Richard Liaw (O'Reilly Media)
was consulted as a general learning resource. The implementation here was
developed independently.
