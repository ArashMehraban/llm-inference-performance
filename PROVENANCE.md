# Provenance

This file records where everything here came from, what was changed, and what
was left out.

- **Original:** `original/`, `data/` and `requirements.lock` come from the study
  run on December 16, 2026.
- **New:** everything else was written afterward, on December 19, 2026, to
  document the study and make it easier to reproduce. None of it was used to
  produce the published measurements.

## Original files

| File here | Original name | Changes |
|---|---|---|
| `original/ray_serve_gpt2_study.ipynb` | `03_Intro_Ray_Serve.ipynb.ipynb` | Renamed; private details replaced in saved outputs (below) |
| `original/gpt2_nsys.py` | `experiments/gpt2_nsys.py` | None |
| `data/benchmark_results/` (75 files) | `benchmark_results/` | None |
| `data/profiles/` (7 text files) | `experiments/profiles/*_stats.txt` | Moved; contents unchanged |
| `requirements.lock` | `requirements.lock` | None |

[`SHA256SUMS`](SHA256SUMS) has a checksum for each of these files as published
here.

### Changes to the notebook

Only saved outputs were changed. All 30 code cells, their execution numbers and
the notebook metadata are exactly as they were.

| Replaced | With | Occurrences |
|---|---|---:|
| The computer's private network address | `<node-ip>` | 47 |
| The home folder path | `~/` | 3 |

SHA-256 of the notebook before these changes:
`6596e07cf4b6a8863ce1ce4a3ecce71dafefeec09c154edab79a721f9bf4b501`

## New files

| File | Purpose |
|---|---|
| `scripts/download_model.py` | Downloads the GPT-2 revision that was used |
| `scripts/profile_nsys.sh`, `scripts/profile_ncu.sh` | Profiling commands from the report's Appendix B, with new paths |
| `scripts/verify_results.py` | Recalculates results from the published data |
| `requirements.txt` | Direct dependencies only |
| `README.md`, `PROVENANCE.md`, `docs/`, `CITATION.cff`, licenses, `THIRD_PARTY_NOTICES.md`, `.gitignore`, `SHA256SUMS` | Documentation and housekeeping |

## Cell 14 was modified after the replica experiment

**The saved cell 14 is not the exact code that produced the published replica
and concurrency results.**

Cell 14 defines the concurrent load generator (`concurrent_client` and
`benchmark_concurrent`). The notebook's execution numbers show the order in
which the cells were last run:

| Cell | Purpose | Execution number |
|---:|---|---:|
| 15 | Replica and concurrency experiment | 19 |
| 16 | Batched model deployment | 20 |
| 14 | Load generator, as saved | 22 |
| 17 | Admission and batching experiment | 23 |

The replica experiment (19) therefore ran before the saved version of cell 14
(22). It used an earlier version, which was overwritten and is not in the
notebook.

The data shows what was added in between. The `batching_*.csv` files have an
`Actual batch size` column and `dynamic_batching.csv` has two batch-size
columns, while `concurrent_*.csv` and `replica_concurrency_scaling.csv` have
none. The saved cell always writes them. The addition is batch-size reporting.

What this means:

- **Affected:** `replica_concurrency_scaling.csv` and the 28 `concurrent_*.csv`
  files (report Section 5 and Table 18).
- **Not affected:** the admission and batching results, which ran after the
  saved version.
- **Unknown:** whether the earlier version differed in any other way. The
  published data does not show a difference, but cannot rule one out.
- **If you re-run the notebook:** the replica files will have extra batch-size
  columns that the published files do not.

Execution numbers also skip 12–14, 18 and 21, which means some cells were run
more than once. Only the last run of each cell is saved.

## Raw profiler captures are withheld

The ten raw Nsight files are **withheld for privacy and security reasons**. They
are not lost: the author retains the originals.

| Withheld | Count | Reason |
|---|---:|---|
| Nsight Systems captures (`.nsys-rep`) | 3 | Record environment variables from the whole desktop session, including credentials and an email address |
| Nsight Systems databases (`.sqlite`) | 3 | Contain the same information |
| Nsight Compute captures (`.ncu-rep`) | 4 | Record the computer's name and network addresses |

The seven text exports in `data/profiles/` were generated from these captures
and contain none of that information. They are the files the report's profiler
analysis is based on. The consequence for readers is that the kernel and range
summaries can be checked, but the timelines cannot be opened.

## Other limits of the record

- **CPU thread scaling:** individual request latencies were not saved for this
  experiment. `cpu_thread_scaling.csv` has the summary statistics only.
- **Nsight Systems terminal output:** the wall time, throughput and peak memory
  in report Table 12 were printed by `gpt2_nsys.py` and were not saved to a
  file. The report is the only record of them. The generation ranges in the
  text exports agree with the reported wall times to within 0.1 ms.

## Also left out

Unrelated learning exercises, course notebooks, the Python environment, editor
checkpoints and the downloaded model weights.
