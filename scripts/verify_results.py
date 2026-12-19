#!/usr/bin/env python3
"""Check the published measurements for internal consistency.

NEW: written after the study. It reads the data and changes nothing. It needs
only the Python standard library, and no GPU.

1. Recalculates the summary CSV files from the per-request records.
2. Compares the headline results with the values printed in the report.
3. Recalculates the profiler totals and averages from the text exports.

Usage:  python scripts/verify_results.py
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "benchmark_results"
PROFILES = ROOT / "data" / "profiles"

passed = Counter()
failures = []


def check(group, name, actual, expected, tolerance=None):
    """Compare two numbers; the default tolerance covers CSV rounding only."""
    if tolerance is None:
        tolerance = 1e-6 * max(1.0, abs(expected))
    if abs(actual - expected) <= tolerance:
        passed[group] += 1
    else:
        failures.append(f"{group}: {name}: got {actual}, expected {expected}")


def read_csv(name):
    with open(RESULTS / name, newline="") as file:
        return list(csv.DictReader(file))


def column(rows, name):
    return [float(row[name]) for row in rows]


def percentile(values, q):
    """Linear interpolation, the NumPy and pandas default."""
    values = sorted(values)
    position = (len(values) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def check_latencies(group, name, row, raw):
    latency = column(raw, "Latency (ms)")
    check(group, f"{name} requests", len(latency), int(row["Requests"]))
    for label, value in [
        ("Mean (ms)", fmean(latency)),
        ("Std dev (ms)", pstdev(latency)),
        ("Min (ms)", min(latency)),
        ("P50 (ms)", percentile(latency, 50)),
        ("P95 (ms)", percentile(latency, 95)),
        ("P99 (ms)", percentile(latency, 99)),
        ("Max (ms)", max(latency)),
    ]:
        check(group, f"{name} {label}", value, float(row[label]))


def check_summaries():
    # Per-request latencies were not saved for the thread-scaling experiment,
    # so only its derived columns can be recalculated.
    rows = read_csv("cpu_thread_scaling.csv")
    for row in rows:
        speedup = float(rows[0]["Mean (ms)"]) / float(row["Mean (ms)"])
        name = f"{row['Threads']} threads"
        check("CPU threads (derived columns only)", name,
              speedup, float(row["Speedup"]))
        check("CPU threads (derived columns only)", name,
              100 * speedup / int(row["Threads"]),
              float(row["Efficiency (%)"]))

    for row in read_csv("device_precision_scaling.csv"):
        name = f"{row['Device']}_{row['Precision']}"
        check_latencies("Device and precision", name, row,
                        read_csv(f"latencies_{name}.csv"))

    for row in read_csv("replica_concurrency_scaling.csv"):
        name = f"{row['Device']}_{row['Replicas']}R_{row['Clients']}C"
        raw = read_csv(f"concurrent_{name}.csv")
        check_latencies("Replicas and concurrency", name, row, raw)
        check("Replicas and concurrency", f"{name} tokens/s",
              sum(column(raw, "Output tokens")) / float(row["Total time (s)"]),
              float(row["Output tokens/s"]))

    for row in read_csv("dynamic_batching.csv"):
        name = (f"B{row['Max batch size']}_O{row['Max ongoing']}"
                f"_C{row['Clients']}")
        raw = read_csv(f"batching_{name}.csv")
        check_latencies("Dynamic batching", name, row, raw)
        check("Dynamic batching", f"{name} tokens/s",
              sum(column(raw, "Output tokens")) / float(row["Total time (s)"]),
              float(row["Output tokens/s"]))
        check("Dynamic batching", f"{name} mean batch",
              fmean(column(raw, "Actual batch size")),
              float(row["Mean observed batch size"]))

    with open(RESULTS / "sequence_length_raw.jsonl") as file:
        records = [json.loads(line) for line in file]
    for row in read_csv("sequence_length_scaling.csv"):
        key = (row["Experiment"], int(row["Input tokens"]),
               int(row["Output tokens"]))
        group = [r for r in records if key == (
            r["Experiment"], r["input_tokens"], r["output_tokens"])]
        name = " ".join(map(str, key))
        check("Token timing", f"{name} requests", len(group), 30)
        for label, field in [
            ("E2E (ms)", "e2e_ms"), ("Generation (ms)", "generation_ms"),
            ("TTFT (ms)", "ttft_ms"), ("Decode (ms)", "decode_ms"),
        ]:
            check("Token timing", f"{name} {label}",
                  fmean(r[field] for r in group), float(row[label]))

    for row in read_csv("streaming_performance.csv"):
        tokens = int(row["Output tokens"])
        raw = read_csv(f"streaming_tokens_{tokens}.csv")
        first = [r for r in raw if r["Token index"] == "1"]
        check("HTTP streaming", f"{tokens} rows", len(raw), 30 * tokens)
        check("HTTP streaming", f"{tokens} server TTFT",
              fmean(column(first, "Server elapsed (ms)")),
              float(row["Server TTFT (ms)"]))
        check("HTTP streaming", f"{tokens} client TTFT",
              fmean(column(first, "Client elapsed (ms)")),
              float(row["Client TTFT (ms)"]))
        check("HTTP streaming", f"{tokens} client TTFT P95",
              percentile(column(first, "Client elapsed (ms)"), 95),
              float(row["Client TTFT P95 (ms)"]))


def check_headlines():
    rows = {(row["Max batch size"], row["Max ongoing"], row["Clients"]): row
            for row in read_csv("dynamic_batching.csv")}
    before = rows["1", "1", "32"]
    admitted = rows["1", "64", "32"]
    after = rows["16", "64", "32"]

    def ratio(a, b, label):
        return float(a[label]) / float(b[label])

    for name, actual, expected, tolerance in [
        ("admission speedup",
         ratio(admitted, before, "Output tokens/s"), 1.592, 0.001),
        ("batching speedup",
         ratio(after, admitted, "Output tokens/s"), 12.184, 0.001),
        ("combined speedup",
         ratio(after, before, "Output tokens/s"), 19.395, 0.001),
        ("P95 reduction (%)",
         100 * (1 - ratio(after, before, "P95 (ms)")), 95.25, 0.01),
        ("peak tokens/s", float(after["Output tokens/s"]), 4928.655, 0.001),
    ]:
        check("Headline results", name, actual, expected, tolerance)


def number(text):
    return float(text.replace(",", ""))


def check_profiles():
    # Report Table 12: kernel count, summed kernel time (ms), NVTX range (ms).
    for name, kernels, total_ms, range_ms in [
        ("B1_P7", 13325, 56.620, 167.661),
        ("B1_P512", 13901, 62.100, 182.372),
        ("B16_P7", 14100, 81.805, 171.724),
    ]:
        text = (PROFILES / f"gpt2_{name}_FP16_stats.txt").read_text()
        section = text.split("CUDA GPU Kernel Summary")[1]
        section = section.split("Processing [")[0]
        rows = [line.split(None, 8) for line in section.splitlines()
                if re.match(r"\s+\d+\.\d\s", line)]
        check("Nsight Systems", f"{name} kernels",
              sum(number(row[2]) for row in rows), kernels)
        check("Nsight Systems", f"{name} kernel time",
              sum(number(row[1]) for row in rows) / 1e6, total_ms, 0.001)
        line = next(l for l in text.splitlines() if "LLM_GENERATION" in l)
        check("Nsight Systems", f"{name} generation range",
              number(line.split()[1]) / 1e6, range_ms, 0.001)

    # Report Table 14: mean of the three sampled kernels.
    for name, duration, compute, dram in [
        ("B1_GEMV", 21.58, 30.59, 40.35),
        ("B16_GEMM", 26.99, 17.86, 50.76),
        ("B1_Attention", 20.55, 15.02, 1.79),
        ("B16_Attention", 67.16, 74.18, 3.97),
    ]:
        text = (PROFILES / f"gpt2_ncu_{name}_stats.txt").read_text()
        tables = text.split("Section: GPU Speed Of Light Throughput")[1:]
        check("Nsight Compute", f"{name} samples", len(tables), 3)
        for label, expected in [
            ("Duration", duration),
            ("Compute (SM) Throughput", compute),
            ("DRAM Throughput", dram),
        ]:
            values = [
                number(re.search(
                    rf"^\s+{re.escape(label)}\s+\S+\s+([\d,.]+)\s*$",
                    table, re.MULTILINE).group(1))
                for table in tables
            ]
            check("Nsight Compute", f"{name} {label}",
                  fmean(values), expected, 0.0101)


def main():
    check_summaries()
    check_headlines()
    check_profiles()

    for group, count in passed.items():
        print(f"{count:4d} passed  {group}")
    for failure in failures:
        print("FAILED", failure)
    print(f"\n{sum(passed.values())} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
