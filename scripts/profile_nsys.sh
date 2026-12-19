#!/usr/bin/env bash
# Nsight Systems captures (report Section 8).
#
# NEW: a wrapper written after the study. The nsys options are those in
# Appendix B of the report; only the paths differ. Output goes to
# runs/profiles/, which Git ignores, so the published data is not overwritten.
#
# PRIVACY: .nsys-rep and .sqlite files record environment variables, including
# those of other running programs, and can contain login tokens. Never publish
# them. See PROVENANCE.md.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="runs/profiles"
mkdir -p "$out"
export HF_HUB_OFFLINE=1

for cfg in "1 7" "1 512" "16 7"; do
    read -r B P <<< "$cfg"
    name="gpt2_B${B}_P${P}_FP16"

    # Unlike the original run, keep the script's printed wall time,
    # throughput and peak memory in a file.
    nsys profile --trace=cuda,nvtx,osrt --sample=none \
        --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop --force-overwrite=true \
        -o "$out/$name" \
        python original/gpt2_nsys.py --batch-size "$B" \
        --input-tokens "$P" --output-tokens 50 --precision FP16 \
        | tee "$out/${name}_stdout.txt"

    nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,nvtx_sum \
        "$out/$name.nsys-rep" | tee "$out/${name}_stats.txt"
done
