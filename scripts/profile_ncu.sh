#!/usr/bin/env bash
# Nsight Compute kernel samples (report Section 9).
#
# NEW: a wrapper written after the study. The ncu options are those in
# Appendix B of the report; only the paths differ. Output goes to
# runs/profiles/, which Git ignores, so the published data is not overwritten.
#
# PRIVACY: .ncu-rep files record the computer's name and network addresses.
# Never publish them. See PROVENANCE.md.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="runs/profiles"
mkdir -p "$out"
export HF_HUB_OFFLINE=1

# If this prints 1, hardware counters are restricted to administrators.
grep RmProfilingAdminOnly /proc/driver/nvidia/params || true

profile_gpt2_kernel() {
    local B="$1" P="$2" pattern="$3" name="$4"

    ncu --profile-from-start off --nvtx \
        --nvtx-include 'DECODE_010/' --kernel-name-base demangled \
        --kernel-name "regex:${pattern}" --launch-count 3 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        --section ComputeWorkloadAnalysis --section Occupancy \
        --section LaunchStats --force-overwrite \
        --export "$out/$name" \
        python original/gpt2_nsys.py --batch-size "$B" \
        --input-tokens "$P" --output-tokens 50 --precision FP16

    ncu --import "$out/$name.ncu-rep" --page details --print-details all \
        > "$out/${name}_stats.txt"
}

profile_gpt2_kernel 1 7 'gemvx::kernel' gpt2_ncu_B1_GEMV
profile_gpt2_kernel 16 7 \
    'cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16' gpt2_ncu_B16_GEMM
profile_gpt2_kernel 1 7 'pytorch_flash::flash_fwd_kernel' gpt2_ncu_B1_Attention
profile_gpt2_kernel 16 7 'pytorch_flash::flash_fwd_kernel' gpt2_ncu_B16_Attention
