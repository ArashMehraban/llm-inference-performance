#!/usr/bin/env bash
# Run on the workstation. Output may contain private account information.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.local
umask 077
mkdir -p environment
file="environment/inventory-$(date -u +%Y%m%dT%H%M%SZ).txt"
ssh "$DELTA_USER@login.delta.ncsa.illinois.edu" 'bash -l -s' > "$file" <<'REMOTE'
exec 2>&1
date -u
hostname
accounts
quota
sinfo -p gpuA100x4,gpuA100x8
scontrol show nodes 'gpuc[01-06]' | grep -E 'NodeName=|State=|AllocTRES='
module list
module -t avail |& grep -Ei 'python|cuda|pytorch|nccl'
for tool in python3 nvcc nsys ncu apptainer; do command -v "$tool" || true; done
REMOTE
echo "$file"
