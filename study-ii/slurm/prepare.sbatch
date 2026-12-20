#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -eo pipefail
source "$SLURM_SUBMIT_DIR/study_ii/scripts/activate.sh"
[[ $1 == setup || ${VIRTUAL_ENV:-} == "$venv" ]] || { echo "Run setup first" >&2; exit 1; }
cd "$PROJECT/study_ii"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 HF_HUB_DOWNLOAD_TIMEOUT=120
case "$1" in
  setup)
    mkdir -p "$PROJECT/software" "$HDD/models" "$NVME/models" "$HF_HOME" "$PIP_CACHE_DIR"
    if [[ -e "$venv" ]]; then echo "Existing venv. Check before updating." >&2; exit 1; fi
    python3 -m venv "$venv"
    source "$venv/bin/activate"
    python -m pip install -U pip setuptools wheel
    python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r scripts/requirements-hf.txt
    python -m pip check
    python -m pip freeze > "$PROJECT/software/requirements-hf.lock" ;;
  download) python -u scripts/acquire.py ;;
  stage)
    mkdir -p "$NVME/models/Qwen3-8B"
    time rsync -ac --stats --exclude='.cache/' "$HDD/models/Qwen3-8B/" "$NVME/models/Qwen3-8B/"
    python -u experiments/01_functional_validation.py --verify-only ;;
  inspect)
    hostname; lscpu; taskset -pc $$
    if command -v numactl >/dev/null; then numactl --hardware; fi
    nvidia-smi -q; nvidia-smi topo -m; nvidia-smi nvlink -s
    python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())
print(torch.cuda.get_device_properties(0), torch.cuda.mem_get_info())
a = torch.ones((1024, 1024), dtype=torch.bfloat16, device="cuda")
if not torch.all(a @ a == 1024).item():
    raise RuntimeError("BF16 GEMM failed")
print("BF16 GEMM passed")
PY
    ;;
  *) exit 2 ;;
esac
