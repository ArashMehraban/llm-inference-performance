#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/3b-%j.out
#SBATCH --error=logs/slurm/3b-%j.err
set -eo pipefail
source "$SLURM_SUBMIT_DIR/study_ii/scripts/activate.sh"
[[ ${VIRTUAL_ENV:-} == "$venv" ]] || { echo "Run setup first" >&2; exit 1; }
cd "$PROJECT/study_ii"
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
python -Bu experiments/02_single_gpu_baseline.py
