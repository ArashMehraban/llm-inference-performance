#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/3a-%j.out
#SBATCH --error=logs/slurm/3a-%j.err
set -eo pipefail
source "$SLURM_SUBMIT_DIR/study_ii/scripts/activate.sh"
[[ ${VIRTUAL_ENV:-} == "$venv" ]] || { echo "Run setup first" >&2; exit 1; }
cd "$PROJECT/study_ii"
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
case "$1" in
  cpu)
    python -B -m unittest discover -s tests -v
    python -Bu experiments/01_functional_validation.py --verify-only
    ;;
  gpu)
    python -Bu experiments/01_functional_validation.py
    ;;
  *) exit 2 ;;
esac
