# Source from a Delta batch job submitted in the project root.
module load cray-python/3.12.12
export PROJECT="${SLURM_SUBMIT_DIR:?Submit from the Delta project root}"
base="${PROJECT#/projects/}"
[[ $base != "$PROJECT" && $base == */"$USER"/llm-inference ]] || return 1
export HDD="/work/hdd/$base" NVME="/work/nvme/$base"
export HF_HOME="$NVME/cache/huggingface" PIP_CACHE_DIR="$NVME/cache/pip"
export HF_HUB_CACHE="$HF_HOME/hub" TORCH_HOME="$NVME/cache/torch"
export TRITON_CACHE_DIR="$NVME/cache/triton" PYTHONNOUSERSITE=1
venv="$PROJECT/software/venv-hf"
if [[ -f "$venv/bin/activate" ]]; then source "$venv/bin/activate"; fi
