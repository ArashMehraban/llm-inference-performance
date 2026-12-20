"""Experiment 3A. Single GPU smoke test, not a throughput benchmark."""
import argparse
import json
import os
from pathlib import Path
import socket
import time
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from inference.validation import verify, greedy, check_answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    project = Path(os.environ["PROJECT"])
    root = Path(os.environ["NVME"]) / "models/Qwen3-8B"
    configs = project / "configs"
    cfg = yaml.safe_load((project / "study_ii/configs/functional_validation.yaml").read_text())
    if args.verify_only:
        verify(root, configs / "qwen3-8b-manifest.json", cfg["revision"])
        print("Verified all five weight files")
        return
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected exactly one visible BF16 GPU")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    if "A100" not in name:
        raise RuntimeError(name)
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": cfg["prompt"]}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt", return_dict=False).to(device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print("Loading BF16 checkpoint from", root)
    start = time.perf_counter_ns()
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa").eval()
    torch.cuda.synchronize()
    load_s = (time.perf_counter_ns() - start) / 1e9
    resident = torch.cuda.memory_allocated()
    if model.config.model_type != "qwen3" or model.num_parameters() != cfg["parameters"]:
        raise RuntimeError("Wrong architecture or parameter count")
    if any(p.device != device or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError("Parameter placement or dtype mismatch")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    tokens = greedy(model, ids, cfg["max_new_tokens"])
    torch.cuda.synchronize()
    cold_s = (time.perf_counter_ns() - start) / 1e9
    repeat = greedy(model, ids, cfg["max_new_tokens"])
    answer = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
    same = torch.equal(tokens, repeat)
    passed = same and check_answer(answer, cfg["expected"])
    job = os.environ["SLURM_JOB_ID"]
    result = dict(config=cfg, job=job, host=socket.gethostname(), gpu=name,
                  affinity=sorted(os.sched_getaffinity(0)), torch=torch.__version__,
                  transformers=transformers.__version__, cuda=torch.version.cuda,
                  dtype="bf16", load_s=load_s, first_generate_s=cold_s,
                  allocated_after_load_bytes=resident,
                  generation_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  prompt_tokens=ids.size(1), output_ids=tokens.tolist(),
                  generated_tokens_including_eos=tokens.numel(), answer=answer,
                  repeated_ids_match=same, passed=passed)
    path = project / "results/raw" / f"3a-{job}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Answer: {answer!r}, repeat identical: {same}, result: {path}")
    if not passed:
        raise RuntimeError("Review the answer and repeated IDs before benchmarking")
    print("3A PASSED")


if __name__ == "__main__":
    main()
