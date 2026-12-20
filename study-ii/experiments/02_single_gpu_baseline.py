"""3B. One synthetic sequence. No server, tokenizer or queue in timings."""
import json
import os
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM
from inference.decode import manual, reference, cache_stats


@torch.inference_mode()
def main() -> None:
    project = Path(os.environ["PROJECT"])
    cfg = yaml.safe_load(Path("configs/3b.yaml").read_text())
    revision = yaml.safe_load(Path("configs/functional_validation.yaml").read_text())["revision"]
    manifest = json.loads((project/"configs/qwen3-8b-manifest.json").read_text())
    if manifest["revision"] != revision or torch.cuda.device_count() != 1:
        raise RuntimeError("Check verified checkpoint and GPU allocation")
    gpu = torch.cuda.get_device_name(0)
    if "A100" not in gpu or not torch.cuda.is_bf16_supported():
        raise RuntimeError(gpu)
    job = os.environ["SLURM_JOB_ID"]
    path = project / f"results/raw/3b-{job}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    p, n = cfg["prompt_length"], cfg["new_tokens"]
    if p < 1 or n < 2 or cfg["warmups"] < 1 or cfg["repeats"] < 1:
        raise ValueError(cfg)
    rng = torch.Generator().manual_seed(cfg["seed"])
    ids = torch.randint(1000, 30000, (1, p), generator=rng).cuda()
    model = AutoModelForCausalLM.from_pretrained(
        Path(os.environ["NVME"])/"models/Qwen3-8B", local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
    if model.num_parameters() != 8190735360 or any(
            not t.is_cuda or t.dtype != torch.bfloat16 for t in model.parameters()):
        raise RuntimeError("Unexpected checkpoint or placement")
    torch.cuda.synchronize()
    start = perf_counter_ns()
    first, cache = manual(model, ids, n)
    torch.cuda.synchronize()
    cold_ms = (perf_counter_ns()-start)/1e6
    length, size = cache_stats(cache)
    del cache
    ref = reference(model, ids, n)
    report = dict(config=cfg, job=job, revision=revision, gpu=gpu, host=socket.gethostname(),
                  partition=os.environ.get("SLURM_JOB_PARTITION"), affinity=sorted(os.sched_getaffinity(0)),
                  torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                  dtype="bf16", attention="sdpa", input_ids=ids.tolist(), manual_ids=first.tolist(),
                  reference_ids=ref.tolist(), cold_manual_ms=cold_ms, cache_tokens=length,
                  cache_bytes=size, passed=False, runs=[])
    path.write_text(json.dumps(report, indent=2))
    if not torch.equal(first, ref) or (length, size) != (p+n-1, (p+n-1)*147456):
        raise RuntimeError("Token or cache mismatch. Inspect JSON before benchmarking.")
    del first
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n+1)]
    for _ in range(cfg["warmups"]):
        manual(model, ids, n, events)
    torch.cuda.synchronize()
    for _ in range(cfg["repeats"]):
        # Separate TTFT trial so no synchronization interrupts the full loop.
        torch.cuda.synchronize()
        start = perf_counter_ns()
        one, cache = manual(model, ids, 1)
        one_id = one.item()
        ttft_ms = (perf_counter_ns()-start)/1e6
        del one, cache
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        tokens, cache = manual(model, ids, n, events)
        torch.cuda.synchronize()
        wall = (perf_counter_ns()-start)/1e6
        intervals = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        decode_ms = sum(intervals[1:])
        if one_id != ref[0, 0].item() or not torch.equal(tokens, ref):
            raise RuntimeError("Warm-up reference mismatch in measured trial")
        report["runs"].append(dict(wall_ms=wall, ttft_host_ms=ttft_ms,
            prefill_and_argmax_ms=intervals[0], decode_ms=intervals[1:],
            tpot_ms=decode_ms/(n-1), output_tokens_s=1000*n/wall,
            effective_weight_GB_s=16.38147072*(n-1)*1000/decode_ms,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del tokens, cache
    report["medians"] = {k: median(row[k] for row in report["runs"])
                         for k in report["runs"][0] if k != "decode_ms"}
    report["passed"] = True
    path.write_text(json.dumps(report, indent=2))
    print("3B PASSED", report["medians"])


if __name__ == "__main__":
    main()
