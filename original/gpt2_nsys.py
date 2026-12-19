
import argparse
import time

import torch

from torch.cuda import nvtx, profiler

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


class ForwardAnnotation:

    def __init__(self):

        self.step = 0

    def reset(self) -> None:

        self.step = 0

    def before_forward(self, module, args) -> None:

        if self.step == 0:

            nvtx.range_push("PREFILL")

        else:

            nvtx.range_push(
                f"DECODE_{self.step:03d}"
            )

    def after_forward(self, module, args, output) -> None:

        nvtx.range_pop()

        self.step += 1


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--input-tokens",
        type=int,
        default=7
    )

    parser.add_argument(
        "--output-tokens",
        type=int,
        default=50
    )

    parser.add_argument(
        "--precision",
        choices=["FP32", "FP16", "BF16"],
        default="FP16"
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    torch.set_float32_matmul_precision("highest")

    dtype_map = {
        "FP32": torch.float32,
        "FP16": torch.float16,
        "BF16": torch.bfloat16
    }

    device = torch.device("cuda:0")

    model_id = "openai-community/gpt2"

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype_map[args.precision],
        local_files_only=True
    )

    model.to(device)

    model.eval()

    query = "What's the meaning of life?"

    base_ids = tokenizer(
        query,
        return_tensors="pt"
    )["input_ids"]

    repetitions = (
        args.input_tokens + base_ids.shape[1] - 1
    ) // base_ids.shape[1]

    input_ids = base_ids.repeat(
        args.batch_size,
        repetitions
    )[:, :args.input_tokens].contiguous().to(device)

    attention_mask = torch.ones_like(input_ids)

    generation_options = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "min_new_tokens": args.output_tokens,
        "max_new_tokens": args.output_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id
    }

    # Warm up before enabling profiling.

    with torch.inference_mode():

        for i in range(3):

            model.generate(**generation_options)

    torch.cuda.synchronize()

    annotation = ForwardAnnotation()

    pre_hook = model.register_forward_pre_hook(
        annotation.before_forward
    )

    post_hook = model.register_forward_hook(
        annotation.after_forward
    )

    annotation.reset()

    torch.cuda.reset_peak_memory_stats()

    print("GPU:", torch.cuda.get_device_name(0))

    print("Precision:", args.precision)

    print("Input shape:", input_ids.shape)

    print("Output tokens:", args.output_tokens)

    # Begin the profiling capture.

    profiler.start()

    start = time.perf_counter()

    with nvtx.range("LLM_GENERATION"):

        with torch.inference_mode():

            output_ids = model.generate(
                **generation_options
            )

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    profiler.stop()

    pre_hook.remove()

    post_hook.remove()

    generated_tokens = (
        output_ids.shape[1] - args.input_tokens
    ) * args.batch_size

    print("Forward passes:", annotation.step)

    print("Generated tokens:", generated_tokens)

    print(f"Generation time: {elapsed * 1000:.3f} ms")

    print(
        f"Throughput: "
        f"{generated_tokens / elapsed:.3f} tokens/s"
    )

    print(
        f"Peak allocated GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 1024**2:.3f} MiB"
    )


if __name__ == "__main__":

    main()
