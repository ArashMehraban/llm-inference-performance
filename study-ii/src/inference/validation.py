"""Functional checks shared by the Delta runner and CPU tests."""
from pathlib import Path
from typing import Any
import hashlib
import json
import torch



def verify(root: Path, manifest: Path, revision: str) -> None:
    data = json.loads(manifest.read_text())
    if data["repository"] != "Qwen/Qwen3-8B" or data["revision"] != revision:
        raise ValueError("Unexpected model revision or repository")
    files = data["sha256"]
    index = json.loads((root / "model.safetensors.index.json").read_text())
    if len(files) != 5 or set(files) != set(index["weight_map"].values()):
        raise ValueError("Unexpected shard set")
    for name, digest in files.items():
        if Path(name).name != name:
            raise ValueError(name)
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")


@torch.inference_mode()
def greedy(model: Any, ids: torch.Tensor, limit: int, cache: bool = True) -> torch.Tensor:
    if ids.ndim != 2 or ids.shape[0] != 1 or not 1 <= limit <= 128:
        raise ValueError("Expected one prompt and 1–128 new tokens")
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=limit, use_cache=cache,
                            num_beams=1, do_sample=False, temperature=1.0,
                            top_k=50, top_p=1.0)
    return output[0, ids.size(1):]


def check_answer(answer: str, expected: str) -> bool:
    return bool(answer.strip()) and answer.strip() == expected
