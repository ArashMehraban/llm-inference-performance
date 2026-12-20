"""Unpadded single-sequence greedy inference with a dynamic KV cache."""
from typing import Any
import torch



def validate(ids: torch.Tensor, count: int) -> None:
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel() or count < 1:
        raise ValueError("Expected one nonempty prompt and positive output length")


@torch.inference_mode()
def reference(model: Any, ids: torch.Tensor, count: int) -> torch.Tensor:
    validate(ids, count)
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=count, use_cache=True, eos_token_id=None,
                            num_beams=1, do_sample=False, temperature=1.0,
                            top_k=50, top_p=1.0)
    return output[:, ids.size(1):]


@torch.inference_mode()
def manual(model: Any, ids: torch.Tensor, count: int,
           events: list | None = None) -> tuple[torch.Tensor, Any]:
    validate(ids, count)
    tokens = ids.new_empty((1, count))
    cache = None
    inputs = ids
    if events is not None:
        events[0].record()
    for i in range(count):
        result = model(input_ids=inputs, past_key_values=cache, use_cache=True,
                       logits_to_keep=1, return_dict=True)
        cache = result.past_key_values
        inputs = tokens[:, i:i+1]
        torch.argmax(result.logits[:, -1, :], dim=-1, keepdim=True, out=inputs)
        del result
        if events is not None:
            events[i+1].record()
    return tokens, cache


def cache_stats(cache: Any) -> tuple[int, int]:
    size = sum(t.numel() * t.element_size() for layer in cache.layers
               for t in (layer.keys, layer.values))
    return int(cache.get_seq_length()), size
