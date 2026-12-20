import unittest
from unittest.mock import patch
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from inference.decode import manual, reference, cache_stats
from inference.validation import greedy


class TestLoop(unittest.TestCase):
    def test_cache_growth_and_eos(self):
        torch.manual_seed(17)
        cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=1, head_dim=8, pad_token_id=0,
                          bos_token_id=1, eos_token_id=2)
        model = Qwen3ForCausalLM(cfg).eval()
        ids = torch.tensor([[1, 6, 7]])
        model.generation_config.do_sample = True
        model.generation_config.eos_token_id = manual(model, ids, 1)[0].item()
        with patch("torch.multinomial", side_effect=AssertionError("sampling")):
            self.assertEqual(greedy(model, ids, 4).numel(), 1)
            for length in (1, 8, 128):
                x = ids if length < 128 else torch.arange(128)[None, :] % 64
                actual, cache = manual(model, x, length)
                self.assertTrue(torch.equal(actual, reference(model, x, length)))
                stored = x.size(1) + length - 1
                self.assertEqual(cache_stats(cache), (stored, stored * 2 * 2 * 8 * 4))
        with self.assertRaises(ValueError):
            manual(model, ids, 0)
