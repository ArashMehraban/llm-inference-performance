import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from inference.validation import greedy, check_answer


class TestGeneration(unittest.TestCase):
    def test_cache_and_prompt_boundary(self):
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=1, head_dim=8, pad_token_id=0,
                             eos_token_id=None, bos_token_id=1)
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.tensor([[1, 7, 9]])
        cached = greedy(model, ids, 5)
        self.assertEqual(cached.shape, (5,))
        self.assertTrue(torch.equal(cached, greedy(model, ids, 5, False)))
        self.assertTrue(torch.equal(cached, greedy(model, ids, 5)))
        with self.assertRaises(ValueError):
            greedy(model, ids.expand(2, -1), 5)

    def test_answer(self):
        self.assertTrue(check_answer(" 323\n", "323"))
        self.assertFalse(check_answer("1323", "323"))
        self.assertFalse(check_answer("", "323"))
