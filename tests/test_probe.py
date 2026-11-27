import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run import probe_scores


class ProbeTests(unittest.TestCase):
    def test_linear_and_relu_formula_against_hand_values(self):
        linear = {"output.weight": torch.tensor([[1.0, -2.0]]), "output.bias": torch.tensor([0.25])}
        self.assertAlmostEqual(float(probe_scores([[3, 1]], linear)[0]), 1 / (1 + math.exp(-1.25)), places=6)
        mlp = {"hidden.weight": torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), "hidden.bias": torch.zeros(2), "output.weight": torch.tensor([[2.0, -3.0]]), "output.bias": torch.tensor([0.5])}
        np.testing.assert_allclose(probe_scores([[3, 1], [1, 3]], mlp), [1 / (1 + math.exp(-4.5)), 1 / (1 + math.exp(5.5))], atol=1e-7)

    def test_decoder_and_lm_hidden_state_parity_on_tiny_authored_model(self):
        torch.manual_seed(19)
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
        ids = torch.tensor([[4, 5, 6]])
        with torch.inference_mode():
            complete = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[-1]
            decoder = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
            torch.testing.assert_close(complete, decoder, atol=0, rtol=0)
            right = model.base_model(input_ids=torch.tensor([[4, 5, 6, 0, 0]]), use_cache=False).last_hidden_state[:, 2]
            left = model.base_model(input_ids=torch.tensor([[0, 0, 4, 5, 6]]), attention_mask=torch.tensor([[0, 0, 1, 1, 1]]), position_ids=torch.tensor([[0, 0, 0, 1, 2]]), use_cache=False).last_hidden_state[:, -1]
        torch.testing.assert_close(right, decoder[:, -1], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(left, decoder[:, -1], atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
