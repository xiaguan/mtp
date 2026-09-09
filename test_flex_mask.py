import unittest

import torch
from torch.nn.attention.flex_attention import create_mask

from training_utils import build_dflash_batch, dflash_mask_mod


class FlexMaskTest(unittest.TestCase):
    def test_mask_mod_matches_dense_dflash_mask(self) -> None:
        torch.manual_seed(0)
        block, sequence = 8, 70
        input_ids = torch.randint(5, 100, (2, sequence))
        anchors = torch.tensor([[3, 40, 60], [10, 11, 50]])
        _, _, dense, _ = build_dflash_batch(input_ids, anchors, block, 1)
        query_length = anchors.shape[1] * block
        flex = create_mask(
            dflash_mask_mod(anchors, sequence, block),
            2, 1, query_length, sequence + query_length, device="cpu",
        )
        self.assertTrue(torch.equal(flex, dense))

    def test_dense_mask_falls_back_to_sdpa(self) -> None:
        from types import SimpleNamespace
        from training_utils import dflash_flex_attention_forward
        torch.manual_seed(0)
        module = SimpleNamespace(num_key_value_groups=2, is_causal=False, training=False)
        q = torch.randn(1, 4, 6, 8); k = torch.randn(1, 2, 10, 8); v = torch.randn(1, 2, 10, 8)
        mask = torch.rand(1, 1, 6, 10) > 0.3
        mask[..., 0] = True
        out, _ = dflash_flex_attention_forward(module, q, k, v, mask, scaling=8**-0.5)
        kr, vr = k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
        ref = torch.nn.functional.scaled_dot_product_attention(q, kr, vr, attn_mask=mask)
        torch.testing.assert_close(out, ref.transpose(1, 2))


if __name__ == "__main__":
    unittest.main()
