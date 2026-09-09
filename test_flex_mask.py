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


if __name__ == "__main__":
    unittest.main()
