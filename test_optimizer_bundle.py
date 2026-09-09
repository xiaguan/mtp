import unittest

import torch

from train_distributed import rewarmup_factor
from train_experiment import build_optimizer, is_lookup_table


class Toy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.predecessor_codebook = torch.nn.Parameter(
            torch.randn(64, 8, dtype=torch.bfloat16)
        )
        self.scale = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))


class OptimizerBundleTest(unittest.TestCase):
    def test_codebooks_and_vectors_take_adamw(self) -> None:
        toy = Toy()
        bundle = build_optimizer(toy, 1e-3)
        muon, adamw = bundle.optimizers
        self.assertIsInstance(muon, torch.optim.Muon)
        self.assertIsInstance(adamw, torch.optim.AdamW)
        self.assertEqual([p.shape for p in muon.param_groups[0]["params"]], [(16, 16)])
        self.assertEqual(
            sorted(tuple(p.shape) for p in adamw.param_groups[0]["params"]),
            [(16,), (64, 8)],
        )
        self.assertTrue(is_lookup_table("markov_head.successor_codebook"))
        self.assertFalse(is_lookup_table("fc.weight"))

    def test_masters_are_fp32_and_written_back(self) -> None:
        toy = Toy()
        bundle = build_optimizer(toy, 1e-3)
        for parameter, master in bundle.pairs:
            self.assertEqual(master.dtype, torch.float32)
            self.assertEqual(parameter.dtype, torch.bfloat16)
            torch.testing.assert_close(master.to(torch.bfloat16), parameter)
        toy.dense.weight.grad = torch.ones_like(toy.dense.weight)
        toy.scale.grad = torch.ones_like(toy.scale)
        toy.predecessor_codebook.grad = torch.zeros_like(toy.predecessor_codebook)
        bundle.step()
        for parameter, master in bundle.pairs:
            torch.testing.assert_close(master.to(torch.bfloat16), parameter)

    def test_small_updates_accumulate_below_bf16_resolution(self) -> None:
        # A per-step move of 1e-4 on weights near 1.0 is far below the bf16 ulp
        # (7.8e-3): stepping bf16 directly would never change the weight.
        toy = Toy()
        with torch.no_grad():
            toy.scale.fill_(1.0)
        bundle = build_optimizer(toy, 1e-4)
        before = toy.scale.detach().clone()
        for _ in range(200):
            bundle.zero_grad()
            toy.scale.grad = torch.ones_like(toy.scale)
            toy.dense.weight.grad = torch.zeros_like(toy.dense.weight)
            toy.predecessor_codebook.grad = torch.zeros_like(toy.predecessor_codebook)
            bundle.step()
        self.assertFalse(torch.equal(before, toy.scale.detach()))
        # bf16 parameter mirrors the fp32 master at every step
        torch.testing.assert_close(
            dict(bundle.pairs)[toy.scale].to(torch.bfloat16), toy.scale.detach()
        )

    def test_state_dict_roundtrip_and_reset(self) -> None:
        toy = Toy()
        bundle = build_optimizer(toy, 1e-3)
        toy.dense.weight.grad = torch.ones_like(toy.dense.weight)
        toy.scale.grad = torch.ones_like(toy.scale)
        toy.predecessor_codebook.grad = torch.ones_like(toy.predecessor_codebook)
        bundle.step()
        state = bundle.state_dict()
        fresh_toy = Toy()
        fresh_toy.load_state_dict(toy.state_dict())
        fresh = build_optimizer(fresh_toy, 1e-3)
        fresh.load_state_dict(state)
        for (_, a), (_, b) in zip(bundle.pairs, fresh.pairs, strict=True):
            torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            fresh.load_state_dict([{}, {}])  # pre-master checkpoint format
        with torch.no_grad():
            fresh_toy.scale.fill_(3.0)
        fresh.reset_masters()
        torch.testing.assert_close(
            dict(fresh.pairs)[fresh_toy.scale], torch.full((16,), 3.0)
        )


class RewarmupTest(unittest.TestCase):
    def test_ramp(self) -> None:
        self.assertEqual(rewarmup_factor(5, 0, 0), 1.0)
        self.assertAlmostEqual(rewarmup_factor(101, 100, 200), 0.005)
        self.assertEqual(rewarmup_factor(300, 100, 200), 1.0)
        self.assertEqual(rewarmup_factor(900, 100, 200), 1.0)


if __name__ == "__main__":
    unittest.main()
