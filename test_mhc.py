import unittest

import torch
from torch import nn

from architectures import ConvDecoderLayer
from mhc import MHCConnection, MHCConvDecoderLayer, sinkhorn_knopp, wrap_mhc


class DummyAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states=None, target_hidden=None, **kwargs):
        return (self.projection(hidden_states) + 0.1 * target_hidden, None)


class DummyDraftLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.self_attn = DummyAttention(hidden_size)
        self.mlp = nn.Linear(hidden_size, hidden_size, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)


def build_stack(hidden_size: int, layers: int, block_size: int) -> nn.ModuleList:
    torch.manual_seed(7)
    return nn.ModuleList(
        [
            ConvDecoderLayer(DummyDraftLayer(hidden_size), block_size, (0, 1))
            for _ in range(layers)
        ]
    )


class SinkhornTest(unittest.TestCase):
    def test_output_is_doubly_stochastic(self) -> None:
        logits = torch.randn(5, 3, 4, 4) * 3
        matrix = sinkhorn_knopp(logits, iterations=20)
        # The iteration ends on row normalisation, so rows are exact; columns
        # carry the residual convergence error of the truncated iteration.
        torch.testing.assert_close(
            matrix.sum(dim=-1), torch.ones(5, 3, 4), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(
            matrix.sum(dim=-2), torch.ones(5, 3, 4), atol=0.05, rtol=0
        )
        self.assertTrue((matrix >= 0).all())

    def test_diagonal_bias_is_near_identity(self) -> None:
        matrix = sinkhorn_knopp(3.0 * torch.eye(4))
        self.assertGreater(matrix.diagonal().min().item(), 0.8)

    def test_extreme_logits_stay_finite_through_backward(self) -> None:
        logits = (torch.randn(3, 4, 4) * 300).requires_grad_()
        matrix = sinkhorn_knopp(logits)
        self.assertTrue(matrix.isfinite().all())
        torch.testing.assert_close(
            matrix.sum(dim=-1), torch.ones(3, 4), atol=1e-4, rtol=0
        )
        matrix.square().sum().backward()
        self.assertTrue(logits.grad.isfinite().all())


class MHCEquivalenceTest(unittest.TestCase):
    def test_initial_forward_matches_plain_residual(self) -> None:
        hidden, layers, block = 16, 3, 4
        stack = build_stack(hidden, layers, block)
        inputs = torch.randn(2, 8, hidden)
        target_hidden = torch.randn(2, 8, hidden)

        baseline = inputs
        for layer in stack:
            baseline = layer(hidden_states=baseline, target_hidden=target_hidden)

        class Holder(nn.Module):
            def __init__(self, inner_layers):
                super().__init__()
                self.layers = inner_layers

        holder = Holder(stack)
        wrap_mhc(holder)
        mhc_out = inputs
        for layer in holder.layers:
            mhc_out = layer(hidden_states=mhc_out, target_hidden=target_hidden)

        torch.testing.assert_close(mhc_out, baseline, atol=1e-5, rtol=1e-5)

    def test_gradients_reach_mhc_parameters(self) -> None:
        hidden, block = 16, 4
        layer = MHCConvDecoderLayer(
            ConvDecoderLayer(DummyDraftLayer(hidden), block, (0, 1)),
            expand_input=True,
            collapse_output=True,
        )
        inputs = torch.randn(2, 8, hidden)
        target_hidden = torch.randn(2, 8, hidden)
        out = layer(hidden_states=inputs, target_hidden=target_hidden)
        out.square().mean().backward()
        for name, parameter in layer.named_parameters():
            if name.startswith("mhc_"):
                self.assertIsNotNone(parameter.grad, name)
        self.assertGreater(layer.mhc_attention.phi.weight.grad.abs().sum().item(), 0)

    def test_coefficients_shapes_and_ranges(self) -> None:
        connection = MHCConnection(16, streams=4)
        with torch.no_grad():
            connection.phi.weight.normal_()
        streams = torch.randn(2, 8, 4, 16)
        h_pre, h_post, h_res = connection.coefficients(streams)
        self.assertEqual(h_pre.shape, (2, 8, 4))
        self.assertEqual(h_post.shape, (2, 8, 4))
        self.assertEqual(h_res.shape, (2, 8, 4, 4))
        self.assertTrue((h_pre > 0).all() and (h_pre < 1).all())
        self.assertTrue((h_post > 0).all() and (h_post < 2).all())
        torch.testing.assert_close(
            h_res.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-4, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
