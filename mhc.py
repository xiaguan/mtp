"""Manifold-Constrained Hyper-Connections (mHC), arXiv:2512.24880.

Faithful reimplementation of the paper's formulation (DeepSeek released no
official code; the LaTeX source is the reference):

    x_{l+1} = H_res x_l + H_post^T F(H_pre x_l)         x_l in R^{n x C}

Coefficients are per-token and computed from the flattened stream:

    x' = RMSNorm(vec(x_l))                               vec in R^{nC}
    H~ = alpha * (x' phi) + b                            plain linear, no tanh
    H_pre = sigmoid(H~_pre), H_post = 2 sigmoid(H~_post)
    H_res = SinkhornKnopp(exp(H~_res), t_max=20)         col-then-row normalize

Initialisation makes the wrapped network exactly equal to the plain-residual
baseline: phi is zero (so coefficients equal their biases), b_pre gives a
uniform 1/n read, b_post gives a unit write, and because every stream then
receives identical writes all streams stay identical, so any doubly stochastic
H_res is a no-op. Streams are seeded by replicating the input and collapsed by
averaging, which at that point is the identity.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def sinkhorn_knopp(logits: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    """Project [..., n, n] logits onto the Birkhoff polytope (paper Eq. 12).

    Runs the paper's exp-then-normalise iteration in log domain (subtracting
    logsumexp is exactly dividing by the sum), which stays finite and exactly
    normalised for any logit scale — the naive form overflows exp() once the
    trained logits grow past the fp32 range.
    """
    log_matrix = logits
    for _ in range(iterations):
        log_matrix = log_matrix - log_matrix.logsumexp(dim=-2, keepdim=True)
        log_matrix = log_matrix - log_matrix.logsumexp(dim=-1, keepdim=True)
    return log_matrix.exp()


class MHCConnection(nn.Module):
    """One mHC unit governing a single sublayer's residual connection."""

    def __init__(
        self,
        hidden_size: int,
        streams: int = 4,
        sinkhorn_iterations: int = 20,
        res_bias_diagonal: float = 3.0,
    ) -> None:
        super().__init__()
        assert streams >= 2
        self.streams = streams
        self.sinkhorn_iterations = sinkhorn_iterations
        n = streams
        self.phi = nn.Linear(n * hidden_size, n * n + 2 * n, bias=False)
        nn.init.zeros_(self.phi.weight)
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))
        self.bias_pre = nn.Parameter(
            torch.full((n,), -math.log(n - 1.0))  # sigmoid^-1(1/n)
        )
        self.bias_post = nn.Parameter(torch.zeros(n))  # 2*sigmoid(0) = 1
        self.bias_res = nn.Parameter(res_bias_diagonal * torch.eye(n))

    def coefficients(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """streams: [B, T, n, C] -> (H_pre [B,T,n], H_post [B,T,n], H_res [B,T,n,n])."""
        assert streams.ndim == 4 and streams.shape[2] == self.streams
        n = self.streams
        flat = streams.flatten(-2).float()
        normed = flat * torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        projected = normed @ self.phi.weight.float().t()
        raw_pre, raw_post, raw_res = projected.split([n, n, n * n], dim=-1)
        h_pre = torch.sigmoid(self.alpha_pre * raw_pre + self.bias_pre)
        h_post = 2.0 * torch.sigmoid(self.alpha_post * raw_post + self.bias_post)
        res_logits = self.alpha_res * raw_res.unflatten(-1, (n, n)) + self.bias_res
        h_res = sinkhorn_knopp(res_logits, self.sinkhorn_iterations)
        return h_pre, h_post, h_res

    def read(self, streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        """[B,T,n,C] x [B,T,n] -> [B,T,C]"""
        return torch.einsum(
            "btnc,btn->btc", streams, h_pre.to(streams.dtype)
        )

    def merge(
        self,
        streams: torch.Tensor,
        sublayer_output: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """H_res @ streams + H_post^T outer sublayer_output, all [B,T,...]."""
        mixed = torch.einsum("btmn,btnc->btmc", h_res.to(streams.dtype), streams)
        written = h_post.to(streams.dtype).unsqueeze(-1) * sublayer_output.unsqueeze(-2)
        return mixed + written


def expand_streams(hidden_states: torch.Tensor, streams: int) -> torch.Tensor:
    """[B,T,C] -> [B,T,n,C] by replication (HC entry convention)."""
    return hidden_states.unsqueeze(-2).expand(
        *hidden_states.shape[:-1], streams, hidden_states.shape[-1]
    )


def collapse_streams(streams: torch.Tensor) -> torch.Tensor:
    """[B,T,n,C] -> [B,T,C]; mean keeps init-time equivalence with the baseline."""
    return streams.mean(dim=-2)


class MHCConvDecoderLayer(nn.Module):
    """ConvDecoderLayer with both residual connections replaced by mHC.

    Holds the original ConvDecoderLayer as `inner` (composition, so this module
    does not import architectures.py). The stream tensor [B,T,n,C] flows between
    wrapped layers; the first layer expands the [B,T,C] input and the last one
    collapses back so the surrounding DFlash model code is untouched.
    """

    def __init__(
        self,
        inner: nn.Module,
        streams: int = 4,
        expand_input: bool = False,
        collapse_output: bool = False,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.expand_input = expand_input
        self.collapse_output = collapse_output
        self.mhc_attention = MHCConnection(inner.hidden_size, streams)
        self.mhc_mlp = MHCConnection(inner.hidden_size, streams)

    def forward(
        self,
        target_hidden: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        inner = self.inner
        if self.expand_input:
            hidden_states = expand_streams(hidden_states, self.mhc_attention.streams)
        assert hidden_states.ndim == 4

        h_pre, h_post, h_res = self.mhc_attention.coefficients(hidden_states)
        sublayer = inner.input_layernorm(self.mhc_attention.read(hidden_states, h_pre))
        sublayer, attention_dynamic = inner.attention_conv.prepare(
            sublayer, inner.block_size
        )
        sublayer = inner.self_attn(
            hidden_states=sublayer,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        sublayer = inner.attention_conv.finish(
            sublayer, attention_dynamic, inner.block_size
        )
        hidden_states = self.mhc_attention.merge(hidden_states, sublayer, h_post, h_res)

        h_pre, h_post, h_res = self.mhc_mlp.coefficients(hidden_states)
        sublayer = inner.post_attention_layernorm(
            self.mhc_mlp.read(hidden_states, h_pre)
        )
        sublayer, mlp_dynamic = inner.mlp_conv.prepare(sublayer, inner.block_size)
        sublayer = inner.mlp(sublayer)
        sublayer = inner.mlp_conv.finish(sublayer, mlp_dynamic, inner.block_size)
        hidden_states = self.mhc_mlp.merge(hidden_states, sublayer, h_post, h_res)

        if self.collapse_output:
            hidden_states = collapse_streams(hidden_states)
        return hidden_states


def wrap_mhc(draft: nn.Module, streams: int = 4) -> None:
    """Replace every (already conv-wrapped) draft layer with its mHC version."""
    reference = next(draft.parameters())
    last = len(draft.layers) - 1
    wrapped = []
    for index, layer in enumerate(draft.layers):
        mhc_layer = MHCConvDecoderLayer(
            layer,
            streams=streams,
            expand_input=index == 0,
            collapse_output=index == last,
        )
        # mHC coefficient parameters stay fp32; only move to the right device.
        mhc_layer.mhc_attention.to(reference.device)
        mhc_layer.mhc_mlp.to(reference.device)
        wrapped.append(mhc_layer)
    draft.layers = nn.ModuleList(wrapped)
