"""Chunked output head: log-probabilities and argmax without materialising logits.

The draft supervises rows × 151,936 vocabulary logits per step; the dense path
(`lm_head` → `+ Markov transition` → `.float()` → `log_softmax` → gather) writes
several fp32 copies of a [32k, 152k] tensor per rank and dominated the step
(peak 166 GiB, ~45% of GPU time in element-wise kernels). Here the logits live
only chunk by chunk in bf16; the reductions run in one compiled kernel. The bf16
chunks are kept for the backward (10 GiB per rank at 32k rows) rather than
recomputed: the [rows, vocab] GEMM is ~25 TFLOP, the memory is cheap on GB300.

logits = hidden @ W^T (+ predecessor_embedding @ S^T)
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

CHUNK_ROWS = 2048  # 2048 × 151,936 bf16 logits = 593 MiB per chunk


def _chunk_stats(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(logsumexp, target logit, argmax) of one logits chunk, reductions in fp32."""
    values = logits.float()
    lse = torch.logsumexp(values, dim=-1)
    picked = values.gather(-1, targets[:, None]).squeeze(-1)
    return lse, picked, values.argmax(dim=-1)


def _chunk_grad(
    logits: torch.Tensor,
    lse: torch.Tensor,
    targets: torch.Tensor,
    upstream: torch.Tensor,
) -> torch.Tensor:
    """d(upstream · logprob[target]) / d logits = upstream · (onehot − softmax), in bf16."""
    softmax = torch.exp(logits.float() - lse[:, None])
    onehot = F.one_hot(targets, logits.shape[-1]).to(softmax.dtype)
    return ((onehot - softmax) * upstream[:, None]).to(logits.dtype)


@functools.cache
def _compiled(function):
    return torch.compile(function, dynamic=True)


def _run(function, *tensors: torch.Tensor):
    """Compiled on CUDA, eager elsewhere (tests run on CPU)."""
    return (_compiled(function) if tensors[0].is_cuda else function)(*tensors)


def _chunks(rows: int) -> list[slice]:
    return [slice(start, min(start + CHUNK_ROWS, rows)) for start in range(0, rows, CHUNK_ROWS)]


def _logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    predecessor: torch.Tensor | None,
    transition: torch.Tensor | None,
) -> torch.Tensor:
    if predecessor is None or transition is None:
        return hidden @ weight.T
    return torch.addmm(predecessor @ transition.T, hidden, weight.T)


class _ChunkedLogProb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, predecessor, transition, targets):
        rows = hidden.shape[0]
        lse = hidden.new_empty(rows, dtype=torch.float32)
        picked = hidden.new_empty(rows, dtype=torch.float32)
        argmax = targets.new_empty(rows)
        keep = ctx.needs_input_grad[0] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        chunks = []
        for part in _chunks(rows):
            logits = _logits(
                hidden[part],
                weight,
                None if predecessor is None else predecessor[part],
                transition,
            )
            lse[part], picked[part], argmax[part] = _run(_chunk_stats, logits, targets[part])
            if keep:
                chunks.append(logits)
        ctx.save_for_backward(hidden, weight, predecessor, transition, targets, lse, *chunks)
        ctx.mark_non_differentiable(argmax)
        return picked - lse, argmax

    @staticmethod
    def backward(ctx, upstream, _argmax_grad):
        hidden, weight, predecessor, transition, targets, lse, *chunks = ctx.saved_tensors
        need_hidden, need_weight, need_predecessor, need_transition, _ = ctx.needs_input_grad
        grad_hidden = torch.zeros_like(hidden) if need_hidden else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
        grad_predecessor = (
            torch.zeros_like(predecessor) if need_predecessor and predecessor is not None else None
        )
        grad_transition = (
            torch.zeros_like(transition, dtype=torch.float32)
            if need_transition and transition is not None
            else None
        )
        for part, logits in zip(_chunks(hidden.shape[0]), chunks, strict=True):
            predecessor_part = None if predecessor is None else predecessor[part]
            grad_logits = _run(_chunk_grad, logits, lse[part], targets[part], upstream[part])
            if grad_hidden is not None:
                grad_hidden[part] = grad_logits @ weight
            if grad_weight is not None:
                grad_weight += (grad_logits.T @ hidden[part]).float()
            if grad_predecessor is not None:
                grad_predecessor[part] = grad_logits @ transition
            if grad_transition is not None:
                grad_transition += (grad_logits.T @ predecessor_part).float()
        return (
            grad_hidden,
            None if grad_weight is None else grad_weight.to(weight.dtype),
            grad_predecessor,
            None if grad_transition is None else grad_transition.to(transition.dtype),
            None,
        )


def chunked_log_prob(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    predecessor: torch.Tensor | None = None,
    transition: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row log p(target) (fp32, differentiable) and teacher-forced argmax.

    hidden [N, H] · weight [V, H] (+ predecessor [N, R] · transition [V, R]).
    """
    if hidden.ndim != 2 or targets.shape != hidden.shape[:1]:
        raise ValueError("expects hidden [rows, hidden] and targets [rows]")
    return _ChunkedLogProb.apply(hidden, weight, predecessor, transition, targets)


@torch.no_grad()
def chunked_stats(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-grad (log p(target), argmax) for metric material such as target confidence."""
    logprob, argmax = chunked_log_prob(hidden, weight, targets)
    return logprob, argmax


@torch.no_grad()
def markov_greedy_path(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
) -> torch.Tensor:
    """Sequential greedy decode through the Markov correction; hidden is [A, positions, H]."""
    previous = anchor_ids
    selected = []
    for position in range(hidden.shape[1]):
        corrected = torch.addmm(
            F.embedding(previous, predecessor_codebook) @ successor_codebook.T,
            hidden[:, position],
            weight.T,
        )
        previous = corrected.argmax(dim=-1)
        selected.append(previous)
    return torch.stack(selected, dim=-1)
