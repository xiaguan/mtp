from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from architectures import configure_architecture
from fused_head import chunked_log_prob, chunked_stats, markov_greedy_path
from training_utils import (
    build_dflash_batch,
    dflash_block_mask,
    capture_parameter_snapshot,
    gradient_norms,
    parameter_update_metrics,
    parse_args,
    rows,
    tokenize_last_answer,
    validate_args,
)


@torch.no_grad()
def target_features(
    target: torch.nn.Module, input_ids: torch.Tensor, layer_ids: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (tapped features, final post-norm hidden) — both detached."""
    output = target.model(
        input_ids=input_ids,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    features = torch.cat(
        [output.hidden_states[layer_id + 1] for layer_id in layer_ids], dim=-1
    ).detach()
    return features, output.hidden_states[-1].detach()


@dataclass(frozen=True)
class LossOutput:
    objective: torch.Tensor
    plain_ce: torch.Tensor
    pal_loss: torch.Tensor
    proxy_acceptance_length: torch.Tensor
    position_ce: torch.Tensor
    position_accuracy: torch.Tensor
    greedy_acceptance_length: torch.Tensor
    full_block_rate: torch.Tensor
    acceptance_vs_target_top1: torch.Tensor
    target_confidence_mean: torch.Tensor
    selector_loss: torch.Tensor
    selector_candidate_recall: torch.Tensor
    selector_teacher_accuracy: torch.Tensor
    selector_path_acceptance_length: torch.Tensor


def proxy_acceptance_loss(
    correct_log_probabilities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PAL from per-position log p(target) [anchors, positions]: -log E[accepted length]."""
    prefix_log_probabilities = correct_log_probabilities.cumsum(dim=-1)
    log_proxy_acceptance = torch.logsumexp(
        torch.cat(
            (
                torch.zeros_like(prefix_log_probabilities[:, :1]),
                prefix_log_probabilities,
            ),
            dim=-1,
        ),
        dim=-1,
    )
    return -log_proxy_acceptance.mean(), log_proxy_acceptance.exp().mean()


def compute_loss(
    *,
    target: torch.nn.Module,
    draft: torch.nn.Module,
    input_ids: torch.Tensor,
    features: torch.Tensor,
    anchors: torch.Tensor,
    ngram_beta: float,
    loss_objective: str = "ce",
    draft_forward: torch.nn.Module | None = None,
    final_hidden: torch.Tensor | None = None,
    with_metrics: bool = True,
) -> LossOutput:
    """with_metrics=False skips the no-grad metric material (greedy path through
    the Markov head, target-model confidence/top-1): ~50 TFLOP of vocabulary
    GEMMs per rank that only the logged steps need. The objective is unchanged."""
    noise_ids, position_ids, attention_mask, block_tokens = build_dflash_batch(
        input_ids, anchors, draft.block_size, draft.mask_token_id
    )
    batch, anchors_per_sample = block_tokens.shape[:2]
    noise_embedding = target.model.embed_tokens(noise_ids)
    forward_model = draft if draft_forward is None else draft_forward
    if draft.config._attn_implementation == "dflash_flex":
        attention_mask = dflash_block_mask(
            anchors.to(input_ids.device), input_ids.shape[1], draft.block_size
        )
    hidden = forward_model(
        target_hidden=features,
        noise_embedding=noise_embedding,
        position_ids=position_ids,
        attention_mask=attention_mask,
        use_cache=False,
        is_causal=False,
    )
    hidden = hidden.view(batch, anchors_per_sample, draft.block_size, -1)[:, :, 1:, :]
    if hasattr(draft, "candidate_selector"):
        raise ValueError("selector experiments need the dense logits path, which was removed")
    positions_per_anchor = draft.block_size - 1
    target_ids = block_tokens[:, :, 1:].flatten(0, 1)
    anchor_ids = block_tokens[:, :, 0].flatten()
    hidden_rows = hidden.flatten(0, 2)
    head_weight = target.lm_head.weight
    if hasattr(draft, "markov_head"):
        teacher_predecessors = torch.cat(
            (anchor_ids[:, None], target_ids[:, :-1]), dim=-1
        )
        predecessor = F.embedding(
            teacher_predecessors.flatten(), draft.markov_head.predecessor_codebook
        )
        logprob, _ = chunked_log_prob(
            hidden_rows,
            head_weight,
            target_ids.flatten(),
            predecessor,
            draft.markov_head.successor_codebook,
        )
        predicted = (
            markov_greedy_path(
                hidden.flatten(0, 1),
                head_weight,
                anchor_ids,
                draft.markov_head.predecessor_codebook,
                draft.markov_head.successor_codebook,
            )
            if with_metrics
            else torch.full_like(target_ids, -1)
        )
    else:
        logprob, predicted = chunked_log_prob(hidden_rows, head_weight, target_ids.flatten())
        predicted = predicted.view_as(target_ids)
    correct_log_probabilities = logprob.view_as(target_ids)
    if final_hidden is not None and (with_metrics or loss_objective == "ce_pal_conf"):
        # Target-model view of the supervised positions: the recorded token at
        # anchor+j is predicted by the target from position anchor+j-1. All of
        # this is metric/weight material, so no autograd graph is needed.
        with torch.no_grad():
            offsets = torch.arange(positions_per_anchor, device=anchors.device)
            positions = (anchors.unsqueeze(-1) + offsets).flatten(0, 1)
            batch_index = torch.arange(
                batch, device=anchors.device
            ).repeat_interleave(anchors_per_sample)
            predecessor_hidden = final_hidden[batch_index.unsqueeze(-1), positions]
            recorded_logprob, target_top1 = chunked_stats(
                predecessor_hidden.flatten(0, 1), head_weight, target_ids.flatten()
            )
            target_confidence = recorded_logprob.exp().view_as(target_ids)
            top1_match = predicted.eq(target_top1.view_as(target_ids)).float()
            acceptance_vs_target_top1 = 1 + top1_match.cumprod(dim=-1).sum(dim=-1).mean()
    else:
        target_confidence = None
        acceptance_vs_target_top1 = None
    per_position_ce = -correct_log_probabilities
    plain_ce = per_position_ce.mean()
    pal_loss, proxy_acceptance_length = proxy_acceptance_loss(correct_log_probabilities)
    if loss_objective == "ce":
        token_objective = plain_ce
    elif loss_objective == "pal10":
        token_objective = pal_loss + 0.1 * plain_ce
    elif loss_objective == "ce_pal":
        token_objective = plain_ce + pal_loss
    elif loss_objective == "ce_pal_conf":
        # Down-weight CE on tokens the target itself was unlikely to sample:
        # those are realised sampling noise the draft cannot learn to predict.
        assert target_confidence is not None, "ce_pal_conf needs final_hidden"
        weighted_ce = (target_confidence * per_position_ce).sum() / (
            target_confidence.sum() + 1e-6
        )
        token_objective = weighted_ce + pal_loss
    else:
        raise ValueError(f"unknown loss objective: {loss_objective}")
    accuracy = predicted.eq(target_ids).float()
    prefix_correct = accuracy.cumprod(dim=-1)
    greedy_acceptance_length = 1 + prefix_correct.sum(dim=-1).mean()
    # Fraction of anchor blocks whose entire supervised suffix is correct: these
    # hit the block-size cap, so they bound how much a longer block could add.
    full_block_rate = prefix_correct[:, -1].mean()

    zero = plain_ce.detach().new_zeros(())
    selector_loss = plain_ce * 0
    objective = token_objective
    candidate_recall = zero
    teacher_accuracy = zero
    selector_acceptance = zero

    return LossOutput(
        objective=objective,
        plain_ce=plain_ce.detach(),
        pal_loss=pal_loss.detach(),
        proxy_acceptance_length=proxy_acceptance_length.detach(),
        position_ce=per_position_ce.detach().mean(dim=0),
        position_accuracy=accuracy.detach().mean(dim=0),
        greedy_acceptance_length=greedy_acceptance_length.detach(),
        full_block_rate=full_block_rate.detach(),
        acceptance_vs_target_top1=(
            acceptance_vs_target_top1
            if acceptance_vs_target_top1 is not None
            else plain_ce.detach().new_zeros(())
        ),
        target_confidence_mean=(
            target_confidence.mean()
            if target_confidence is not None
            else plain_ce.detach().new_zeros(())
        ),
        selector_loss=selector_loss.detach(),
        selector_candidate_recall=candidate_recall,
        selector_teacher_accuracy=teacher_accuracy,
        selector_path_acceptance_length=selector_acceptance,
    )


class OptimizerBundle:
    """Steps fp32 master copies and writes them back into the bf16 model parameters.

    Late in training the per-step relative update (~1e-3) sits below the bf16
    mantissa spacing (~4e-3), so stepping the bf16 weights directly rounds most
    of the update away (the 0827 run moved only 17% of its elements per step).
    The masters accumulate those small steps and the bf16 weights track them.
    """

    def __init__(
        self,
        pairs: list[tuple[torch.nn.Parameter, torch.Tensor]],
        *optimizers: torch.optim.Optimizer,
    ) -> None:
        self.pairs = pairs
        self.optimizers = optimizers
        self.param_groups = [
            group for optimizer in optimizers for group in optimizer.param_groups
        ]

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for parameter, master in self.pairs:
            parameter.grad = None
            master.grad = None

    @torch.no_grad()
    def step(self) -> None:
        for parameter, master in self.pairs:
            master.grad = (
                None if parameter.grad is None else parameter.grad.to(master.dtype)
            )
        for optimizer in self.optimizers:
            optimizer.step()
        for parameter, master in self.pairs:
            parameter.copy_(master)

    @torch.no_grad()
    def reset_masters(self) -> None:
        """Re-seed the masters from the (freshly loaded) model parameters."""
        for parameter, master in self.pairs:
            master.copy_(parameter)

    def state_dict(self) -> dict[str, Any]:
        return {
            "masters": [master for _, master in self.pairs],
            "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "masters" not in state:
            raise ValueError(
                "optimizer checkpoint predates fp32 master weights; "
                "pass --reset-optimizer-state to rebuild the optimizer from the model"
            )
        if len(state["masters"]) != len(self.pairs) or len(
            state["optimizers"]
        ) != len(self.optimizers):
            raise ValueError("optimizer checkpoint has an unexpected group count")
        for (_, master), saved in zip(self.pairs, state["masters"], strict=True):
            master.copy_(saved)
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)

    def set_learning_rate(self, learning_rate: float) -> None:
        for group in self.param_groups:
            group["lr"] = learning_rate


def is_lookup_table(name: str) -> bool:
    """Embedding-like tables (one row per token) take AdamW, not Muon.

    Muon orthogonalises the whole gradient matrix and pushes every row with the
    same RMS, including the ~150k token rows absent from the batch; AdamW leaves
    unseen rows alone, which is what a lookup table wants.
    """
    return name.endswith("codebook")


def build_optimizer(draft: torch.nn.Module, learning_rate: float) -> OptimizerBundle:
    trainable = [
        (name, parameter)
        for name, parameter in draft.named_parameters()
        if parameter.requires_grad
    ]
    masters = {
        name: parameter.detach().to(torch.float32).clone().requires_grad_(True)
        for name, parameter in trainable
    }

    def takes_muon(name: str, parameter: torch.nn.Parameter) -> bool:
        return parameter.ndim == 2 and not is_lookup_table(name)

    matrix_parameters = [
        masters[name] for name, parameter in trainable if takes_muon(name, parameter)
    ]
    auxiliary_parameters = [
        masters[name]
        for name, parameter in trainable
        if not takes_muon(name, parameter)
    ]
    if not matrix_parameters or not auxiliary_parameters:
        raise ValueError("Muon requires matrix and auxiliary parameter groups")
    return OptimizerBundle(
        [(parameter, masters[name]) for name, parameter in trainable],
        torch.optim.Muon(
            matrix_parameters,
            lr=learning_rate,
            weight_decay=0.01,
            momentum=0.95,
            nesterov=True,
            ns_coefficients=(3.4445, -4.775, 2.0315),
            eps=1e-7,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            auxiliary_parameters,
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        ),
    )


def load_models(args: Any) -> tuple[Any, Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target_model,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    target.requires_grad_(False)
    config = AutoConfig.from_pretrained(
        args.draft_model, local_files_only=True, trust_remote_code=True
    )
    draft = AutoModel.from_config(
        config,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    draft.train()
    # Block-sparse flex attention over build_dflash_batch's visibility rule
    # (training_utils.dflash_flex_attention_forward); set post hoc because the
    # remote-code class only validates the stock backends.
    draft.config._attn_implementation = "dflash_flex"
    if draft.mask_token_id is None or draft.mask_token_id >= target.config.vocab_size:
        raise ValueError("draft mask token is incompatible with target vocabulary")
    return tokenizer, target, draft


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def save_final_weights(
    draft: torch.nn.Module, output_dir: Path, metadata: dict[str, Any]
) -> None:
    temporary = output_dir / "final-model.pt.tmp"
    destination = output_dir / "final-model.pt"
    state = {name: tensor.detach().cpu() for name, tensor in draft.state_dict().items()}
    torch.save(state, temporary)
    os.replace(temporary, destination)
    atomic_json(output_dir / "completed.json", metadata)


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, target, draft = load_models(args)
    architecture = configure_architecture(draft, args.experiment)
    optimizer = build_optimizer(draft, args.learning_rate)
    stream = rows(args.data)
    torch.cuda.reset_peak_memory_stats()
    started_run = time.time()

    atomic_json(
        args.output_dir / "run.json",
        {
            **architecture,
            "steps": args.steps,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "anchors_per_sample": args.anchors_per_sample,
            "update_log_interval": args.update_log_interval,
            "loss": "equal_weight_token_ce",
            "selector_loss": "candidate_ce"
            if hasattr(draft, "candidate_selector")
            else None,
            "git_revision": os.environ.get("MTP_RUN_REVISION"),
            "target_model": args.target_model.name,
            "draft_model": args.draft_model.name,
            "data": str(args.data),
        },
    )

    for step in range(1, args.steps + 1):
        prepared = None
        row = None
        while prepared is None:
            row = next(stream)
            prepared = tokenize_last_answer(
                row, tokenizer, args.max_length, draft.block_size
            )
        input_ids, valid_anchors = prepared
        input_ids = input_ids.to("cuda")
        anchors = torch.tensor(
            random.sample(
                valid_anchors, min(args.anchors_per_sample, len(valid_anchors))
            ),
            device="cuda",
        ).unsqueeze(0)
        torch.cuda.synchronize()
        started_step = time.perf_counter()
        features, final_hidden = target_features(target, input_ids, draft.target_layer_ids)
        optimizer.zero_grad(set_to_none=True)
        output = compute_loss(
            target=target,
            draft=draft,
            input_ids=input_ids,
            features=features,
            anchors=anchors,
            ngram_beta=architecture["ngram_beta"],
        )
        output.objective.backward()
        if any(parameter.grad is not None for parameter in target.parameters()):
            raise RuntimeError("frozen target unexpectedly received gradients")
        grad_metrics = gradient_norms(draft)
        if not all(
            torch.isfinite(parameter.grad).all()
            for parameter in draft.parameters()
            if parameter.grad is not None
        ):
            raise FloatingPointError("non-finite draft gradient")
        observe_update = args.update_log_interval > 0 and (
            step == 1 or step % args.update_log_interval == 0
        )
        parameter_snapshot = (
            capture_parameter_snapshot(draft) if observe_update else None
        )
        optimizer.step()
        update_metrics = (
            parameter_update_metrics(draft, parameter_snapshot)
            if parameter_snapshot is not None
            else None
        )
        del parameter_snapshot
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started_step
        metrics = {
            "step": step,
            "experiment": args.experiment,
            "seed": args.seed,
            "sample_id": row["id"],
            "tokens": input_ids.shape[1],
            "anchors": anchors[0].tolist(),
            "loss": output.objective.detach().item(),
            "plain_ce": output.plain_ce.item(),
            "position_ce": output.position_ce.tolist(),
            "position_accuracy": output.position_accuracy.tolist(),
            "greedy_acceptance_length": output.greedy_acceptance_length.item(),
            "selector_loss": output.selector_loss.item(),
            "selector_candidate_recall": output.selector_candidate_recall.item(),
            "selector_teacher_accuracy": output.selector_teacher_accuracy.item(),
            "selector_path_acceptance_length": output.selector_path_acceptance_length.item(),
            "gradient_norms": grad_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": elapsed,
            "cuda_allocated_gib": torch.cuda.memory_allocated() / 1024**3,
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }
        if update_metrics is not None:
            metrics.update(update_metrics)
            metrics["parameter_update_gradient_basis"] = "raw"
        if not all(
            torch.isfinite(torch.tensor(metrics[key]))
            for key in ("loss", "plain_ce", "greedy_acceptance_length")
        ):
            raise FloatingPointError("non-finite training metric")
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        del features, input_ids, output

    completion = {
        **architecture,
        "steps": args.steps,
        "seed": args.seed,
        "elapsed_seconds": time.time() - started_run,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "final_weights": "final-model.pt" if args.save_final else None,
    }
    if args.save_final:
        save_final_weights(draft, args.output_dir, completion)
    else:
        atomic_json(args.output_dir / "completed.json", completion)


if __name__ == "__main__":
    main()
