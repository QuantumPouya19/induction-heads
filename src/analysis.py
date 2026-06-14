"""Mechanistic-analysis helpers for the trained induction-heads model.

This module provides three things:
  - load_model(): rebuild the model from a saved checkpoint.
  - get_attention_patterns(): run the model on a batch and return per-layer
      attention patterns averaged over the batch (gives a clean visualization).
  - compute_second_half_loss(): evaluate the second-half-only loss on a fixed
      eval batch, with optional head ablations.

The second-half-only loss is the right metric for the ablation study because
first-half loss is essentially constant across ablations (no signal is
available to predict the first half anyway, so ablating heads doesn't help
or hurt).
"""

from __future__ import annotations
from pathlib import Path
import torch
from torch import Tensor

from src.config import Config
from src.model import InductionTransformer
from src.data import make_batch


def load_model(checkpoint_path: str | Path, device: str = "cpu",
               ) -> tuple[InductionTransformer, Config]:
    """Reconstruct and load a trained model from a checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    cfg = Config(**cfg_dict)
    model = InductionTransformer(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        max_seq_len=2 * cfg.half_seq_len,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def get_attention_patterns(
    model: InductionTransformer, batch: Tensor,
) -> list[Tensor]:
    """Return per-layer attention patterns averaged over the batch.

    Returns:
        List of (n_heads, T, T) tensors, one per layer. Averaging over the
        batch gives a single representative pattern per head per layer.
    """
    _, attentions = model(batch, return_attention=True)
    return [a.mean(dim=0).cpu() for a in attentions]


@torch.no_grad()
def compute_second_half_loss(
    model: InductionTransformer, eval_batch: Tensor, loss_mask: Tensor,
    ablations: dict[int, list[int]] | None = None,
) -> float:
    """Mean cross-entropy loss on second-half positions only, optionally
    with specific attention heads ablated.

    Args:
        model: the trained model.
        eval_batch: (B, 2T) tensor of token ids.
        loss_mask: (B, 2T) boolean mask marking the predictable positions
            (the second half of each sequence). Computed by make_batch().
        ablations: optional dict {layer_idx: [head_indices_to_ablate]}.

    Returns:
        Mean cross-entropy loss in nats at the masked positions, with the
        standard next-token shift.
    """
    logits = model(eval_batch, ablations=ablations)
    B, T, V = logits.shape
    # Standard next-token shift: at position t, the logits predict the
    # token at position t+1. The loss_mask marks predictable positions in
    # the original indexing, so we shift the mask too.
    target_mask = loss_mask[:, 1:]                          # (B, T-1)
    if target_mask.sum().item() == 0:
        return float("nan")
    targets = eval_batch[:, 1:]                              # (B, T-1)
    logit_slice = logits[:, :-1, :]                          # (B, T-1, V)

    loss_per_token = torch.nn.functional.cross_entropy(
        logit_slice.reshape(-1, V), targets.reshape(-1), reduction="none",
    ).view(B, T - 1)
    loss = (loss_per_token * target_mask.float()).sum() / target_mask.sum()
    return loss.item()


def make_eval_batch(cfg: Config, batch_size: int = 256, seed: int = 99999,
                    ) -> tuple[Tensor, Tensor]:
    """Convenience: build a fixed evaluation batch with mask."""
    gen = torch.Generator().manual_seed(seed)
    return make_batch(
        batch_size=batch_size,
        half_seq_len=cfg.half_seq_len,
        vocab_size=cfg.vocab_size,
        generator=gen,
        device=cfg.device,
    )