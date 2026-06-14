"""Synthetic induction task with VARIABLE boundary position.

Each sequence has a random first-half length T sampled from [T_min, T_max].
The first T tokens are random; the next T tokens repeat them. The remaining
positions (up to fixed total length L) are padded with a dedicated PAD token.

The random boundary is essential: with a fixed boundary, a 1-layer
transformer can solve the task via position-based copying (attend to
position p - T and copy), bypassing the induction mechanism entirely.
With a random boundary, position-based copying cannot work, because the
model doesn't know T at the moment it needs to predict — it has to use
content-based matching, which is what induction heads provide.
"""

from __future__ import annotations
import torch
from torch import Tensor


# The PAD token id is reserved: ordinary tokens are in [0, vocab_size - 1],
# and PAD is at index `vocab_size - 1`. The data module ensures repetition
# tokens are drawn from [0, vocab_size - 1).
def pad_token_id(vocab_size: int) -> int:
    return vocab_size - 1


def make_batch(
    batch_size: int, half_seq_len: int, vocab_size: int,
    generator: torch.Generator, device: str,
    t_min: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate a batch of sequences with random boundary positions.

    Args:
        batch_size: number of sequences.
        half_seq_len: T_max, the maximum first-half length. Total sequence
            length is fixed at 2 * half_seq_len.
        vocab_size: V. Token ids are in [0, V-1); index V-1 is reserved as PAD.
        generator: torch.Generator for reproducible sampling.
        device: target device.
        t_min: minimum first-half length; defaults to half_seq_len // 2.

    Returns:
        seq: (B, 2T_max) int64 tensor of token ids. Each row has the form
             [a_0, ..., a_{T-1}, a_0, ..., a_{T-1}, PAD, PAD, ...]
             with a random T per row.
        loss_mask: (B, 2T_max) bool tensor. True where the position is a
                   valid (non-pad) target and where the position is in the
                   second half (where prediction is possible). The training
                   loop uses this to compute loss only on the meaningful
                   positions.
    """
    T_max = half_seq_len
    T_min = t_min if t_min is not None else max(2, T_max // 2)
    L = 2 * T_max
    pad = pad_token_id(vocab_size)
    effective_vocab = vocab_size - 1  # reserve last index for PAD

    # Sample a T per sequence.
    Ts = torch.randint(low=T_min, high=T_max + 1, size=(batch_size,),
                       generator=generator)

    # Allocate output.
    seq = torch.full((batch_size, L), pad, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, L), dtype=torch.bool)

    for b in range(batch_size):
        T = int(Ts[b].item())
        first_half = torch.randint(low=0, high=effective_vocab,
                                   size=(T,), generator=generator)
        seq[b, :T] = first_half
        seq[b, T:2 * T] = first_half
        # The "predictable" positions are the second half: T..2T-1.
        # We mark these as the positions where the model should be evaluated
        # for in-context learning. The first half is unpredictable; the pad
        # region carries no signal. The loss for *training* will use all
        # non-pad positions (since the model must learn to do something
        # sensible everywhere), but the *figure* shows the per-position
        # loss broken down by region.
        loss_mask[b, T:2 * T] = True

    return seq.to(device), loss_mask.to(device)
