"""Attention-only transformer for the induction-heads project.

Deliberately stripped down: token + position embeddings, n_layers of
multi-head attention with residual connections, unembedding. No MLP
blocks, no LayerNorm. This minimal architecture is what's needed to
exhibit induction heads cleanly; adding MLPs and norms would obscure
the two-head story without changing the fundamental mechanism.

The attention is causal: each position can only attend to itself and
earlier positions, which is essential for next-token prediction.
"""

from __future__ import annotations
import math
import torch
from torch import nn, Tensor


class CausalAttention(nn.Module):
    """Multi-head causal self-attention. Returns the output and the
    per-head attention pattern (for later mechanistic analysis)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(
            self, x: Tensor, ablate_heads: list[int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: (B, T, d_model) residual-stream input.
            ablate_heads: optional list of head indices to zero out. When
                provided, those heads contribute nothing to the output;
                used by Phase 2's ablation study to test whether specific
                heads are necessary for the model's behavior.

        Returns:
            out: (B, T, d_model) attention output to add into the stream.
            attn: (B, n_heads, T, T) attention weights (softmaxed).
        """
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.W_Q(x).view(B, T, H, Dh).transpose(1, 2)
        k = self.W_K(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.W_V(x).view(B, T, H, Dh).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)

        out = attn @ v  # (B, H, T, Dh)

        # Ablation: zero out the contributions of specified heads. We do
        # this *after* computing the attention pattern (which we still
        # return, so the visualization can show what those heads were
        # *trying* to do) but *before* the W_O projection.
        if ablate_heads is not None and len(ablate_heads) > 0:
            for h_idx in ablate_heads:
                out[:, h_idx] = 0.0

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_O(out)
        return out, attn



class InductionTransformer(nn.Module):
    """Stripped-down attention-only transformer for the induction task.

    Architecture:
        token_emb + pos_emb -> residual stream
        for each of n_layers:
            attention -> add to residual stream
        unembedding -> logits
    """

    def __init__(
        self, vocab_size: int, d_model: int, n_heads: int,
        n_layers: int, max_seq_len: int,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.attentions = nn.ModuleList([
            CausalAttention(d_model, n_heads) for _ in range(n_layers)
        ])
        self.unembed = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
            self, x: Tensor, return_attention: bool = False,
            ablations: dict[int, list[int]] | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """
        Args:
            x: (B, T) of token ids.
            return_attention: if True, also return per-layer attention patterns.
            ablations: optional dict mapping layer index to list of head indices
                to ablate. E.g. ablations={0: [2], 1: [0]} ablates head 2 in
                layer 1 and head 0 in layer 2.

        Returns:
            logits: (B, T, vocab_size). If return_attention is True, also
                returns attentions: list of n_layers tensors of shape
                (B, n_heads, T, T).
        """
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.token_emb(x) + self.pos_emb(pos)

        attentions = []
        for layer_idx, attn_layer in enumerate(self.attentions):
            ablate = ablations.get(layer_idx) if ablations else None
            attn_out, attn_pattern = attn_layer(h, ablate_heads=ablate)
            h = h + attn_out
            if return_attention:
                attentions.append(attn_pattern)

        logits = self.unembed(h)
        if return_attention:
            return logits, attentions
        return logits


