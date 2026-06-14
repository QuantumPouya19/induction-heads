"""Centralized configuration for the induction-heads experiments.

The Phase 1 sweep trains two models (n_layers = 1 and n_layers = 2)
on the same toy repetition task. The 2-layer model should learn to
predict the repeated tokens via an induction circuit; the 1-layer
model should not, because the circuit requires two-layer composition.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import yaml


@dataclass
class Config:
    # Task: sequences of length 2T where the second half repeats the first.
    vocab_size: int = 64
    half_seq_len: int = 25            # sequence length is 2 * half_seq_len

    # Model: attention-only transformer.
    n_layers: int = 2                 # 1 = no induction circuit; 2 = induction possible
    d_model: int = 64
    n_heads: int = 4
    # No MLP, no LayerNorm. Deliberately minimal.

    # Training.
    n_steps: int = 5_000
    batch_size: int = 64
    lr: float = 1e-3
    log_every: int = 25
    weight_decay: float = 0.01

    # Reproducibility / IO.
    seed: int = 0
    device: str = "cpu"
    results_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def with_overrides(self, **kwargs) -> "Config":
        return replace(self, **kwargs)