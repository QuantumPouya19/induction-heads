"""Train the attention-only transformer on the induction task.

The training loop is standard next-token prediction with cross-entropy.
The non-standard piece is that we log the *per-position* loss curve at
each evaluation step, because the per-position loss is what reveals the
induction mechanism: positions in the first half are unpredictable
(chance loss ~ log V), while positions in the second half become
predictable (loss -> 0) once the induction circuit forms.
"""

from __future__ import annotations
from pathlib import Path
import pickle
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.config import Config
from src.data import make_batch
from src.model import InductionTransformer
from src.utils import set_seed


def per_position_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss at each position, averaged over the batch.

    Args:
        logits: (B, T, V) raw outputs.
        targets: (B, T) target token ids.

    Returns:
        loss_per_pos: (T,) tensor of per-position losses.
    """
    B, T, V = logits.shape
    # Shift: at position t we predict the token at position t+1, so we
    # compare logits[:, :-1] against targets[:, 1:]. The "loss at position t"
    # is therefore the loss for predicting position t+1 from position t,
    # which we index by the *target* position (t+1) for interpretability.
    loss = nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, V),
        targets[:, 1:].reshape(-1),
        reduction="none",
    ).view(B, T - 1)                                # (B, T - 1)
    # We pad position 0 with a NaN so the output length is T and the
    # indices line up with positions in the original sequence; position 0
    # is genuinely unpredictable (no prior context) so reporting it would
    # be misleading.
    pad = torch.full((B, 1), float("nan"), device=loss.device)
    loss_full = torch.cat([pad, loss], dim=1)       # (B, T)
    return loss_full.nanmean(dim=0)                  # (T,)


def train(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    max_seq_len = 2 * cfg.half_seq_len

    model = InductionTransformer(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        max_seq_len=max_seq_len,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
    )

    # We use a CPU generator and move batches to device, because torch's
    # CUDA RNG and CPU RNG have different semantics; doing the sampling
    # on CPU keeps the run fully reproducible across devices.
    data_gen = torch.Generator().manual_seed(cfg.seed + 1)

    history = {
        "step": [],
        "loss": [],
        "loss_first_half": [],
        "loss_second_half": [],
        "loss_per_position": [],
        "prev_token_attn_per_head": [],
    }

    pbar = tqdm(range(cfg.n_steps + 1))
    for step in pbar:
        batch, _ = make_batch(
            batch_size=cfg.batch_size,
            half_seq_len=cfg.half_seq_len,
            vocab_size=cfg.vocab_size,
            generator=data_gen,
            device=cfg.device,
        )

        logits = model(batch)
        # Standard next-token-prediction loss (averaged over all positions
        # except 0, which has no predecessor).
        loss = nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, cfg.vocab_size),
            batch[:, 1:].reshape(-1),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % cfg.log_every == 0:
            with torch.no_grad():
                eval_batch, _ = make_batch(
                    batch_size=cfg.batch_size * 4,   # bigger eval batch
                    half_seq_len=cfg.half_seq_len,
                    vocab_size=cfg.vocab_size,
                    generator=torch.Generator().manual_seed(99999),
                    device=cfg.device,
                )
                # Get logits AND attention patterns in one forward pass.
                eval_logits, eval_attentions = model(
                    eval_batch, return_attention=True,
                )
                # Compute "previous-token attention strength" for each
                # (layer, head): the mean attention from query t to key
                # t-1, averaged over t and over the batch. A previous-token
                # head has this value near 1; other patterns have it near
                # uniform 1/T.
                prev_token_strengths = []
                for attn in eval_attentions:  # (B, H, T, T)
                    B_, H_, T_, _ = attn.shape
                    diag1 = attn[:, :, torch.arange(1, T_),
                    torch.arange(0, T_ - 1)]  # (B, H, T-1)
                    prev_token_strengths.append(
                        diag1.mean(dim=(0, 2)).cpu().tolist()
                    )
                ppl = per_position_loss(eval_logits, eval_batch)
                # Slices: first half is positions [1, T), second half is [T, 2T).
                T = cfg.half_seq_len
                first_half_loss = ppl[1:T].nanmean().item()
                second_half_loss = ppl[T:].nanmean().item()
                total_loss = ppl.nanmean().item()

            history["step"].append(step)
            history["loss"].append(total_loss)
            history["loss_first_half"].append(first_half_loss)
            history["loss_second_half"].append(second_half_loss)
            history["loss_per_position"].append(ppl.cpu().numpy())
            history["prev_token_attn_per_head"].append(prev_token_strengths)

            pbar.set_description(
                f"step {step:>5d}  L_first {first_half_loss:.3f}  "
                f"L_second {second_half_loss:.3f}"
            )

    # Persist.
    results_dir = Path(__file__).parent.parent / cfg.results_dir \
        if not Path(cfg.results_dir).is_absolute() else Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"history_layers_{cfg.n_layers}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"config": cfg.__dict__, "history": history}, f)
    ckpt_path = results_dir / f"checkpoint_layers_{cfg.n_layers}.pt"
    torch.save({"model_state_dict": model.state_dict(),
                "config": cfg.__dict__}, ckpt_path)
    print(f"\nSaved history to {out_path}")
    print(f"Saved checkpoint to {ckpt_path}")
    return history


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).parent.parent
    base_cfg = Config.from_yaml(root / "configs" / "default.yaml")
    for n_layers in (1, 2):
        print(f"\n========= Training n_layers = {n_layers} =========")
        cfg = base_cfg.with_overrides(
            n_layers=n_layers,
            results_dir=str(root / "results"),
        )
        train(cfg)

