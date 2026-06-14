"""Phase 1 figure: emergence of in-context learning in the 2-layer model.

Two panels:
  (left) Loss vs. training step, with separate curves for the 1-layer
         and 2-layer models, each broken into first-half and second-half
         loss. The 2-layer second-half curve should drop sharply at some
         point during training, signaling the emergence of the induction
         circuit. The 1-layer second-half curve should not.
  (right) Per-position loss at the end of training, for both models. The
         2-layer model should show low loss in the second half (positions
         T..2T-1) and high loss in the first half (1..T-1, which is
         genuinely unpredictable). The 1-layer model should show high
         loss everywhere.
"""

from pathlib import Path
import pickle
import numpy as np
import matplotlib.pyplot as plt


def _load(root: Path, n_layers: int) -> dict:
    with open(root / "results" / f"history_layers_{n_layers}.pkl", "rb") as f:
        return pickle.load(f)

def main(out_fig: str = "results/emergence.png") -> None:
    root = Path(__file__).parent.parent
    recs = {n: _load(root, n) for n in (1, 2)}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- Left panel: loss curves vs. training step ----
    ax = axes[0]
    style = {1: dict(color="darkorange", label_prefix="1-layer"),
             2: dict(color="steelblue",  label_prefix="2-layer")}
    for n in (1, 2):
        h = recs[n]["history"]
        steps = np.array(h["step"])
        ax.plot(steps, h["loss_first_half"], "--",
                color=style[n]["color"], alpha=0.5, linewidth=1.6,
                label=f"{style[n]['label_prefix']}, first half")
        ax.plot(steps, h["loss_second_half"], "-",
                color=style[n]["color"], linewidth=2.2,
                label=f"{style[n]['label_prefix']}, second half")

    # Reference line: log(V) is the loss of uniform-random prediction.
    cfg = recs[2]["config"]
    chance_loss = float(np.log(cfg["vocab_size"]))
    ax.axhline(chance_loss, color="black", linestyle=":", linewidth=1.0,
               alpha=0.7, label=f"chance loss $\\log V = {chance_loss:.2f}$")

    ax.set_xscale("log")
    ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("cross-entropy loss [nats]")
    ax.set_title("Loss vs. training step:\nsecond-half loss drops sharply "
                 "in the 2-layer model")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    # ---- Right panel: per-position loss at end of training ----
    ax = axes[1]
    T = cfg["half_seq_len"]
    positions = np.arange(2 * T)
    for n in (1, 2):
        h = recs[n]["history"]
        ppl_final = h["loss_per_position"][-1]  # (2T,) numpy array
        ax.plot(positions, ppl_final, "o-",
                color=style[n]["color"], linewidth=1.6, markersize=4,
                label=f"{style[n]['label_prefix']}")
    ax.axvline(T - 0.5, color="crimson", linestyle="--", linewidth=1.2,
               alpha=0.6, label=f"first/second half boundary at $T = {T}$")
    ax.axhline(chance_loss, color="black", linestyle=":", linewidth=1.0,
               alpha=0.7, label=f"chance loss")
    ax.set_xlabel("sequence position")
    ax.set_ylabel("per-position loss at end of training [nats]")
    ax.set_title(
        "Per-position loss after training:\n"
        "2-layer model predicts second-half positions"
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    Path(out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    print(f"Saved figure to {out_fig}")

    # ---- Summary table ----
    print("\nFinal losses (nats):")
    print(f"  {'':<8s}  {'first half':>14s}  {'second half':>14s}")
    for n in (1, 2):
        h = recs[n]["history"]
        L1 = h["loss_first_half"][-1]
        L2 = h["loss_second_half"][-1]
        print(f"  {f'{n}-layer':<8s}  {L1:>14.4f}  {L2:>14.4f}")
    print(f"  {'chance':<8s}  {chance_loss:>14.4f}  {chance_loss:>14.4f}")


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    main(out_fig=str(root / "results" / "emergence.png"))

