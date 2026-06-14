"""Phase 3 figure: when does the induction circuit form during training?

This figure plots, on a shared log-x training-step axis:
  - the second-half loss curve from Phase 1 (left y-axis), showing the
    sharp capability emergence around step ~700-900;
  - the previous-token attention strength for each layer-1 head (right
    y-axis), showing when each head develops its diagonal-1 attention
    pattern.

By comparing the two curves, we can locate the formation of the
attention pattern relative to the capability emergence. Three possible
scenarios:
  (a) pattern forms strictly BEFORE loss drops: circuit is built but
      not yet exploited downstream.
  (b) pattern forms SIMULTANEOUSLY with loss drop: circuit formation
      and capability emergence are the same event.
  (c) pattern forms AFTER loss drop: capability is solved by other
      means first, then the circuit-style pattern emerges as a cleaner
      solution.

The trained model has previous-token attention concentrated in
layer-1 head 2 (Phase 2 finding), so that head's curve is the one to
watch most carefully.
"""

from pathlib import Path
import pickle
import numpy as np
import matplotlib.pyplot as plt


def main(
    history_path: str = "results/history_layers_2.pkl",
    out_fig: str = "results/circuit_formation.png",
) -> None:
    with open(history_path, "rb") as f:
        record = pickle.load(f)
    history = record["history"]

    steps = np.array(history["step"])
    loss_second = np.array(history["loss_second_half"])
    # prev_token_attn_per_head[i][L][h] = strength at step i, layer L, head h.
    attn_array = np.array(history["prev_token_attn_per_head"])
    # Shape: (n_logged, n_layers, n_heads).
    n_layers = attn_array.shape[1]
    n_heads = attn_array.shape[2]

    # We only care about layer 1 (where the previous-token head lives).
    layer1_attn = attn_array[:, 0, :]                     # (n_logged, n_heads)

    fig, ax_loss = plt.subplots(figsize=(10, 5.5))
    ax_attn = ax_loss.twinx()

    # Left axis: second-half loss.
    ax_loss.plot(steps, loss_second, "-", color="steelblue", linewidth=2.4,
                 label="second-half loss (2-layer model)", zorder=3)
    ax_loss.set_xlabel("training step (log scale)")
    ax_loss.set_ylabel("second-half cross-entropy loss [nats]",
                       color="steelblue")
    ax_loss.tick_params(axis="y", labelcolor="steelblue")
    ax_loss.set_xscale("log")
    ax_loss.grid(True, which="both", alpha=0.3)

    # Right axis: previous-token attention strength per head.
    head_colors = ["#bbbbbb", "#888888", "darkorange", "#555555"]
    head_styles = [":", "-.", "-", "--"]
    head_widths = [1.4, 1.4, 2.6, 1.4]
    for h in range(n_heads):
        ax_attn.plot(
            steps, layer1_attn[:, h],
            head_styles[h], color=head_colors[h], linewidth=head_widths[h],
            label=f"layer-1 head {h}"
            + (" (primary prev-token)" if h == 2 else ""),
            zorder=2,
        )
    # Uniform baseline: if attention were uniform over T positions, the
    # diagonal-1 element would be ~1/T. We show this as a reference floor.
    n_positions = 50    # 2 * half_seq_len
    uniform_baseline = 1.0 / n_positions
    ax_attn.axhline(uniform_baseline, color="black", linestyle=":",
                    linewidth=0.8, alpha=0.5,
                    label=f"uniform baseline (1/T = {uniform_baseline:.3f})")

    ax_attn.set_ylabel("previous-token attention strength",
                       color="darkorange")
    ax_attn.tick_params(axis="y", labelcolor="darkorange")
    ax_attn.set_ylim(-0.02, 1.0)

    # Combined legend.
    lines_l, labels_l = ax_loss.get_legend_handles_labels()
    lines_r, labels_r = ax_attn.get_legend_handles_labels()
    ax_loss.legend(lines_l + lines_r, labels_l + labels_r,
                   loc="center left", fontsize=9, framealpha=0.92)

    ax_loss.set_title(
        "Circuit formation timeline:\n"
        "previous-token attention strength vs. capability emergence"
    )
    fig.tight_layout()

    Path(out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    print(f"Saved figure to {out_fig}")

    # ---- Quantitative summary ----
    # For each head, find the step at which its attention strength first
    # exceeds some threshold (we use 0.3, well above the uniform baseline
    # of ~0.02 but below the trained-model value of ~0.5+).
    threshold = 0.3
    print(f"\nFirst step at which layer-1 head's prev-token attention "
          f"exceeds {threshold}:")
    for h in range(n_heads):
        above = layer1_attn[:, h] > threshold
        if above.any():
            first_idx = int(np.argmax(above))
            print(f"  head {h}:  step {steps[first_idx]:>5d}   "
                  f"(final strength = {layer1_attn[-1, h]:.3f})")
        else:
            print(f"  head {h}:  never crosses threshold   "
                  f"(final strength = {layer1_attn[-1, h]:.3f})")

    # And the step at which the second-half loss first drops below half its
    # initial value (proxy for "capability emergence").
    initial_loss = loss_second[0]
    half_loss = initial_loss / 2.0
    below = loss_second < half_loss
    if below.any():
        first_idx = int(np.argmax(below))
        print(f"\nSecond-half loss first below half-initial "
              f"({half_loss:.2f} nats) at step {steps[first_idx]}")
    else:
        print(f"\nSecond-half loss never dropped below half-initial.")


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    main(
        history_path=str(root / "results" / "history_layers_2.pkl"),
        out_fig=str(root / "results" / "circuit_formation.png"),
    )


