"""Phase 2 figure (a): attention patterns of all 8 heads in the trained
2-layer model, rendered as heatmaps.

We expect two specific patterns to be visually identifiable:
  - In layer 1, one head should show a "previous-token" pattern: an
    off-diagonal stripe one position below the main diagonal, indicating
    that each position attends primarily to position t - 1.
  - In layer 2, one head should show the "induction" pattern: for query
    positions in the second half, attention should pick out the position
    s where the same token appeared in the first half (specifically,
    position s + 1, since the induction head attends to the token after
    the previous occurrence).

The other six heads (two layer-1 + three layer-2, given 4 heads/layer)
will exhibit non-induction patterns: diagonal stripes, attention to the
first token, or diffuse patterns.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.analysis import (
    load_model, get_attention_patterns, make_eval_batch,
)


def main(
    checkpoint_path: str = "results/checkpoint_layers_2.pt",
    out_fig: str = "results/attention_patterns.png",
    batch_size: int = 64,
) -> None:
    model, cfg = load_model(checkpoint_path)
    eval_batch, _ = make_eval_batch(cfg, batch_size=batch_size, seed=42)
    patterns = get_attention_patterns(model, eval_batch)

    n_layers = len(patterns)
    n_heads = patterns[0].shape[0]
    T_total = patterns[0].shape[1]

    fig, axes = plt.subplots(
        n_layers, n_heads, figsize=(3.2 * n_heads, 3.2 * n_layers),
        squeeze=False,
    )

    for L in range(n_layers):
        attn_per_head = patterns[L].numpy()
        for h in range(n_heads):
            ax = axes[L, h]
            im = ax.imshow(
                attn_per_head[h], cmap="viridis", aspect="equal",
                vmin=0.0, vmax=min(1.0, attn_per_head[h].max() * 1.05),
                origin="upper",
            )
            ax.set_title(f"Layer {L+1}, Head {h}", fontsize=10)
            if L == n_layers - 1:
                ax.set_xlabel("key position (attended TO)", fontsize=9)
            if h == 0:
                ax.set_ylabel("query position (attending FROM)", fontsize=9)
            ax.tick_params(labelsize=8)

    fig.suptitle(
        "Per-head attention patterns (averaged over 64 sequences with random "
        "boundary)\nLook for: layer-1 'previous-token' head (off-diagonal "
        "stripe) and layer-2 'induction' head",
        fontsize=11, y=1.00,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    Path(out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {out_fig}")

    # Quantitative summary: for each head, compute how strongly it implements
    # a "previous-token" pattern (mean attention from t to t-1, averaged over t).
    print("\nPrevious-token attention strength per head "
          "(fraction of probability mass on the diagonal-1 offset):")
    for L in range(n_layers):
        attn = patterns[L].numpy()
        for h in range(n_heads):
            # Diagonal-1 = elements (t, t-1) for t >= 1.
            diag1 = np.array(
                [attn[h, t, t - 1] for t in range(1, T_total)]
            )
            print(f"  layer {L+1}, head {h}:  mean attn to t-1 = "
                  f"{diag1.mean():.3f}")


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    main(
        checkpoint_path=str(root / "results" / "checkpoint_layers_2.pt"),
        out_fig=str(root / "results" / "attention_patterns.png"),
    )
