"""Phase 2 deliverable (b): ablation study isolating the induction circuit.

We measure the second-half-only loss under several conditions:
  - baseline (no ablation)
  - each single head ablated (8 conditions for the 2-layer model)
  - the most-suspect layer-1 head + the most-suspect layer-2 head together

The circuit hypothesis predicts: ablating the previous-token head OR the
induction head should each substantially increase second-half loss, and
ablating both together should drive loss close to the 1-layer baseline.
"""

from pathlib import Path
import json

from src.analysis import (
    load_model, make_eval_batch, compute_second_half_loss,
)


def main(
    checkpoint_path: str = "results/checkpoint_layers_2.pt",
    out_json: str = "results/ablation_results.json",
    batch_size: int = 256,
) -> None:
    model, cfg = load_model(checkpoint_path)
    eval_batch, loss_mask = make_eval_batch(
        cfg, batch_size=batch_size, seed=12345,
    )

    n_layers = cfg.n_layers
    n_heads = cfg.n_heads

    # Baseline.
    baseline = compute_second_half_loss(model, eval_batch, loss_mask)
    print(f"Baseline second-half loss (no ablation): {baseline:.4f} nats\n")

    # Single-head ablations.
    single_results = {}
    print("Single-head ablation (delta = ablated - baseline):")
    print(f"  {'head':<22s}  {'loss [nats]':>12s}  {'delta':>10s}")
    for L in range(n_layers):
        for h in range(n_heads):
            loss = compute_second_half_loss(
                model, eval_batch, loss_mask,
                ablations={L: [h]},
            )
            key = f"L{L+1}_H{h}"
            single_results[key] = loss
            print(f"  layer {L+1}, head {h}:        "
                  f"{loss:>12.4f}  {loss - baseline:>+10.4f}")

    # Pairwise ablation: the most-impactful layer-1 head + most-impactful
    # layer-2 head.
    l1_results = {h: single_results[f"L1_H{h}"] for h in range(n_heads)}
    l2_results = {h: single_results[f"L2_H{h}"] for h in range(n_heads)}
    worst_l1_head = max(l1_results, key=l1_results.get)
    worst_l2_head = max(l2_results, key=l2_results.get)

    pair_loss = compute_second_half_loss(
        model, eval_batch, loss_mask,
        ablations={0: [worst_l1_head], 1: [worst_l2_head]},
    )

    print(f"\nMost-impactful single heads:")
    print(f"  layer 1, head {worst_l1_head}  "
          f"(single-ablation loss = {l1_results[worst_l1_head]:.4f})")
    print(f"  layer 2, head {worst_l2_head}  "
          f"(single-ablation loss = {l2_results[worst_l2_head]:.4f})")
    print(f"\nAblating both together:")
    print(f"  second-half loss = {pair_loss:.4f} nats   "
          f"(delta vs. baseline = {pair_loss - baseline:+.4f})")
    print(f"  (Phase 1 1-layer baseline = 1.34 nats for reference)")

    # Persist for the report.
    record = {
        "baseline": baseline,
        "single_ablations": single_results,
        "worst_layer_1_head": worst_l1_head,
        "worst_layer_2_head": worst_l2_head,
        "pair_ablation_loss": pair_loss,
        "one_layer_baseline_loss_phase1": 1.34,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(record, f, indent=2)
    print(f"\nSaved ablation results to {out_json}")


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    main(
        checkpoint_path=str(root / "results" / "checkpoint_layers_2.pt"),
        out_json=str(root / "results" / "ablation_results.json"),
    )

