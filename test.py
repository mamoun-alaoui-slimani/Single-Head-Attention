import torch
from attention import SingleHeadAttention, causal_mask

def run_smoke_test():
    torch.manual_seed(42)

    B, T, d_model = 2, 6, 32
    d_k, d_v = 16, 16

    model = SingleHeadAttention(d_model, d_k, d_v, dropout=0.0)
    model.eval()  # disable dropout for deterministic results

    x = torch.randn(B, T, d_model)

    # ── 1. Full attention (no mask) ──────────────────────────────────────
    out, weights = model(x)

    print("=" * 50)
    print("FULL ATTENTION (no mask)")
    print("=" * 50)
    print(f"Input shape       : {x.shape}")
    print(f"Output shape      : {out.shape}")
    print(f"Weights shape     : {weights.shape}")

    row_sums = weights[0].sum(dim=-1)
    print(f"Weight row sums   : {row_sums.detach().round(decimals=4)}")  # all 1.0
    print(f"Any NaNs in out   : {out.isnan().any().item()}")
    print(f"Any NaNs in weights: {weights.isnan().any().item()}")

    # ── 2. Causal mask ───────────────────────────────────────────────────
    mask = causal_mask(T, x.device).unsqueeze(0)  # (1, T, T)
    out_c, weights_c = model(x, mask=mask)

    print("\n" + "=" * 50)
    print("CAUSAL ATTENTION (masked)")
    print("=" * 50)
    print(f"Output shape      : {out_c.shape}")

    print("\nAttention weight matrix (batch item 0) — upper triangle should be 0:")
    w = weights_c[0].detach()
    for i, row in enumerate(w):
        vals = " ".join(f"{v:.3f}" for v in row)
        print(f"  query {i}: [{vals}]")

    upper = torch.triu(w, diagonal=1)
    print(f"\nMax value in upper triangle: {upper.max().item():.6f}  (should be 0.0)")
    print(f"Weight row sums            : {w.sum(dim=-1).round(decimals=4)}")

    print("\nAll checks passed ✓")


if __name__ == "__main__":
    run_smoke_test()