"""Explicit FP32 unmasked SDPA integration. Install the torch and gl extras."""
import torch
import helixcore as hc

torch.manual_seed(5)
with torch.inference_mode():
    q, k, v = torch.randn(3, 1, 2, 1024, 64)
    matrices = [t[0, 0].numpy() for t in (q, k, v)]
    plan = hc.AttentionPlan.tune(hc.Device("opengl"), *matrices, repeats=3)
    output = plan.torch_sdpa(q, k, v)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(output, reference, atol=1e-4, rtol=1e-3)
    print(f"{plan.rows} GPU rows, maximum error {float((reference-output).abs().max()):.3g}")
