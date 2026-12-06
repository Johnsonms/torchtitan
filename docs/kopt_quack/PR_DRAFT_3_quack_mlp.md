# PR draft 3: [recipes] QuACK fused dense MLP override (quack_mlp)

> **NOT RECOMMENDED for upstream.** The gain is small and recipe-dependent, and it is a regression on Qwen3.8 27B. It is kept as a reference and for per-recipe opt-in A/Bs.

Branch: `kopt/tt-quack-mlp-rb`, or the third commit of `kopt/tt-quack-stack-rb`. Not opened.

## Summary (human-written)
<!-- OWNER: write this yourself if this is ever opened. -->

## What it does
- `torchtitan_recipes/overrides/quack_mlp.py` replaces each exact `DenseFeedForward` with `QuackDenseFeedForward`: w13 + SwiGLU + w2 through QuACK's `mlp_func` (`gemm_gated` / `gemm_dgated`, tuned).
- The parameter layout is unchanged, so checkpoints are interchangeable.
- It runs as custom ops with fake implementations and autograd, wrapped in a remat region.
- The flag `recompute: bool | None` set to `False` keeps the FFN out of activation remat.
- Unsupported configs raise: bias, quantization, LoRA, async TP, a non-SwiGLU activation, dims not divisible by 16, TP > 1 (checked at the first forward), and a non-bf16/fp16 dtype.

## Measured

| model / recipe | result |
|---|---|
| Llama 3 8B (FSDP 4 / 8, B200; B300) | +2.5–2.7 % / +2.4–2.6 %. 1000 steps × 4 runs on c4: mean loss 4.162 vs 4.159 (same-arm spread 0.011) |
| Qwen3.5 9B (full remat) | +1.1 % as packaged. With `recompute=False`, +15.1 %, but +13.5 % of that comes from not recomputing the FFN (the same gain with `save_regions`, no QuACK), so QuACK's own share is +1.4 % |
| Qwen3 14B | +0.5–0.8 % |
| Qwen3.8 27B | **−2 to −8 %** (QuACK GEMMs at 5120 / 17408 only tie cuBLAS + Inductor SwiGLU in isolation) |

## Testing
40 tests pass (incl. `test_recompute_false_skips_replay`, opcheck, compile fullgraph, raise paths); lint clean.

## AI assistance
Per the PyTorch AI policy: an AI coding assistant (Claude Code) was used to write the override, the tests and the benchmarks. The author reviewed the change and checked the numbers and every claim above.
