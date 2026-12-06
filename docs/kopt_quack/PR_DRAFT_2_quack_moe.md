# PR draft 2: [recipes] QuACK MoE expert-block override (opt-in, EP 1)

Branch: `kopt/tt-quack-moe-rb` (standalone), or the second commit of `kopt/tt-quack-stack-rb` (on top of PR draft 1). Not opened.

## Summary (human-written)
<!-- OWNER: write 2–5 sentences yourself. Do not use an AI tool for this section. -->

## Why
On the reference MoE path, a routed-expert layer is made of several separate steps:
- a token gather;
- the `_grouped_mm` w13 GEMM;
- SwiGLU;
- the w2 GEMM;
- an fp32 routing-score multiply with casts;
- a scatter-add combine.

On Qwen3 30B-A3B (FSDP 8, EP 1) the glue around the two grouped GEMMs (gather, score multiply, casts, scatter-add) is **about 42–45 % of the step**, twice the GEMM time itself.

QuACK fuses most of this into its varlen GEMMs, with no QuACK changes needed:
- the w13 GEMM gathers its input through `A_idx` and applies SwiGLU in its epilogue (`gemm_gated`, concat layout);
- the w2 GEMM applies the per-row routing score through `scaled_mm` with a ColVec scale;
- the backward is one `gemm_dgated` (dout gather + score scale + dSwiGLU + dscore reduction), plus varlen-K wgrads.

**Example** (Qwen3 30B-A3B, one MoE layer per microbatch, B200, CUDA graph):
```
                    fwd      fwd+bwd   with full remat (2·fwd + bwd)
reference          39.9 ms   114.4 ms   153.7 ms
quack_moe          14.4 ms    45.8 ms    60.0 ms   (2.56x)
Dist-MoE (EP 8)    16.1 ms    69.9 ms    (not remat-ed)
```

## What changed
- **`torchtitan_recipes/overrides/quack_moe.py`:** an `@override` on exact `RoutedExperts.Config`, which builds one of two classes:
  - `QuackRoutedExperts` for standard SwiGLU experts;
  - `QuackGptOssRoutedExperts` for GPT-OSS experts (`ClampedSwiGLU(1.702, 7)` + biased `GptOssGroupedLinear`).

  Both run the experts as custom ops with fake implementations and autograd. The flag `recompute: bool = True` set to `False` excludes the block from activation remat, the way torchtitan treats Dist-MoE.
- **Explicit errors (no silent fallback):**
  - **at config time:** unsupported activation / projection / dispatcher;
  - **at build time:** SM < 90 or QuACK missing;
  - **at first forward:** an EP group.
- **`tests/unit_tests/gpu/recipes/test_quack_moe_override.py`:** 16 tests (7 SwiGLU + 9 GPT-OSS).
- **`torchtitan/config/OVERRIDE.md`:** a worked example.
- **Usage:** `config.override.imports = [("torchtitan_recipes.overrides.quack_moe.quack_moe", {"recompute": False})]`

## Alternatives considered
- **Extending Dist-MoE:** its expert kernels already fuse comm with the GEMMs. Swapping only the GEMMs loses that overlap (prototype: about −5 % at best on DSv3).
- **An EP > 1 version on the reference all-to-all dispatcher:** it is correct, but only +2 % because comm dominates. It is not included.

## Numerics / performance

End to end, full models, against the recipe's default path, median of ≥ 2 runs per arm on the same node:

| model | arm | B200 | B300 | peak memory |
|---|---|---|---|---|
| Qwen3 30B-A3B (FSDP 8, EP 1, full remat) | `recompute=True` | ×1.45 (LB 24) | ×1.37 (LB 8) | 170 → 138.5 GiB (LB 24) |
| | `recompute=False` | ×1.59 (LB 8) | ×1.57 | 99 → 171 GiB (LB 8) |
| | `recompute=False` + PR draft 1 | **×1.77** | **×1.75** | same |
| Qwen3.6 35B-A3B (EP 1) | `recompute=True` | ×1.295 (×1.45 with draft 1) | ×1.302 (×1.440 with draft 1, LB 16) | −16 / −21 GiB |
| Moonlight-16B-A3B | `recompute=True` / `recompute=False` | +19.8 % / +27.8 % (FSDP 3, LB 4) | +28.6 % / +39.7 % (FSDP 8, LB 16; +45.2 % with draft 1) | −2 / +31 GiB (B200); −6 / +125 GiB (B300, LB 16) |
| GPT-OSS 20B (no remat) | default | ×1.136 (LB 4) | ×1.156 (LB 6) | −52 / −78 GiB |

- **vs Dist-MoE (Qwen3 30B-A3B, steady state, steps 200–300):** with `recompute=False` this is 6–7 % faster than Dist-MoE EP 8; with `recompute=True` it is 3–6 % slower but uses about 40 % of Dist-MoE's memory.
- **Convergence:**
  - Qwen3 30B-A3B: A / `recompute=True` / `recompute=False`, 1000 steps × 2 seeds (B200). The arm gaps are −0.0042 … +0.0067, against seed gaps of −0.0032 … +0.0075.
  - Qwen3 30B-A3B: `recompute=False` + draft 1, 1000 steps × 2 seeds (B300): pass.
  - Qwen3.6: 4 seeds × 400 steps, mean gap +0.022 (SE 0.016).
  - GPT-OSS: 300 steps on c4, within A-vs-A noise.
- **Grads:** at least as close to fp32 as the reference for x / scores / w13 / w2 (and b13 / b2 for GPT-OSS; the bias grads are 10–20× closer, because the reference reduces them in bf16).

## Testing
- **GPU tests:** forward and all grads vs an fp32 reference within 1.25× of the stock error. An expert that gets no tokens must have zero grads. Also covered:
  - `recompute=False`;
  - `torch.compile(fullgraph=True)`;
  - `opcheck` on all ops;
  - the error paths;
  - GPT-OSS clamping-active cases.
- **Mutation checks** fail as expected.
- **Lint:** clean, with `pyrefly: ignore-errors` at file top, as other optional-dependency overrides do.

## Open question for maintainers
This depends on `quack-kernels` (tested on main `4caa030`; `tuned=False`, no runtime autotuning). Given the minimal-dependency rule, should it live in `torchtitan_recipes/overrides/` (opt-in, like `fused_swiglu`), in `experiments/`, or in an external package?

## AI assistance
Per the PyTorch AI policy: an AI coding assistant (Claude Code) was used to write the override, the tests and the benchmarks. The author reviewed the change and checked the numbers and every claim above.
