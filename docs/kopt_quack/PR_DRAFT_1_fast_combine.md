# PR draft 1: [ops] Fast deterministic MoE combine (fixed-order fp32 row index_add)

Branch: `kopt/tt-fast-combine-rb` (one commit on upstream main). Not opened.

## Summary (human-written)
<!-- OWNER: write 2–5 sentences yourself (problem, why this approach, what you checked). Do not use an AI tool for this section. -->

## Why
The MoE combine on the reference path, `torchtitan::deterministic_scatter_add` (called from `LocalTokenDispatcher._score_and_scatter_add`, shared by the local and all-to-all dispatchers), runs `scatter_add` under deterministic mode. ATen implements that as a sort plus `index_put_(accumulate=True)`. That path:
- runs at about 0.75 TB/s;
- **accumulates in bf16**, which the experiments `MODEL_COMPATIBILITY.md` already lists as a known issue;
- runs three times per MoE layer per step under full remat: forward, recompute, and the dx path.

On Qwen3 30B-A3B (FSDP 8, EP 1, full remat) it is 21 % of the step.

**Example** (Qwen3 30B-A3B, 196,608 tokens / GPU, top-8, D = 2048, bf16, CUDA-graph timing):
```
deterministic_scatter_add      10,675 us   ~0.75 TB/s   bf16 accumulate
deterministic_index_add (new)   1,345 us   ~6.0 TB/s    fp32 accumulate, fixed order
```

## What changed
- **Op.** `torchtitan/ops/scatter_add.py` is replaced by `torchtitan/ops/index_add.py`: `torchtitan::deterministic_index_add(out, index_N, src_ND)`, a row index_add.
  - It takes the 1-D row index that the only caller already has, instead of the expanded `(N, D)` scatter index.
  - Other shapes and mixed dtypes raise `ValueError`.
  - The old op is removed (no-BC rule).
- **Kernel.** `torchtitan/ops/index_add_kernel.py` is the Triton kernel.
  - On CUDA: a stable sort plus `searchsorted` gives per-row offsets with no host sync, so it is CUDA-graph safe. Then each target row sums its source rows in ascending source order in fp32 (fp64 for fp64) and rounds once.
  - CPU uses `index_add` in the accumulation dtype, with the same order and precision. **The CUDA result is bitwise equal to CPU.**
- **Backward:** unchanged in value. `grad_out` passes through, and `grad_src = grad_out.index_select(0, index)`.
- **Call site:** `token_dispatcher.py` passes `token_indices_N` directly.
- **Docs (mechanical):** experiments `MODEL_COMPATIBILITY.md`, `add_moe_model/SKILL.md`, and a stale TODO in `varlen_attn.py`.

## Alternatives considered
- **Non-deterministic atomic `scatter_add`:** fast, but breaks determinism.
- **An override instead of a core change:** this needs one subclass per dispatcher, and the combine sits on the main path of every reference-path MoE model.
- **Keeping `(N, D)` index support:** the only caller passes one target row per source row. Generality costs speed and adds no use.

## Numerics / performance
- **Numerics change (intentional).**
  - The rel. L2 error vs fp64 drops to **1.66e-3, from 3.68e-3**.
  - Results are bitwise repeatable run to run, but not bitwise equal to the old op: about half of the elements differ by one bf16 rounding. **Golden losses of the MoE integration tests change and need regenerating.**
- **End to end** (B200, same node, alternating runs, 150 steps, median tok/s / GPU). The fast combine improves the reference path on its own, and stacks with PR draft 2:

| model (recipe layout) | reference | + fast combine | Δ |
|---|---|---|---|
| Qwen3 30B-A3B (FSDP 8, EP 1, LB 24) | 17,020 / 16,989 | 18,634 / 18,563 | **+9.4 %** |
| Qwen3.6 35B-A3B (FSDP 8, EP 1, graph off) | 16,877 / 16,825 | 18,045 / 18,088 | **+7.2 %** |
| Moonlight-16B-A3B (FSDP 3, EP 1) | 17,304 | 17,770 | +2.7 % |
| GPT-OSS 20B (B300, LB 6) | 29,628 | 30,290 | +2.2 % |

  Peak memory is unchanged. The 150-step loss Δ is within same-arm noise.
- **Convergence.** Qwen3 30B-A3B, reference vs reference + fast combine, 1000 steps, seed 0, same node (B200): mean loss over steps 900–1000 is 3.5013 vs 3.4941 (gap −0.0071). That is smaller than the A-vs-A gap between two nodes (−0.0080) and inside the seed-to-seed range (−0.003 … +0.008). Throughput is ×1.079 over the 1000 steps.
  - On top of PR draft 2, a 1000-step × 2-seed check already passes (B300): the gaps are −0.0068 / −0.0042, against a seed gap of −0.0109 / −0.0083.

## Testing
- **`tests/unit_tests/gpu/ops/test_index_add.py`:**
  - CUDA is bitwise equal to the fixed-order fp32 reference, for bf16 and fp32. The cases have 0, 1 and many rows per target, D = 2304 (two column blocks), and a nonzero base.
  - The forward and `grad_src` are bitwise repeatable, in eager and under `torch.compile(fullgraph=True)`.
  - CUDA-graph capture, then replay with new routing, equals eager.
- **`tests/unit_tests/cpu/ops/test_index_add.py`:** the op matches `index_add` and its gradient in fp64, and the contract errors raise.
- **Mutation checks:** bf16 accumulation fails the bitwise reference test, and a wrong source order fails two tests.
- **Lint:** pre-commit hooks pass on the changed files.

## AI assistance
Per the PyTorch AI policy: an AI coding assistant (Claude Code) was used to write the kernel, the tests and the benchmarks. The author reviewed the change and checked the numbers and every claim above.
