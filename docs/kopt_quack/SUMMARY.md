# QuACK kernels in TorchTitan training: technical summary

*Status: working notes on a fork branch. No upstream PR has been opened.*

## Goal

We took popular and recent TorchTitan models and asked which of the kernels their training actually runs could be replaced by an existing [QuACK](https://github.com/Dao-AILab/quack) kernel. For each candidate we compared the two kernels on the model's real shapes. Where QuACK was faster, we checked whether end-to-end training throughput improved stably and convergence was unchanged. Only those candidates are proposed for integration.

## Setup

- **Hardware:** 8× B200 (SM100) nodes and an 8× B300 (SM103) node.
- **Software:**
  - torch `2.17.0.dev20261204+cu132`, FA4 `4.0.0b42`, torchao `0.19.0.dev20261119`;
  - torchtitan at `ac6754447b` (the code is rebased onto a later main on these branches);
  - quack-kernels main `4caa030`, plus a re-check on `23503ee`.
- **Configs:** each model's recipe defaults (local-compile regions, remat, accelerator graphs), unless a deviation is stated.

## Method

1. **T0, inventory.** Profile each recipe (steps 20–23) and record the kernel each op actually launches, with its local shapes, dtype and share of the step. Then map each op to a QuACK candidate.
2. **T1, kernels.** Compare QuACK against the kernel the model actually runs: Inductor / cuBLAS / CUTLASS / Dist-MoE, never eager PyTorch when the model is compiled. Use the real shapes, time fwd / bwd / fwd+bwd **under CUDA-graph replay**, run each arm in its own process with alternating order over ≥ 5 rounds, and check correctness against fp32.
   - Eager timing overstated two early candidates (1.41× became 1.07× under a graph), so every T1 number here is graph-timed.
   - Gate to T2: ≥ 1.10× fwd+bwd and ≥ 1 % expected end-to-end gain.
3. **T2, end to end.** Integrate as an opt-in override: custom ops with fake implementations and autograd, no graph breaks, FSDP2- and remat-compatible.
   - **Throughput:** A/B runs in alternating order (A B A B …), on the same node, with the same seed and data, plus an A-vs-A run for noise.
   - **Convergence:** 1000-step runs on two seeds for every proposed change.

## Results (end to end, full models, vs the recipe's default path)

| model | change | B200 | B300 | memory | convergence |
|---|---|---|---|---|---|
| Qwen3 30B-A3B (layout: FSDP 8, EP 1) | QuACK MoE, `recompute=True` | ×1.45 | ×1.37 | −31 GiB | 1000 steps × 2 seeds: pass |
| Qwen3 30B-A3B | QuACK MoE, `recompute=False` | ×1.57–1.59 | ×1.57 | +72 GiB vs above | 1000 steps × 2 seeds: pass |
| Qwen3 30B-A3B | **QuACK MoE (`recompute=False`) + fast combine** | **×1.77** | **×1.75** | same | 1000 steps × 2 seeds (B300): pass |
| Qwen3 30B-A3B | fast combine only (no QuACK) | ×1.094 (150 steps); ×1.079 (1000 steps) | — | same | 1000 steps, seed 0, same node: pass (gap −0.0071 < node-to-node noise) |
| Qwen3.6 35B-A3B (EP 1) | QuACK MoE + fast combine | ×1.45 (×2.33 vs the recipe's EP 8 layout) | ×1.44 (×2.24 vs the recipe layout) | −16 GiB | 4 seeds × 400 steps: pass (QuACK MoE) |
| Moonlight-16B-A3B | QuACK MoE (`recompute=False`) + fast combine | ×1.32 (3 GPUs, LB 4) | ×1.45 (8 GPUs, LB 16) | +31 GiB | short runs: within noise |
| GPT-OSS 20B | QuACK MoE (ClampedSwiGLU + biases) + fast combine | ×1.18 | ×1.22 | −52 / −78 GiB | 300 steps on c4: within noise |
| Llama 3 8B | QuACK dense MLP | +2.5–2.7 % | +2.4–2.6 % | ≈ | 1000 steps × 4 runs: pass |

"Fast combine" is a core change that does not depend on QuACK (PR draft 1). Every throughput number is a median over ≥ 2 runs per arm; repeats agree within 0.5 %.

## What did not work

- **The dense QuACK MLP is not a general win.**
  - Qwen3 14B: +0.5–0.8 %.
  - Qwen3.5 9B: +1.4 % from QuACK itself.
  - **Qwen3.8 27B: −2 to −8 %.** At these MLP dims (5120 / 17408), QuACK's gated GEMMs only tie cuBLAS + Inductor SwiGLU in isolation, and lose inside the step.
  - Llama 3 70B: SwiGLU is only 1.4 % of its step.
- **Dist-MoE recipes (DeepSeek-V3, Qwen3.8-Flash-Next).** The QuACK MoE override is EP 1 only.
  - An EP > 1 prototype (QuACK experts between the all-to-all dispatch and combine) is correct but gives only +2 %, because comm / dispatch dominates.
  - Other candidates were each under 1 % end to end: Dist-MoE wgrad, shared-expert SwiGLU, linear-CE, Muon X·Xᵀ via `gemm_symmetric`, and top-k.
- **RMSNorm / CE / top-k.** The torch nightly already ships a vendored QuACK (0.6.4) for eager `rms_norm`, `linear_cross_entropy` and `topk`. QuACK main vs the vendored copy is 1.16× on RMSNorm, about 0.3 % end to end.

## Findings outside QuACK

- **MoE combine.** `torchtitan::deterministic_scatter_add` (sort + `index_put_` accumulate, bf16 accumulation, about 0.75 TB/s) was up to 21 % of a Qwen3 30B-A3B step. A fixed-order fp32 gather-sum is 7–8× faster and closer to fp32 (PR draft 1).
- **Single-node layout.** For Qwen3 30B-A3B and Qwen3.6 35B-A3B on one node, EP 1 (FSDP 8) is about 1.6× faster than the recipes' EP 8: the all-to-all is 47–51 % of the EP 8 step.
- **Remat.** For full-remat recipes, saving the FFN gives +13–16 % at a memory cost: Qwen3 14B with `ActivationRematConfig(save_regions=["feed_forward.*"])`, and Qwen3.5 9B.
- **Llama 3 70B.** Async TP is not enabled in the recipe, and TP collectives are about 34 % of the step and mostly exposed. Not measured with async TP.
- **Dist-MoE on Qwen3 30B-A3B.**
  - `scratch_capacity_factor=4.0` faults at the first CUDA-graph replay because of early routing imbalance; 8.0 works.
  - Throughput ramps from about 18k to about 27k tok/s over about 150 steps as the router balances, so short benchmarks understate it.
  - At steady state, QuACK MoE with `recompute=False` is 6–7 % faster than Dist-MoE, and with `recompute=True` it is 3–6 % slower but uses about 40 % of the memory.

## Deliverables (branches on this fork)

| branch | content |
|---|---|
| `kopt/tt-fast-combine-rb` | PR draft 1: fast deterministic MoE combine (core, no new dependency) |
| `kopt/tt-quack-moe-rb` | PR draft 2: `quack_moe` override (QuACK dependency, opt-in) |
| `kopt/tt-quack-mlp-rb` | PR draft 3: `quack_mlp` override (not recommended for upstream) |
| `kopt/tt-quack-stack-rb` | 1 → 2 → 3 stacked, so they apply together |
| `kopt/tt-quack-report` | these docs only |

## Open questions for maintainers

1. Should QuACK-dependent overrides live in `torchtitan_recipes/overrides/`, in `experiments/`, or in an external package, given the minimal-dependency rule?
2. The fast combine changes golden losses for the MoE integration tests (fp32 instead of bf16 accumulation). Regenerate them in the PR, or have CI do it?
3. Recipe defaults: EP 1 for single-node Qwen3 MoE, async TP for Llama 3 70B, the remat policy for full-remat dense recipes, and Dist-MoE's `scratch_capacity_factor`. Are these worth separate issues?
