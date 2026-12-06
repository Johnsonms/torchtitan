# Validation index

Raw data (per-step CSVs, profiler inventories, scripts) is kept in a private notes repo and is available on request.

**Conventions**
- **Throughput:** median tok/s / GPU over the stated step window.
- **Runs:** "pairs" are alternating runs on the same node, same seed and data.
- **Speedups:** vs the recipe's default path unless stated.

## Nodes
- **B200:** 8× B200 (SM100), driver 595 / 580, CUDA 13.2 / 13.1.
- **B300:** 8× B300 (SM103), 275 GiB per GPU, host CPU capped at 2.3 GHz.
- **4-GPU B200 runs:** GPUs with full NVLink only (FSDP 4 / FSDP 3).

## T0: inventories (what each recipe launches, % of step)

| model | node | layout | tok/s / GPU | MFU | notes |
|---|---|---|---|---|---|
| Llama 3 8B | B200 / B300 | FSDP 8, seq 8192 | 23.1k / 24.2k | 42 / 44 % | GEMMs about 75 %, attn about 15 %, SwiGLU about 5 %, RMSNorm (vendored QuACK) about 2 % |
| Llama 3 70B | B200 / B300 | TP 8 | 1.63k / 1.70k | 28 % | TP comm 34–37 %, mostly exposed |
| Qwen3 14B | B200 | FSDP 8, full remat | 10.9k | 37 % | SwiGLU 3.4 % |
| Qwen3 30B-A3B | B200 / B300 | FSDP 8, EP 1 | 17.0k / 17.7k | 14 % | MoE grouped GEMM 20–22 % + glue 42–45 % |
| Qwen3.6 35B-A3B | B200 | FSDP 4 × TP 2, EP 8 | 10.5k | 8.6 % | all-to-all 24 %; MoE block about 56 % |
| DeepSeek-V3 16B | B200 (4 GPUs) | FSDP 4, EP 4 | ref 22.9k / Dist-MoE 38.4k | 16 / 26 % | Dist-MoE 1.67× over the reference |
| Qwen3.8-Flash-Next (8 layers) | B200 (4 GPUs) | Dist-MoE | 34.3k | 16 % | no candidate ≥ 1 % E2E |
| Moonlight-16B-A3B | B200 (3 GPUs) | FSDP 3, EP 1 | 17.3k | 12 % | comm 47 % (dist Muon) |
| GPT-OSS 20B | B300 | FSDP 8, EP 1 | 29.4k | 25 % | MoE block about 64 % |
| Qwen3.8 27B | B200 (4 GPUs) | FSDP 4, graph off | 5.9k | — | SwiGLU 2.4 % |

## T2: end to end

| model | arms | node / layout | runs × steps | result | loss |
|---|---|---|---|---|---|
| Qwen3 30B-A3B | A vs QuACK MoE (`recompute=True`) | B200, LB 24 | 4 A + 3 B × 300 | 16,94x vs 24,49x–24,52x (×1.446) | within A-vs-A |
| Qwen3 30B-A3B | A vs QuACK MoE (`recompute=False`) | B200, LB 8 | 2 + 2 × 300 | 17,02x vs 26,78x (×1.573) | within noise |
| Qwen3 30B-A3B | A, A+C, v2, v2+C, v3, v3+C | B200, LB 24 / 8 | 12 × 150 | ×1.094 / ×1.450 / ×1.683 / ×1.591 / ×1.772 | within noise |
| Qwen3 30B-A3B | A vs QuACK MoE (`recompute=True` / `False`) | B300, LB 8 | 3 A + 2 + 2 × 300 | ×1.371 / ×1.574 | within noise |
| Qwen3 30B-A3B | A vs v3+C | B300, LB 8 | 2 + 2 × 150 | ×1.748 | within noise |
| Qwen3 30B-A3B | Dist-MoE EP 8 | B200 LB 4 / B300 LB 8 | 300 | ramps to 25.2k / 26.9k | — |
| Qwen3.6 35B-A3B | A, A+C, v2, v2+C | B200, EP 1, graph off | 8 × 100 | ×1.072 / ×1.295 / ×1.451 | deterministic; Δ RMS about 0.025 |
| Moonlight-16B-A3B | stock, ±C, v2, v3 | B200 (3 GPUs) | 12 × 100 | +2.7 / +19.8 / +25.2 / +27.8 / +32.2 % | deterministic; Δ RMS about 0.0015 |
| GPT-OSS 20B | A, A+C, B, B+C | B300, LB 6, c4 | 8 × 150 (+5 × 300) | ×1.022 / ×1.156 / ×1.215 | within A-vs-A |
| GPT-OSS 20B | A, B, B+C | B200, LB 4, c4 | 5 × 150 | ×1.136 / ×1.183 | within A-vs-A |
| Llama 3 8B | base vs quack_mlp | B200 FSDP 4 / FSDP 8, B300 | 5–7 × 300 | +2.7 / +2.5 / +2.4–2.6 % | within noise |
| Qwen3 14B | base vs quack_mlp | B200 FSDP 4 | 5 × 150 | +0.6 % | within noise |
| Qwen3.5 9B | base / save-FFN / quack_mlp `recompute=False` | B200 (3 GPUs) | 2 each × 100 | 16.8k / 19.06k / 19.33k | within noise |
| Qwen3.8 27B | base vs quack_mlp | B200 FSDP 4 | 5 × 60 | −7.6 to −7.9 %; −2.2 % with the FFN saved | — |

C = fast combine (PR draft 1). The B200 4-GPU and 3-GPU rows used GPUs with full NVLink.

## Convergence (1000 steps, the recipe's lr schedule, c4)

| model | arms | seeds | mean loss, steps 900–1000 | verdict |
|---|---|---|---|---|
| Qwen3 30B-A3B, B200 | A / v2 / v3 | 0, 1 | 3.4968 / 3.4933 / 3.4999 and 3.5009 / 3.5008 / 3.4967 | arm gaps ≈ seed gaps: pass |
| Qwen3 30B-A3B, B300 | A / v3+C | 0, 1 | 3.5054 / 3.4986 and 3.4945 / 3.4903 | gaps < seed gap: pass |
| Qwen3 30B-A3B, B200 | A / A+C (fast combine alone) | 0 (same node; plus A on a second node) | 3.5013 / 3.4941 (A on the other node: 3.5092) | gap −0.0071 < A-vs-A noise across nodes (−0.0080) and seed range (−0.003 … +0.008): pass; ×1.079 tok/s over 1000 steps |
| Llama 3 8B, B200 FSDP 4 | base / quack_mlp | 2 runs each | 4.162 / 4.159 | pass |
| Qwen3.6 35B-A3B, B200 (400 steps) | A / v2 | 0–3 | mean gap +0.022, SE 0.016 | within seed noise |

## SM103 cross-check (8× B300, LB 16, 100 steps × 2 rounds, seed 0)
| model | ref | +C | v2 | v2+C | v3 | v3+C |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B (FSDP 8, EP 1) | 1.000 | 1.071 | 1.302 | **1.440** | — | — |
| Moonlight-16B-A3B (FSDP 8, EP 1) | 1.000 | 1.045 | 1.286 | 1.340 | 1.397 | **1.452** |

The ranking and the size of the fast-combine gain match B200. Moonlight's gains are larger here than on ttb3's 3-GPU B200 run (×1.32), because 4× the tokens per rank makes the expert block a larger share of the step. Qwen3.6 vs the recipe's EP 8 layout: A ×1.555, B+C ×2.240 (B200: ×1.62 / ×2.33). 100-step loss deltas between arms are within the run-to-run spread.

## Re-measure on quack-kernels main `23503ee` (vs `4caa030`, B200, 150 steps × 2 rounds)
- Qwen3 30B-A3B v3 + C: ×1.765 / ×1.764 vs A (old QuACK: ×1.767 / ×1.765). v2: unchanged.
- Llama 3 8B quack_mlp: +0.26 % / +0.47 % from the newer QuACK.
- RMSNorm: QuACK main = pin at our shapes. `quack.rmsnorm` fwd+bwd vs torch `F.rms_norm` is 1.14–1.16×, about 0.1–0.2 % of a step.
- Conclusion: no change to any result or recommendation.
