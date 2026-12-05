# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyrefly: ignore-errors

"""Dense SwiGLU feed-forward computed with QuACK fused gated GEMMs.

``quack_mlp`` replaces every exact ``DenseFeedForward.Config`` with
``QuackDenseFeedForward``. Parameters and layout are unchanged (``w13.weight`` is
``[2, F, D]`` = ``[gate; up]``, ``w2.weight`` is ``[D, F]``), so checkpoints are
interchangeable. Forward and backward run QuACK
(https://github.com/Dao-AILab/quack) CuTe DSL GEMMs with the activation fused
into their epilogues:

- forward: ``preact_T2F, postact_TF = gemm_gated(x_TD, w13^T)`` (SwiGLU epilogue,
  concat ``[gate; up]`` layout), then ``out_TD = gemm(postact_TF, w2^T)``;
- backward: ``dpreact_T2F, postact_TF = gemm_dgated(dout_TD, w2, preact_T2F)``
  (dSwiGLU epilogue, recomputes ``postact``), then ``dw2``, ``dx`` and ``dw13``.

This removes the separate SwiGLU forward, its replay in backward under activation
remat, and the SwiGLU backward. On Llama 3 8B (B200, FSDP 4, seq 8192, 5
sequences per rank, whole-step CUDA graph, default remat) it gave +2.5 to +2.7 %
tokens/s in every A/B pair at +0.4 % peak memory, with 1000-step C4 loss inside
run-to-run noise.

Saved for backward: ``x``, ``w13``, ``w2`` and ``preact`` ``[T, 2F]``; the default
path saves ``gate_up`` ``[T, 2F]``, so activation memory is unchanged. The call
is a model-declared remat region (``<fqn>.quack_mlp``). The default remat policy
saves it; a policy that recomputes it reruns both GEMMs. ``FullActivationRematConfig``
recomputes it, which leaves only the fusion gain. ``Config.recompute=False`` keeps the op
out of recomputation under any policy (``preact`` [T, 2F] is saved, as under the default
policy). On Qwen3.5 9B (full remat, 3x B200, 32k tokens/rank) it raised tokens/s by 15 % at
+1.5 GiB per layer; most of that is the skipped FFN rerun, which saving the default FFN's own
regions also gives (+13.5 %), so the QuACK kernels' share is about +1.5 %.
``None`` (default) leaves the decision to the remat policy.

Supported: FSDP / data parallel (each rank sees unsharded weights at call time),
bias-free ``Linear`` / ``ColumnParallelLinear`` / ``RowParallelLinear``
projections (the TP wrappers are no-ops at TP 1), the plain ``SwiGLU`` activation,
``D`` and ``F`` multiples of 16, bf16 or fp16 activations, SM90 / SM100-family
GPUs with ``quack-kernels`` installed. Anything else raises ``ValueError``:
quantized, LoRA or async-TP projections and missing QuACK / unsupported GPUs at
config time; a TP degree above 1 or fp32 activations at the first forward.

Autotune: with ``tuned=True`` (default) QuACK benchmarks GEMM configs the first
time it sees a shape and caches the choice on disk (``QUACK_CACHE_DIR``). It
takes minutes per shape set and must not run during CUDA-graph capture: run one
forward and backward at the training shapes on one GPU before training. The
measured gain needs the tuned configs; ``tuned=False`` uses QuACK's default
configs (about +0.6 %).
"""

# Shape suffixes: T tokens, D model dim, F FFN hidden dim, 2F stacked gate and up.

from dataclasses import dataclass

import torch
import torch_remat as remat
from torch import Tensor

from torchtitan.config import derive, override
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)

__all__ = ["QuackDenseFeedForward", "quack_mlp"]

# QuACK's MLP kernels require D and F to be multiples of 16.
_ALIGN = 16
_DROP = " Remove the quack_mlp override to use the default feed-forward."


@torch.library.custom_op(
    "torchtitan::quack_mlp_forward", mutates_args=(), device_types="cuda"
)
def quack_mlp_forward(
    x_TD: Tensor, w13_2FD: Tensor, w2_DF: Tensor, tuned: bool
) -> tuple[Tensor, Tensor]:
    """Return ``(out_TD, preact_T2F)``; ``w13_2FD`` is concat ``[gate; up]``."""
    from quack.gemm_interface import gemm, gemm_gated

    preact_T2F, postact_TF = gemm_gated(
        x_TD,
        w13_2FD.T,
        activation="swiglu",
        concat_layout=("B", "bias"),
        store_preact=True,
        tuned=tuned,
    )
    return gemm(postact_TF, w2_DF.T, tuned=tuned), preact_T2F


@quack_mlp_forward.register_fake
def _quack_mlp_forward_fake(
    x_TD: Tensor, w13_2FD: Tensor, w2_DF: Tensor, tuned: bool
) -> tuple[Tensor, Tensor]:
    num_tokens = x_TD.shape[0]
    return x_TD.new_empty(num_tokens, w2_DF.shape[0]), x_TD.new_empty(
        num_tokens, w13_2FD.shape[0]
    )


@torch.library.custom_op(
    "torchtitan::quack_mlp_backward", mutates_args=(), device_types="cuda"
)
def quack_mlp_backward(
    dout_TD: Tensor,
    x_TD: Tensor,
    w13_2FD: Tensor,
    w2_DF: Tensor,
    preact_T2F: Tensor,
    tuned: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(dx_TD, dw13_2FD, dw2_DF)`` for ``quack_mlp_forward``."""
    from quack.gemm_interface import gemm, gemm_dgated

    dout_TD = dout_TD.contiguous()
    dpreact_T2F, postact_TF = gemm_dgated(
        dout_TD,
        w2_DF,
        preact_T2F,
        activation="swiglu",
        dynamic_scheduler=True,
        tuned=tuned,
    )
    dw2_DF = gemm(
        dout_TD.T,
        postact_TF,
        dynamic_scheduler=True,
        out_dtype=w2_DF.dtype,
        tuned=tuned,
    )
    dx_TD = gemm(
        dpreact_T2F, w13_2FD, dynamic_scheduler=True, concat_layout=("B",), tuned=tuned
    )
    dw13_2FD = gemm(
        dpreact_T2F.T,
        x_TD,
        dynamic_scheduler=True,
        concat_layout=("out",),
        out_dtype=w13_2FD.dtype,
        tuned=tuned,
    )
    return dx_TD, dw13_2FD, dw2_DF


@quack_mlp_backward.register_fake
def _quack_mlp_backward_fake(
    dout_TD: Tensor,
    x_TD: Tensor,
    w13_2FD: Tensor,
    w2_DF: Tensor,
    preact_T2F: Tensor,
    tuned: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(x_TD), torch.empty_like(w13_2FD), torch.empty_like(w2_DF)


def _setup_context(ctx, inputs, output):
    x_TD, w13_2FD, w2_DF, tuned = inputs
    _, preact_T2F = output
    ctx.tuned = tuned
    ctx.save_for_backward(x_TD, w13_2FD, w2_DF, preact_T2F)


def _backward(ctx, dout_TD, _dpreact_T2F):
    x_TD, w13_2FD, w2_DF, preact_T2F = ctx.saved_tensors
    dx_TD, dw13_2FD, dw2_DF = quack_mlp_backward(
        dout_TD, x_TD, w13_2FD, w2_DF, preact_T2F, ctx.tuned
    )
    return dx_TD, dw13_2FD, dw2_DF, None


quack_mlp_forward.register_autograd(_backward, setup_context=_setup_context)


def _check_quack_runtime() -> None:
    try:
        import quack.gemm_interface  # noqa: F401
    except ImportError as e:
        raise ValueError(
            "quack_mlp needs quack-kernels (pip install quack-kernels)." + _DROP
        ) from e
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None or accelerator.type != "cuda":
        raise ValueError("quack_mlp needs a CUDA GPU." + _DROP)
    major, _ = torch.cuda.get_device_capability()
    if major not in (9, 10):
        raise ValueError(
            f"quack_mlp needs an SM90 or SM100-family GPU; got SM{major}x." + _DROP
        )


class QuackDenseFeedForward(DenseFeedForward):
    """``DenseFeedForward`` whose SwiGLU MLP runs as one QuACK fused op."""

    @dataclass(kw_only=True, slots=True)
    class Config(DenseFeedForward.Config):
        tuned: bool = True
        """Use QuACK's autotuned GEMM configs. Warm the cache before training."""

        recompute: bool | None = None
        """Remat decision for the fused op. ``None``: the activation remat policy
        decides (region ``<fqn>.quack_mlp``). ``False``: never recompute it, even under
        full remat; saves ``preact`` [T, 2F] per layer. ``True``: always recompute
        it."""

        def __post_init__(self) -> None:
            for name, linear, allowed in (
                ("w13", self.w13, (Linear.Config, ColumnParallelLinear.Config)),
                ("w2", self.w2, (Linear.Config, RowParallelLinear.Config)),
            ):
                if type(linear) not in allowed or linear.bias:
                    raise ValueError(
                        f"quack_mlp needs a bias-free Linear {name} without "
                        f"quantization, LoRA or async TP; got "
                        f"{type(linear).__qualname__} (bias={linear.bias})." + _DROP
                    )
            if type(self.activation_fn) is not SwiGLU.Config:
                raise ValueError(
                    "quack_mlp only implements SwiGLU; got "
                    f"{type(self.activation_fn).__qualname__}." + _DROP
                )
            for name, size in (
                ("dim", self.w13.in_features),
                ("hidden_dim", self.w13.out_features),
            ):
                if size % _ALIGN:
                    raise ValueError(
                        f"quack_mlp needs {name} divisible by {_ALIGN}; got {size}."
                        + _DROP
                    )
            _check_quack_runtime()

    def __init__(self, config: Config):
        super().__init__(config)
        self.tuned = config.tuned
        self.recompute = config.recompute

    def forward(self, x: Tensor) -> Tensor:
        # The fused op computes the whole MLP locally, so it would skip the
        # tensor-parallel gather and reduce that ColumnParallelLinear and
        # RowParallelLinear issue. TP degree comes from the mesh, not the config.
        if spmd_mesh_group(MeshAxisName.TP) is not None:
            raise ValueError("quack_mlp does not support tensor parallelism." + _DROP)
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"quack_mlp needs bf16 or fp16 activations; got {x.dtype}." + _DROP
            )
        dim = x.shape[-1]
        w2_DF = self.w2.weight
        recompute = (
            self.remat_should_recompute("quack_mlp")
            if self.recompute is None
            else self.recompute
        )
        out_TD, _ = remat.region(
            quack_mlp_forward,
            self.remat_region_name("quack_mlp"),
            recompute=recompute,
        )(x.reshape(-1, dim), self.w13.weight.reshape(-1, dim), w2_DF, self.tuned)
        return out_TD.view(*x.shape[:-1], w2_DF.shape[0])


@override(
    target=DenseFeedForward.Config,
    exact=True,
    description="Run the dense SwiGLU feed-forward with QuACK fused gated GEMMs.",
)
def quack_mlp(
    cfg: DenseFeedForward.Config, *, recompute: bool | None = None
) -> QuackDenseFeedForward.Config:
    return derive(cfg, QuackDenseFeedForward.Config, recompute=recompute)
