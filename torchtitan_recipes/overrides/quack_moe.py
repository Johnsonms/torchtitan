# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyrefly: ignore-errors

"""QuACK expert-block override for the reference (non-Dist-MoE) MoE path.

``quack_moe`` replaces ``RoutedExperts`` with ``QuackRoutedExperts``, which runs
the local expert block (dispatch gather, w13 + SwiGLU, w2 + routing-score scale,
combine) as two ``torch.library`` custom ops built on QuACK's varlen CuTe DSL
GEMMs (https://github.com/Dao-AILab/quack):

- forward: ``gemm_gated`` gathers the routed tokens (``A_idx``) and applies SwiGLU
  in the w13 epilogue; ``scaled_mm`` scales each w2 output row by its routing
  score; the combine is a fixed-order fp32 index_add over the score-weighted
  bf16 rows (stock instead weights and sums in fp32 by router order).
- backward: one ``gemm_dgated`` gathers the output gradient, applies the score,
  runs the SwiGLU backward and reduces the score gradient; the weight gradients
  are varlen-K GEMMs.

Weights are read as ``GroupedLinear`` stores them: ``w13.weight`` ``(E, 2, F, D)``
as ``[gate; up]`` (QuACK ``concat_layout``) and ``w2.weight`` ``(E, D, F)``. All
offsets stay on the device, so the block is CUDA-graph safe.

Unsupported setups raise ``ValueError`` instead of falling back: the config must use
the stock ``SwiGLU``, no output postprocess, and the local or all-to-all token
dispatcher (checked at config time); building needs a CUDA device with compute
capability 9.0 or newer and the ``quack`` package; and the forward raises when an EP
group exists (EP > 1 is not supported).

GPT-OSS experts are dispatched by config: when the experts use ``ClampedSwiGLU``
(``alpha=1.702, limit=7``, gate clamped above, up clamped to ``[-limit, limit]``,
``silu_alpha(gate) * (up + 1)``) with ``GptOssGroupedLinear`` projections (per-expert
biases), ``quack_moe`` builds ``QuackGptOssRoutedExperts`` instead:

- forward: one ``@gemm_epilogue`` w13 GEMM adds the ``[gate; up]`` bias and applies
  QuACK's ``swiglu_oai`` (token gather + varlen-M); a second epilogue adds the w2 bias
  and scales by the routing score; the combine is the same index_add.
- backward: QuACK's ``dswiglu_oai_moe_mod`` (gather of the output gradient, score fold,
  clamp-masked dSwiGLU, score gradient, per-expert w13 bias gradients), plus the w2
  bias term of the score gradient, the w2 bias gradient, and the varlen-K weight
  gradients.

Any other activation, projection type, or a different ``alpha`` / ``limit`` raises
``ValueError``.

``recompute=False`` excludes the block from activation remat, as
``DistMoeRoutedExperts`` does: backward reuses the saved pre-activation instead of
replaying the block, at the cost of keeping it (``T * top_k * 2F`` bf16 values
per MoE layer).
"""

import functools
import inspect
from dataclasses import dataclass

import torch
import torch_remat as remat
from torch import Tensor

from torchtitan.config import derive, override
from torchtitan.models.common.activation import ClampedSwiGLU, SwiGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    _ep_process_group,
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear
from torchtitan.ops.index_add import deterministic_index_add


def _combine(x: Tensor, token_idx: Tensor, rows: Tensor) -> Tensor:
    return deterministic_index_add(torch.zeros_like(x), token_idx, rows)


@torch.library.custom_op("torchtitan_recipes::quack_moe_fwd", mutates_args=())
def quack_moe_fwd(
    x: Tensor,
    scores_TK: Tensor,
    w13: Tensor,
    w2: Tensor,
    token_idx: Tensor,
    perm: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Expert block forward; returns ``(out, preact, scores_N)``.

    Args:
        x: ``(T, D)`` bf16 tokens.
        scores_TK: ``(T, K)`` routing scores.
        w13: ``(E, 2F, D)`` bf16, ``[gate; up]``.
        w2: ``(E, D, F)`` bf16.
        token_idx: ``(T*K,)`` int64 token of each expert-sorted route.
        perm: ``(T*K,)`` int64 flat route index of each expert-sorted route.
        cu_seqlens: ``(E + 1,)`` int32 route offsets per expert.

    Returns:
        The combined output, the saved pre-activation, and the sorted scores.
    """
    from quack.epilogue.library import scaled_mm
    from quack.gemm_interface import gemm_gated

    scores_N = scores_TK.reshape(-1)[perm].to(torch.float32)
    preact, h = gemm_gated(
        x,
        w13.mT,
        activation="swiglu",
        A_idx=token_idx.to(torch.int32),
        cu_seqlens_m=cu_seqlens,
        concat_layout=("B",),
        tuned=False,
    )
    rows = scaled_mm(
        h,
        w2.mT,
        sa=scores_N,
        sb=None,
        cu_seqlens_m=cu_seqlens,
        out_dtype=x.dtype,
        tuned=False,
    )["D"]
    return _combine(x, token_idx, rows), preact, scores_N


@quack_moe_fwd.register_fake
def _(x, scores_TK, w13, w2, token_idx, perm, cu_seqlens):
    num_routes = token_idx.shape[0]
    return (
        torch.empty_like(x),
        x.new_empty((num_routes, w13.shape[1])),
        x.new_empty((num_routes,), dtype=torch.float32),
    )


@torch.library.custom_op("torchtitan_recipes::quack_moe_bwd", mutates_args=())
def quack_moe_bwd(
    grad_out: Tensor,
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    token_idx: Tensor,
    perm: Tensor,
    cu_seqlens: Tensor,
    preact: Tensor,
    scores_N: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Expert block backward; returns ``(grad_x, grad_scores_flat, grad_w13, grad_w2)``.

    Args:
        grad_out: ``(T, D)`` gradient of the combined output.
        x: ``(T, D)`` forward input.
        w13: ``(E, 2F, D)`` forward w13.
        w2: ``(E, D, F)`` forward w2.
        token_idx: ``(T*K,)`` int64 token of each expert-sorted route.
        perm: ``(T*K,)`` int64 flat route index of each expert-sorted route.
        cu_seqlens: ``(E + 1,)`` int32 route offsets per expert.
        preact: ``(T*K, 2F)`` saved pre-activation.
        scores_N: ``(T*K,)`` fp32 sorted routing scores.

    Returns:
        Gradients for x, the flat scores, w13 and w2.
    """
    from quack.gemm_interface import gemm, gemm_dgated

    idx32 = token_idx.to(torch.int32)
    grad_out = grad_out.contiguous()
    dpreact, h_scaled, grad_scores_sorted = gemm_dgated(
        grad_out,
        w2,
        preact,
        activation="swiglu",
        colvec_scale=scores_N,
        colvec_reduce=True,
        A_idx=idx32,
        cu_seqlens_m=cu_seqlens,
        tuned=False,
    )
    grad_w2 = gemm(
        grad_out.mT, h_scaled, A_idx=idx32, cu_seqlens_k=cu_seqlens, tuned=False
    )
    grad_rows = gemm(
        dpreact, w13, cu_seqlens_m=cu_seqlens, concat_layout=("B",), tuned=False
    )
    grad_x = _combine(x, token_idx, grad_rows)
    # Gather the routed tokens along K inside the GEMM instead of materializing x[token_idx].
    # Writing through the transpose keeps concat_layout on the 2F axis, so the [gate; up]
    # layout of the (E, 2F, D) gradient is unchanged; experts with no tokens get zeros.
    grad_w13 = torch.empty(w13.shape, dtype=x.dtype, device=x.device)
    gemm(
        x.mT,
        dpreact,
        A_idx=idx32,
        cu_seqlens_k=cu_seqlens,
        concat_layout=("out",),
        out=grad_w13.mT,
        tuned=False,
    )
    grad_scores = torch.zeros(perm.shape[0], dtype=torch.float32, device=x.device)
    grad_scores.index_copy_(0, perm, grad_scores_sorted.to(torch.float32))
    return grad_x, grad_scores, grad_w13, grad_w2


@quack_moe_bwd.register_fake
def _(grad_out, x, w13, w2, token_idx, perm, cu_seqlens, preact, scores_N):
    return (
        torch.empty_like(x),
        x.new_empty((perm.shape[0],), dtype=torch.float32),
        torch.empty_like(w13),
        torch.empty_like(w2),
    )


def _setup_context(ctx, inputs, output):
    x, scores_TK, w13, w2, token_idx, perm, cu_seqlens = inputs
    _, preact, scores_N = output
    ctx.save_for_backward(x, w13, w2, token_idx, perm, cu_seqlens, preact, scores_N)
    ctx.scores_shape = scores_TK.shape
    ctx.scores_dtype = scores_TK.dtype


def _backward(ctx, grad_out, _grad_preact, _grad_scores_N):
    x, w13, w2, token_idx, perm, cu_seqlens, preact, scores_N = ctx.saved_tensors
    grad_x, grad_scores, grad_w13, grad_w2 = quack_moe_bwd(
        grad_out, x, w13, w2, token_idx, perm, cu_seqlens, preact, scores_N
    )
    grad_scores = grad_scores.view(ctx.scores_shape).to(ctx.scores_dtype)
    return grad_x, grad_scores, grad_w13, grad_w2, None, None, None


quack_moe_fwd.register_autograd(_backward, setup_context=_setup_context)


def _quack_moe_out(x, scores_TK, w13, w2, token_idx, perm, cu_seqlens):
    return quack_moe_fwd(x, scores_TK, w13, w2, token_idx, perm, cu_seqlens)[0]


class QuackRoutedExperts(RoutedExperts):
    """``RoutedExperts`` whose EP-1 expert block runs QuACK's fused varlen GEMMs."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        recompute: bool = True
        """Whether activation remat may replay the block. ``False`` keeps the saved
        pre-activation instead, like ``DistMoeRoutedExperts``."""

        def __post_init__(self) -> None:
            super(QuackRoutedExperts.Config, self).__post_init__()
            self.check_supported()
            if self.output_postprocess is not None:
                raise ValueError(
                    "QuackRoutedExperts does not support output_postprocess"
                )
            if type(self.token_dispatcher) not in (
                LocalTokenDispatcher.Config,
                AllToAllTokenDispatcher.Config,
            ):
                raise ValueError(
                    "QuackRoutedExperts runs on the local or all-to-all token dispatcher, "
                    f"got {type(self.token_dispatcher).__qualname__}"
                )

        def check_supported(self) -> None:
            """Raise unless the experts use what this block fuses."""
            if type(self.activation_fn) is not SwiGLU.Config:
                raise ValueError(
                    "QuackRoutedExperts fuses the stock SwiGLU, got "
                    f"{type(self.activation_fn).__qualname__}"
                )
            # Subclasses such as GptOssGroupedLinear add parameters (biases) that
            # this block would silently ignore.
            if not (
                type(self.w13) is GroupedLinear.Config
                and type(self.w2) is GroupedLinear.Config
            ):
                raise ValueError(
                    "QuackRoutedExperts needs plain GroupedLinear w13 and w2, got "
                    f"{type(self.w13).__qualname__} / {type(self.w2).__qualname__}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
            raise ValueError(
                "QuackRoutedExperts needs a CUDA GPU with compute capability 9.0 or "
                "newer (SM90 / SM100); remove the quack_moe override on other hardware."
            )
        try:
            import quack.epilogue.library  # noqa: F401
            import quack.gemm_interface  # noqa: F401
        except ImportError as error:
            raise ValueError(
                "QuackRoutedExperts needs the quack package "
                "(pip install quack-kernels, or an install of "
                "https://github.com/Dao-AILab/quack main); remove the quack_moe "
                "override to use the default experts."
            ) from error
        self.recompute = config.recompute

    def _block(self, x_TD, topk_scores_TK, token_idx, perm, cu_seqlens):
        args = (
            x_TD.bfloat16(),
            topk_scores_TK,
            self.w13.weight.flatten(1, -2).bfloat16(),
            self.w2.weight.bfloat16(),
            token_idx,
            perm,
            cu_seqlens,
        )
        return _quack_moe_out, args

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the QuACK expert block.

        Args:
            x_TD: ``(T, D)`` local tokens.
            topk_scores_TK: ``(T, K)`` routing scores.
            topk_expert_ids_TK: ``(T, K)`` expert indices.
            routing_map_TE: ``(T, E)`` bool routing map.
            padding_mask_T: Unused, as in the stock forward.

        Returns:
            out_TD: ``(T, D)`` combined expert output.

        Raises:
            ValueError: When an EP group exists. With EP the routed rows arrive
                through the all-to-all, which this block does not consume.
        """
        del padding_mask_T
        # EP is only known once the parallel state exists, so it is checked here.
        if _ep_process_group() is not None:
            raise ValueError(
                "QuackRoutedExperts supports expert_parallel_degree=1 only; remove the "
                "quack_moe override to use the default experts with EP > 1."
            )
        top_k = topk_expert_ids_TK.shape[-1]
        perm = torch.argsort(
            topk_expert_ids_TK.reshape(-1).to(
                self.token_dispatcher._expert_ids_sort_dtype
            ),
            stable=True,
        )
        token_idx = perm // top_k
        cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(routing_map_TE.sum(dim=0), 0, dtype=torch.int32), (1, 0)
        )
        block_out, args = self._block(x_TD, topk_scores_TK, token_idx, perm, cu_seqlens)
        if self.recompute:
            out = block_out(*args)
        else:
            out = remat.region(
                block_out, self.remat_region_name("quack_moe"), recompute=False
            )(*args)
            remat.recompute_needs_tensor(out)
        return out.to(x_TD.dtype)


# GPT-OSS experts: ClampedSwiGLU(alpha=1.702, limit=7) and per-expert biases.
_GPTOSS_ALPHA = 1.702  # quack.activation.swiglu_oai default
_GPTOSS_LIMIT = 7.0  # baked into quack.epilogue.library.dswiglu_oai_moe_mod

try:  # quack is optional: the module imports without it and building raises.
    from quack.activation import swiglu_oai
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import unpack

    # Module-level epilogues so QuACK can resolve them by import path.
    @gemm_epilogue(outputs=("postact",), mode="acc_pair")
    def _gptoss_fc1_epilogue(acc, bias):
        preact = acc + bias
        gate, up = unpack(preact)
        return {"D": preact, "postact": swiglu_oai(gate, up, limit=_GPTOSS_LIMIT)}

    @gemm_epilogue()
    def _gptoss_fc2_epilogue(acc, bias, score):
        return {"D": (acc + bias) * score}

    _QUACK_EPILOGUE_IMPORT_ERROR = None
except ImportError as _error:
    _QUACK_EPILOGUE_IMPORT_ERROR = _error


@torch.library.custom_op("torchtitan_recipes::quack_moe_gptoss_fwd", mutates_args=())
def quack_moe_gptoss_fwd(
    x: Tensor,
    scores_TK: Tensor,
    w13: Tensor,
    b13: Tensor,
    w2: Tensor,
    b2: Tensor,
    token_idx: Tensor,
    perm: Tensor,
    cu_seqlens: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """GPT-OSS expert block forward; returns ``(out, preact, scores_N)``.

    Args:
        x: ``(T, D)`` bf16 tokens.
        scores_TK: ``(T, K)`` routing scores.
        w13: ``(E, 2F, D)`` bf16, ``[gate; up]``.
        b13: ``(E, 2F)`` bf16 w13 bias, ``[gate; up]``.
        w2: ``(E, D, F)`` bf16.
        b2: ``(E, D)`` bf16 w2 bias.
        token_idx: ``(T*K,)`` int64 token of each expert-sorted route.
        perm: ``(T*K,)`` int64 flat route index of each expert-sorted route.
        cu_seqlens: ``(E + 1,)`` int32 route offsets per expert.

    Returns:
        The combined output, the saved pre-activation, and the sorted scores.
    """
    num_routes, two_f = token_idx.shape[0], w13.shape[1]
    scores_N = scores_TK.reshape(-1)[perm].to(torch.float32)
    fc1 = _gptoss_fc1_epilogue(
        x,
        w13.mT,
        out={
            "D": x.new_empty((num_routes, two_f)),
            "postact": x.new_empty((num_routes, two_f // 2)),
        },
        bias=b13,
        A_idx=token_idx.to(torch.int32),
        cu_seqlens_m=cu_seqlens,
        concat_layout=("B", "bias"),
        tuned=False,
    )
    rows = _gptoss_fc2_epilogue(
        fc1["postact"],
        w2.mT,
        out={"D": x.new_empty((num_routes, x.shape[1]))},
        bias=b2,
        score=scores_N,
        cu_seqlens_m=cu_seqlens,
        tuned=False,
    )["D"]
    return _combine(x, token_idx, rows), fc1["D"], scores_N


@quack_moe_gptoss_fwd.register_fake
def _(x, scores_TK, w13, b13, w2, b2, token_idx, perm, cu_seqlens):
    num_routes = token_idx.shape[0]
    return (
        torch.empty_like(x),
        x.new_empty((num_routes, w13.shape[1])),
        x.new_empty((num_routes,), dtype=torch.float32),
    )


@functools.cache
def _epi_c_kwarg(epi_mod_cls: type) -> str:
    # QuACK renamed the epilogue C operand from positional ``C`` to keyword-only ``c``.
    params = inspect.signature(epi_mod_cls.__call__).parameters
    return "c" if "c" in params else "C"


@torch.library.custom_op("torchtitan_recipes::quack_moe_gptoss_bwd", mutates_args=())
def quack_moe_gptoss_bwd(
    grad_out: Tensor,
    x: Tensor,
    w13: Tensor,
    w2: Tensor,
    b2: Tensor,
    token_idx: Tensor,
    perm: Tensor,
    cu_seqlens: Tensor,
    expert_idx: Tensor,
    preact: Tensor,
    scores_N: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """GPT-OSS expert block backward.

    Args:
        grad_out: ``(T, D)`` gradient of the combined output.
        x: ``(T, D)`` forward input.
        w13: ``(E, 2F, D)`` forward w13.
        w2: ``(E, D, F)`` forward w2.
        b2: ``(E, D)`` forward w2 bias.
        token_idx: ``(T*K,)`` int64 token of each expert-sorted route.
        perm: ``(T*K,)`` int64 flat route index of each expert-sorted route.
        cu_seqlens: ``(E + 1,)`` int32 route offsets per expert.
        expert_idx: ``(T*K,)`` int64 expert of each expert-sorted route.
        preact: ``(T*K, 2F)`` saved pre-activation (bias included).
        scores_N: ``(T*K,)`` fp32 sorted routing scores.

    Returns:
        Gradients for x, the flat scores, w13, the w13 bias, w2 and the w2 bias.
    """
    from quack.epilogue.library import dswiglu_oai_moe_mod
    from quack.gemm_interface import gemm

    num_tokens, num_experts = x.shape[0], w13.shape[0]
    grad_out = grad_out.contiguous()
    idx32 = token_idx.to(torch.int32)
    fc1 = dswiglu_oai_moe_mod(
        grad_out,
        w2,
        **{_epi_c_kwarg(type(dswiglu_oai_moe_mod)): preact},
        out={
            "D": torch.empty_like(preact),
            "postact": x.new_empty((preact.shape[0], preact.shape[1] // 2)),
        },
        score=scores_N,
        A_idx=idx32,
        cu_seqlens_m=cu_seqlens,
        tuned=False,
    )
    dpreact, h_scaled = fc1["D"], fc1["postact"]
    grad_b13 = torch.cat([fc1["dbias_g"], fc1["dbias_u"]], dim=-1)
    # The score also multiplies the w2 bias: add <grad_out[token], b2[expert]>.
    grad_scores_sorted = (
        fc1["dscore"].float()
        + (grad_out.float() @ b2.float().t())[token_idx, expert_idx]
    )
    grad_scores = torch.zeros(perm.shape[0], dtype=torch.float32, device=x.device)
    grad_scores.index_copy_(0, perm, grad_scores_sorted)
    scores_ET = torch.zeros(
        (num_experts, num_tokens), dtype=torch.float32, device=x.device
    )
    scores_ET.index_put_((expert_idx, token_idx), scores_N, accumulate=True)
    grad_b2 = scores_ET @ grad_out.float()
    grad_w2 = gemm(
        grad_out.mT, h_scaled, A_idx=idx32, cu_seqlens_k=cu_seqlens, tuned=False
    )
    grad_rows = gemm(
        dpreact, w13, cu_seqlens_m=cu_seqlens, concat_layout=("B",), tuned=False
    )
    grad_x = _combine(x, token_idx, grad_rows)
    grad_w13 = gemm(
        dpreact.mT,
        x[token_idx],
        cu_seqlens_k=cu_seqlens,
        concat_layout=("out",),
        tuned=False,
    )
    return (
        grad_x,
        grad_scores,
        grad_w13,
        grad_b13.to(w13.dtype),
        grad_w2,
        grad_b2.to(w2.dtype),
    )


@quack_moe_gptoss_bwd.register_fake
def _(
    grad_out, x, w13, w2, b2, token_idx, perm, cu_seqlens, expert_idx, preact, scores_N
):
    return (
        torch.empty_like(x),
        x.new_empty((perm.shape[0],), dtype=torch.float32),
        torch.empty_like(w13),
        w13.new_empty(w13.shape[:2]),
        torch.empty_like(w2),
        torch.empty_like(b2),
    )


def _gptoss_setup_context(ctx, inputs, output):
    x, scores_TK, w13, b13, w2, b2, token_idx, perm, cu_seqlens = inputs
    _, preact, scores_N = output
    ctx.save_for_backward(x, w13, w2, b2, token_idx, perm, cu_seqlens, preact, scores_N)
    ctx.scores_shape = scores_TK.shape
    ctx.scores_dtype = scores_TK.dtype
    ctx.b13_dtype = b13.dtype


def _gptoss_backward(ctx, grad_out, _grad_preact, _grad_scores_N):
    x, w13, w2, b2, token_idx, perm, cu_seqlens, preact, scores_N = ctx.saved_tensors
    expert_idx = torch.repeat_interleave(
        torch.arange(w13.shape[0], device=x.device),
        torch.diff(cu_seqlens).long(),
        output_size=token_idx.shape[0],
    )
    grad_x, grad_scores, grad_w13, grad_b13, grad_w2, grad_b2 = quack_moe_gptoss_bwd(
        grad_out,
        x,
        w13,
        w2,
        b2,
        token_idx,
        perm,
        cu_seqlens,
        expert_idx,
        preact,
        scores_N,
    )
    grad_scores = grad_scores.view(ctx.scores_shape).to(ctx.scores_dtype)
    return (
        grad_x,
        grad_scores,
        grad_w13,
        grad_b13.to(ctx.b13_dtype),
        grad_w2,
        grad_b2,
        None,
        None,
        None,
    )


quack_moe_gptoss_fwd.register_autograd(
    _gptoss_backward, setup_context=_gptoss_setup_context
)


def _quack_moe_gptoss_out(*args):
    return quack_moe_gptoss_fwd(*args)[0]


class QuackGptOssRoutedExperts(QuackRoutedExperts):
    """GPT-OSS routed experts (``ClampedSwiGLU`` + biases) on QuACK's fused GEMMs."""

    @dataclass(kw_only=True, slots=True)
    class Config(QuackRoutedExperts.Config):
        def check_supported(self) -> None:
            act = self.activation_fn
            if type(act) is not ClampedSwiGLU.Config or (act.alpha, act.limit) != (
                _GPTOSS_ALPHA,
                _GPTOSS_LIMIT,
            ):
                raise ValueError(
                    "QuackGptOssRoutedExperts fuses ClampedSwiGLU(alpha=1.702, "
                    f"limit=7.0), got {act!r}"
                )
            if not (
                type(self.w13) is GptOssGroupedLinear.Config
                and type(self.w2) is GptOssGroupedLinear.Config
            ):
                raise ValueError(
                    "QuackGptOssRoutedExperts needs GptOssGroupedLinear w13 and w2, got "
                    f"{type(self.w13).__qualname__} / {type(self.w2).__qualname__}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        if _QUACK_EPILOGUE_IMPORT_ERROR is not None:
            raise ValueError(
                "QuackGptOssRoutedExperts needs QuACK's epilogue frontend "
                "(quack.epilogue.frontend, QuACK main); remove the quack_moe override "
                "to use the default experts."
            ) from _QUACK_EPILOGUE_IMPORT_ERROR

    def _block(self, x_TD, topk_scores_TK, token_idx, perm, cu_seqlens):
        args = (
            x_TD.bfloat16(),
            topk_scores_TK,
            self.w13.weight.flatten(1, -2).bfloat16(),
            self.w13.bias.flatten(1).bfloat16(),
            self.w2.weight.bfloat16(),
            self.w2.bias.bfloat16(),
            token_idx,
            perm,
            cu_seqlens,
        )
        return _quack_moe_gptoss_out, args


@override(
    target=RoutedExperts.Config,
    exact=True,
    description="Run the EP-1 MoE expert block (SwiGLU, or GPT-OSS ClampedSwiGLU + "
    "biases) with QuACK's fused varlen GEMMs.",
)
def quack_moe(
    cfg: RoutedExperts.Config, *, recompute: bool = True
) -> QuackRoutedExperts.Config:
    """Dispatch by expert activation: ``ClampedSwiGLU`` selects the GPT-OSS block."""
    if type(cfg.activation_fn) is ClampedSwiGLU.Config:
        return derive(cfg, QuackGptOssRoutedExperts.Config, recompute=recompute)
    return derive(cfg, QuackRoutedExperts.Config, recompute=recompute)
