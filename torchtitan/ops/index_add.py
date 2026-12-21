# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic row ``index_add`` for the MoE combine.

``deterministic_index_add(out, index_N, src_ND)`` returns
``out[t] + sum(src_ND[i] for i where index_N[i] == t)`` for every row ``t``.

The rows that share a target are summed in a fixed order (ascending ``i``),
accumulated in at least fp32, and rounded once to ``out.dtype``, so the result
is bitwise repeatable and does not depend on how many rows share a target.

On CUDA, a stable sort of ``index_N`` and ``searchsorted`` give per-target
offsets without a host sync (CUDA-graph safe); a Triton kernel then gathers and
sums each target's rows. On CPU, ``index_add`` in the accumulation dtype is
sequential and gives the same order.

Shape suffixes: T = output rows (tokens), N = source rows (routes), D = columns.
"""

import torch


def _accumulate_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


def _index_add_cuda(
    out_TD: torch.Tensor, index_N: torch.Tensor, src_ND: torch.Tensor
) -> torch.Tensor:
    num_rows, dim = out_TD.shape
    # Stable: rows that share a target keep ascending source order.
    sorted_index_N, perm_N = torch.sort(index_N, stable=True)
    offsets = torch.searchsorted(
        sorted_index_N,
        torch.arange(num_rows + 1, device=index_N.device, dtype=sorted_index_N.dtype),
    ).to(torch.int32)
    # Triton is imported only on this path: CPU-only torch builds ship without it.
    import triton
    import triton.language as tl

    from torchtitan.ops.index_add_kernel import gather_sum_kernel

    out_TD = out_TD.contiguous()
    src_ND = src_ND.contiguous()
    result_TD = torch.empty_like(out_TD)
    block_d = min(1024, triton.next_power_of_2(dim))
    acc_dtype = tl.float64 if out_TD.dtype == torch.float64 else tl.float32
    gather_sum_kernel[(num_rows, triton.cdiv(dim, block_d))](
        src_ND,
        perm_N,
        offsets,
        out_TD,
        result_TD,
        dim,
        src_ND.stride(0),
        out_TD.stride(0),
        result_TD.stride(0),
        ACC_DTYPE=acc_dtype,  # pyrefly: ignore[bad-argument-type]
        BLOCK_D=block_d,  # pyrefly: ignore[bad-argument-type]
        num_warps=4,  # pyrefly: ignore[unexpected-keyword]
    )
    return result_TD


@torch.library.custom_op("torchtitan::deterministic_index_add", mutates_args=())
def deterministic_index_add(
    out: torch.Tensor, index: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    """Return ``out`` plus the rows of ``src`` summed into rows ``index``.

    Args:
        out: ``(T, D)`` base rows.
        index: ``(N,)`` integer target row of each ``src`` row, in ``[0, T)``.
        src: ``(N, D)`` rows to add, same dtype as ``out``.

    Returns:
        ``(T, D)`` result in ``out.dtype``.

    Raises:
        ValueError: On shapes or dtypes outside this contract, or a device
            other than CUDA or CPU.
    """
    if (
        out.dim() != 2
        or index.dim() != 1
        or src.shape != (index.shape[0], out.shape[1])
    ):
        raise ValueError(
            "deterministic_index_add needs out (T, D), index (N,) and src (N, D); got "
            f"{tuple(out.shape)}, {tuple(index.shape)}, {tuple(src.shape)}"
        )
    if src.dtype != out.dtype or not out.dtype.is_floating_point:
        raise ValueError(
            "deterministic_index_add needs floating out and src of the same dtype; "
            f"got {out.dtype} and {src.dtype}"
        )
    if out.device.type == "cuda":
        return _index_add_cuda(out, index, src)
    if out.device.type == "cpu":
        acc_dtype = _accumulate_dtype(out.dtype)
        return out.to(acc_dtype).index_add(0, index, src.to(acc_dtype)).to(out.dtype)
    raise ValueError(
        f"deterministic_index_add supports CUDA and CPU tensors, got {out.device.type}"
    )


@deterministic_index_add.register_fake
def _(out: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(out)


def _backward(
    ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
) -> tuple[torch.Tensor, None, torch.Tensor]:
    (index,) = ctx.saved_tensors  # pyrefly: ignore[missing-attribute]
    return grad_output, None, grad_output.index_select(0, index)


def _setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
) -> None:
    _out, index, _src = inputs
    ctx.save_for_backward(index)


deterministic_index_add.register_autograd(
    _backward,
    setup_context=_setup_context,
)
