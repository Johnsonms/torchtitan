# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel behind ``torchtitan.ops.index_add`` on CUDA.

Kept in its own module so that importing ``torchtitan.ops.index_add`` does not
need Triton (CPU-only torch builds ship without it).
"""

import triton
import triton.language as tl


@triton.jit
def gather_sum_kernel(
    src_ptr,
    perm_ptr,
    offsets_ptr,
    out_ptr,
    result_ptr,
    D,
    stride_src,
    stride_out,
    stride_result,
    ACC_DTYPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    start = tl.load(offsets_ptr + row)
    end = tl.load(offsets_ptr + row + 1)
    row64 = row.to(tl.int64)
    acc = tl.load(out_ptr + row64 * stride_out + cols, mask=mask, other=0.0).to(
        ACC_DTYPE
    )
    for i in range(start, end):
        src_row = tl.load(perm_ptr + i).to(tl.int64)
        acc += tl.load(src_ptr + src_row * stride_src + cols, mask=mask, other=0.0).to(
            ACC_DTYPE
        )
    tl.store(
        result_ptr + row64 * stride_result + cols,
        acc.to(result_ptr.dtype.element_ty),
        mask=mask,
    )
