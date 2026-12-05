# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.ops.index_add import deterministic_index_add

# T = output rows (tokens), N = source rows (routes), D = columns.
_T, _D = 300, 2304  # D > 1024 covers more than one column block.


def _inputs(dtype):
    torch.manual_seed(0)
    # Targets with 0, 1 and many source rows: every target but the last 20 gets
    # top-k = 8 rows, target 0 gets 40 more, and the last 20 get none.
    index_N = torch.cat(
        [torch.arange(_T - 20).repeat_interleave(8), torch.zeros(40, dtype=torch.long)]
    )
    index_N = index_N[torch.randperm(index_N.numel())].cuda()
    src_ND = torch.randn(index_N.numel(), _D, device="cuda", dtype=dtype)
    out_TD = torch.randn(_T, _D, device="cuda", dtype=dtype)
    return out_TD, index_N, src_ND


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_matches_fixed_order_fp32_reference(dtype):
    # The CPU path (index_add in fp32, ascending source order, one rounding) is
    # the reference; the Triton kernel must sum in the same order and precision.
    out_TD, index_N, src_ND = _inputs(dtype)
    result = deterministic_index_add(out_TD, index_N, src_ND)
    expected = deterministic_index_add(out_TD.cpu(), index_N.cpu(), src_ND.cpu())
    assert torch.equal(result.cpu(), expected)


def test_forward_and_backward_are_bitwise_repeatable():
    out_TD, index_N, src_ND = _inputs(torch.bfloat16)
    src_ND.requires_grad_()
    grad_TD = torch.randn_like(out_TD)
    compiled = torch.compile(deterministic_index_add, fullgraph=True)
    results = []
    for fn in [deterministic_index_add] * 3 + [compiled] * 2:
        src_ND.grad = None
        result = fn(out_TD, index_N, src_ND)
        result.backward(grad_TD)
        assert src_ND.grad is not None
        results.append((result.detach(), src_ND.grad.clone()))
    for result, grad in results[1:]:
        assert torch.equal(result, results[0][0])
        assert torch.equal(grad, results[0][1])
    torch.testing.assert_close(results[0][1], grad_TD[index_N], rtol=0, atol=0)


def test_cuda_graph_replay_matches_eager():
    # No host sync on the path: it captures, and a replay with new routing
    # matches eager.
    out_TD, index_N, src_ND = _inputs(torch.bfloat16)
    static = [out_TD.clone(), index_N.clone(), src_ND.clone()]
    deterministic_index_add(*static)  # Compile the kernel outside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = deterministic_index_add(*static)
    static[1].copy_(index_N.flip(0))
    static[2].copy_(src_ND * 2)
    graph.replay()
    expected = deterministic_index_add(out_TD, index_N.flip(0), src_ND * 2)
    assert torch.equal(captured, expected)
