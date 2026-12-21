# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.ops.index_add import deterministic_index_add


def test_matches_index_add_and_its_gradient():
    torch.manual_seed(0)
    index_N = torch.tensor([3, 0, 3, 1, 3])  # Row 2 receives nothing.
    src_ND = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    out_TD = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    result = deterministic_index_add(out_TD, index_N, src_ND)
    torch.testing.assert_close(result, out_TD.index_add(0, index_N, src_ND))
    grad_TD = torch.randn_like(result)
    grad_out, grad_src = torch.autograd.grad(result, (out_TD, src_ND), grad_TD)
    torch.testing.assert_close(grad_out, grad_TD, rtol=0, atol=0)
    torch.testing.assert_close(grad_src, grad_TD[index_N], rtol=0, atol=0)


def test_rejects_expanded_index_and_mixed_dtypes():
    out_TD = torch.zeros(4, 6)
    src_ND = torch.randn(5, 6)
    with pytest.raises(ValueError, match=r"index \(N,\)"):
        deterministic_index_add(out_TD, torch.zeros(5, 6, dtype=torch.long), src_ND)
    with pytest.raises(ValueError, match="same dtype"):
        deterministic_index_add(
            out_TD, torch.zeros(5, dtype=torch.long), src_ND.double()
        )
