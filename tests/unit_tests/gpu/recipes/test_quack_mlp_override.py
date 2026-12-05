# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest import mock

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.common.activation import LimitedSwiGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear


def _quack_runtime_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (
        9,
        10,
    ):
        return False
    try:
        import quack.gemm_interface  # noqa: F401  # pyrefly: ignore[missing-import]
    except ImportError:
        return False
    return True


_DIM = 256
_HIDDEN = 512
_NUM_TOKENS = 384


def _reference_config(**w13_kwargs) -> DenseFeedForward.Config:
    return DenseFeedForward.Config(
        w13=Linear.Config(
            in_features=_DIM, out_features=_HIDDEN, num_linears=2, **w13_kwargs
        ),
        w2=Linear.Config(in_features=_HIDDEN, out_features=_DIM),
    )


def _grads(*tensors: torch.Tensor) -> list[torch.Tensor]:
    grads = [t.grad for t in tensors]
    assert all(g is not None for g in grads)
    return grads  # pyrefly: ignore[bad-return]


@unittest.skipUnless(
    _quack_runtime_available(), "requires quack-kernels on an SM90/SM100 GPU"
)
class TestQuackMLPOverride(unittest.TestCase):
    def setUp(self):
        from torchtitan_recipes.overrides.quack_mlp import quack_mlp

        torch.manual_seed(0)
        self.reference = (
            _reference_config().build().to(device="cuda", dtype=torch.bfloat16)
        )
        for parameter in self.reference.parameters():
            torch.nn.init.normal_(parameter, std=0.05)
        quack_config = quack_mlp(_reference_config())
        quack_config.tuned = False  # the defaults keep the test fast
        self.quack = quack_config.build().to(device="cuda", dtype=torch.bfloat16)
        self.quack.load_state_dict(self.reference.state_dict())
        self.x = torch.randn(_NUM_TOKENS, _DIM, device="cuda", dtype=torch.bfloat16)
        self.grad_out = torch.randn(
            _NUM_TOKENS, _DIM, device="cuda", dtype=torch.bfloat16
        )

    def _run(self, module) -> list[torch.Tensor]:
        x = self.x.clone().requires_grad_()
        module.zero_grad(set_to_none=True)
        out = module(x)
        out.backward(self.grad_out)
        return [out] + _grads(x, module.w13.weight, module.w2.weight)

    def _fp32_reference(self):
        x = self.x.float().requires_grad_()
        w13 = self.reference.w13.weight.detach().float().requires_grad_()
        w2 = self.reference.w2.weight.detach().float().requires_grad_()
        gate_up = F.linear(x, w13.flatten(0, 1)).unflatten(-1, (2, _HIDDEN))
        out = F.linear(F.silu(gate_up[:, 0]) * gate_up[:, 1], w2)
        out.backward(self.grad_out.float())
        return [out] + _grads(x, w13, w2)

    def test_matches_reference_forward_and_backward(self):
        """Out and grads are as close to fp32 as the default bf16 path (layout bugs
        in the concat [gate; up] handling show up as O(1) errors here)."""
        exact = self._fp32_reference()
        for name, reference, quack, fp32 in zip(
            ("out", "dx", "dw13", "dw2"),
            self._run(self.reference),
            self._run(self.quack),
            exact,
        ):
            ref_err = (reference.float() - fp32).norm() / fp32.norm()
            quack_err = (quack.float() - fp32).norm() / fp32.norm()
            with self.subTest(tensor=name):
                self.assertEqual(quack.shape, reference.shape)
                self.assertLess(quack_err.item(), 2 * ref_err.item() + 1e-3)

    def test_custom_op_registration(self):
        from torchtitan_recipes.overrides.quack_mlp import quack_mlp_forward

        args = (
            self.x.clone().requires_grad_(),
            self.quack.w13.weight.detach().flatten(0, 1).clone().requires_grad_(),
            self.quack.w2.weight.detach().clone().requires_grad_(),
            False,
        )
        torch.library.opcheck(
            quack_mlp_forward,
            args,
            test_utils=(
                "test_schema",
                "test_faketensor",
                "test_autograd_registration",
            ),
        )

    def test_compiles_without_graph_breaks(self):
        eager = self._run(self.quack)
        self.quack = torch.compile(self.quack, fullgraph=True)
        compiled = self._run(self.quack)
        for a, b in zip(eager, compiled):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def _count_forward_gemms(self, recompute: bool | None) -> tuple[int, list]:
        """Run fwd + bwd under a checkpoint whose policy recomputes every region
        (as FullActivationRematConfig) and count the forward ``gemm_gated`` calls."""
        import quack.gemm_interface as gemm_interface  # pyrefly: ignore[missing-import]

        from torchtitan_recipes.overrides.quack_mlp import quack_mlp

        config = quack_mlp(_reference_config())
        config.tuned = False
        config.recompute = recompute
        module = config.build().to(device="cuda", dtype=torch.bfloat16)
        module.load_state_dict(self.reference.state_dict())
        module.configure_remat_regions([])  # save nothing: full recompute
        calls = 0
        real_gemm_gated = gemm_interface.gemm_gated

        def counting_gemm_gated(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_gemm_gated(*args, **kwargs)

        x = self.x.clone().requires_grad_()
        with mock.patch.object(gemm_interface, "gemm_gated", counting_gemm_gated):
            out = remat.checkpoint(region_name="block")(module.forward)(x)
            out.backward(self.grad_out)
        return calls, [out] + _grads(x, module.w13.weight, module.w2.weight)

    def test_recompute_false_skips_replay(self):
        """Under a recompute-everything policy the default (``recompute=None``)
        reruns the fused forward in backward; ``recompute=False`` saves it and
        runs the forward GEMM once, with identical results."""
        policy_calls, policy_results = self._count_forward_gemms(None)
        saved_calls, saved_results = self._count_forward_gemms(False)
        self.assertEqual(policy_calls, 2)
        self.assertEqual(saved_calls, 1)
        for a, b in zip(policy_results, saved_results):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_rejects_unsupported_configs(self):
        from torchtitan_recipes.overrides.quack_mlp import quack_mlp

        with self.assertRaisesRegex(ValueError, "bias-free"):
            quack_mlp(_reference_config(bias=True))
        limited = _reference_config()
        limited.activation_fn = LimitedSwiGLU.Config(limit=7.0)
        with self.assertRaisesRegex(ValueError, "SwiGLU"):
            quack_mlp(limited)
        misaligned = DenseFeedForward.Config(
            w13=Linear.Config(in_features=_DIM, out_features=520, num_linears=2),
            w2=Linear.Config(in_features=520, out_features=_DIM),
        )
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            quack_mlp(misaligned)
        with self.assertRaisesRegex(ValueError, "bf16 or fp16"):
            self.quack.float()(self.x.float())


if __name__ == "__main__":
    unittest.main()
