# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
import unittest
from unittest.mock import patch

import torch

from torchtitan.config import derive
from torchtitan.models.common.activation import ClampedSwiGLU, SwiGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher
from torchtitan.models.gpt_oss.moe import GptOssGroupedLinear
from torchtitan_recipes.overrides import quack_moe as quack_moe_module
from torchtitan_recipes.overrides.fused_swiglu import FusedSwiGLU
from torchtitan_recipes.overrides.quack_moe import (
    quack_moe,
    quack_moe_bwd,
    quack_moe_fwd,
    quack_moe_gptoss_bwd,
    quack_moe_gptoss_fwd,
    QuackGptOssRoutedExperts,
    QuackRoutedExperts,
)

# D: model dim, F: expert hidden dim, E: experts, K: top-k, T: tokens.
_D, _F, _E, _K, _T = 256, 128, 4, 2, 96
_EMPTY_EXPERT = 2

_HAS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
_HAS_QUACK_GPU = _HAS_SM90 and importlib.util.find_spec("quack") is not None


def _routed_experts_config() -> RoutedExperts.Config:
    return RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=_E, in_features=_D, out_features=_F, num_linears=2
        ),
        w2=GroupedLinear.Config(group_size=_E, in_features=_F, out_features=_D),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=_E, top_k=_K),
    )


def _build_pair(recompute: bool = True):
    torch.manual_seed(0)
    stock_cfg = _routed_experts_config()
    stock = stock_cfg.build().cuda()
    quack = (
        derive(stock_cfg, QuackRoutedExperts.Config, recompute=recompute).build().cuda()
    )
    with torch.no_grad():
        stock.w13.weight.copy_(torch.randn_like(stock.w13.weight) * _D**-0.5)
        stock.w2.weight.copy_(torch.randn_like(stock.w2.weight) * _F**-0.5)
        quack.load_state_dict(stock.state_dict())
    for module in (stock, quack):
        module.token_dispatcher.init_buffer()
    return stock, quack


def _routing():
    """Top-k routing over every expert except ``_EMPTY_EXPERT``."""
    g = torch.Generator(device="cuda").manual_seed(1)
    logits = torch.randn(_T, _E, device="cuda", generator=g)
    logits[:, _EMPTY_EXPERT] = float("-inf")
    scores, ids = torch.topk(torch.softmax(logits, dim=-1), _K, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    routing_map = torch.zeros(_T, _E, device="cuda", dtype=torch.bool).scatter_(
        1, ids, True
    )
    return scores, ids, routing_map


def _run(module, x, scores, ids, routing_map, grad_out):
    x = x.detach().clone().requires_grad_()
    scores = scores.detach().clone().requires_grad_()
    out = module(x, scores, ids, routing_map)
    out.backward(grad_out)
    return out.detach(), {
        "x": x.grad,
        "scores": scores.grad,
        "w13": module.w13.weight.grad,
        "w2": module.w2.weight.grad,
    }


def _reference_fp32(module, x, scores, ids, routing_map, grad_out):
    """The stock op sequence in fp32 (``_grouped_mm`` is bf16-only), by expert."""
    x = x.detach().float().requires_grad_()
    scores = scores.detach().float().requires_grad_()
    w13 = module.w13.weight.detach().float().requires_grad_()
    w2 = module.w2.weight.detach().float().requires_grad_()
    perm = torch.argsort(ids.reshape(-1), stable=True)
    token_idx = perm // _K
    routed = x[token_idx]
    rows, start = [], 0
    for expert, count in enumerate(routing_map.sum(dim=0).tolist()):
        gate_up = routed[start : start + count] @ w13[expert].flatten(0, 1).t()
        gate, up = gate_up.chunk(2, dim=-1)
        rows.append((torch.nn.functional.silu(gate) * up) @ w2[expert].t())
        start += count
    rows = torch.cat(rows) * scores.reshape(-1)[perm][:, None]
    out = torch.zeros_like(x).index_add(0, token_idx, rows)
    out.backward(grad_out.float())
    return out.detach(), {
        "x": x.grad,
        "scores": scores.grad,
        "w13": w13.grad,
        "w2": w2.grad,
    }


def _rel_err(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


@unittest.skipUnless(_HAS_QUACK_GPU, "requires CUDA SM90+ and the quack package")
class TestQuackMoENumerics(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(_T, _D, device="cuda", dtype=torch.bfloat16)
        self.scores, self.ids, self.routing_map = _routing()
        self.grad_out = torch.randn(_T, _D, device="cuda", dtype=torch.bfloat16)

    def _check_against_stock(self, quack_module=None, recompute: bool = True):
        """QuACK's output and grads are at least as close to fp32 as the stock bf16 path."""
        stock, quack = _build_pair(recompute=recompute)
        args = (self.x, self.scores, self.ids, self.routing_map, self.grad_out)
        out_ref, grads_ref = _reference_fp32(stock, *args)
        out_stock, grads_stock = _run(stock, *args)
        out_quack, grads_quack = _run(
            quack_module(quack) if quack_module else quack, *args
        )
        pairs = {"out": (out_quack, out_stock, out_ref)}
        pairs.update(
            {k: (grads_quack[k], grads_stock[k], grads_ref[k]) for k in grads_ref}
        )
        for name, (q, s, r) in pairs.items():
            with self.subTest(tensor=name):
                # bf16 GEMMs: both paths sit near 4e-3 relative L2 from fp32; allow 25 %.
                self.assertLess(_rel_err(q, r), 1.25 * _rel_err(s, r) + 1e-4)
                self.assertLess(_rel_err(q, r), 1e-2)
        # The expert that receives no tokens gets exactly zero weight gradients.
        self.assertEqual(grads_quack["w13"][_EMPTY_EXPERT].abs().max().item(), 0.0)
        self.assertEqual(grads_quack["w2"][_EMPTY_EXPERT].abs().max().item(), 0.0)

    def test_matches_stock_routed_experts(self):
        self._check_against_stock()

    def test_no_recompute_matches_stock(self):
        self._check_against_stock(recompute=False)

    def test_compile_fullgraph(self):
        self._check_against_stock(
            quack_module=lambda m: torch.compile(m, fullgraph=True)
        )

    def test_opcheck(self):
        _, quack = _build_pair()
        perm = torch.argsort(self.ids.reshape(-1).to(torch.uint8), stable=True)
        token_idx = perm // _K
        cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(self.routing_map.sum(dim=0), 0, dtype=torch.int32), (1, 0)
        )
        w13 = quack.w13.weight.flatten(1, -2).bfloat16().detach().requires_grad_()
        w2 = quack.w2.weight.bfloat16().detach().requires_grad_()
        x = self.x.clone().requires_grad_()
        scores = self.scores.clone().requires_grad_()
        fwd_args = (x, scores, w13, w2, token_idx, perm, cu_seqlens)
        torch.library.opcheck(quack_moe_fwd, fwd_args)
        _, preact, scores_N = quack_moe_fwd(*fwd_args)
        bwd_args = (
            self.grad_out,
            self.x,
            w13.detach(),
            w2.detach(),
            token_idx,
            perm,
            cu_seqlens,
            preact.detach(),
            scores_N.detach(),
        )
        torch.library.opcheck(quack_moe_bwd, bwd_args)


class TestQuackMoEUnsupported(unittest.TestCase):
    @unittest.skipUnless(_HAS_QUACK_GPU, "requires CUDA SM90+ and the quack package")
    def test_ep_group_raises(self):
        _, quack = _build_pair()
        x = torch.randn(_T, _D, device="cuda", dtype=torch.bfloat16)
        scores, ids, routing_map = _routing()
        with patch.object(quack_moe_module, "_ep_process_group", return_value=object()):
            with self.assertRaisesRegex(ValueError, "expert_parallel_degree=1"):
                quack(x, scores, ids, routing_map)

    @unittest.skipUnless(_HAS_SM90, "requires CUDA SM90+")
    def test_missing_quack_raises_at_build(self):
        cfg = derive(_routed_experts_config(), QuackRoutedExperts.Config)
        with patch.dict(sys.modules, {"quack.gemm_interface": None}):
            with self.assertRaisesRegex(ValueError, "needs the quack package"):
                cfg.build()


class TestQuackMoEConfig(unittest.TestCase):
    def test_rejects_other_activation(self):
        cfg = _routed_experts_config()
        cfg.activation_fn = FusedSwiGLU.Config()
        with self.assertRaisesRegex(ValueError, "stock SwiGLU"):
            quack_moe(cfg)


def _gptoss_experts_config(limit: float = 7.0) -> RoutedExperts.Config:
    return RoutedExperts.Config(
        w13=GptOssGroupedLinear.Config(
            group_size=_E, in_features=_D, out_features=_F, num_linears=2
        ),
        w2=GptOssGroupedLinear.Config(group_size=_E, in_features=_F, out_features=_D),
        activation_fn=ClampedSwiGLU.Config(alpha=1.702, limit=limit),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=_E, top_k=_K),
    )


def _build_gptoss_pair(clamp: bool, recompute: bool = True):
    """Stock and QuACK GPT-OSS experts with the same weights.

    With ``clamp``, the w13 biases are -12, 0 or +12 and the weights keep the
    pre-activation within about +-1 of them, so about two thirds of gate / up
    values are clamped but none lies near the +-7 limit, where bf16 rounding
    could flip the clamp mask against fp32.
    """
    torch.manual_seed(0)
    stock_cfg = _gptoss_experts_config()
    stock = stock_cfg.build().cuda()
    quack = quack_moe(stock_cfg, recompute=recompute).build().cuda()
    with torch.no_grad():
        stock.w13.weight.copy_(torch.randn_like(stock.w13.weight) * _D**-0.5)
        stock.w2.weight.copy_(torch.randn_like(stock.w2.weight) * _F**-0.5)
        if clamp:
            levels = torch.tensor([-12.0, 0.0, 12.0], device=stock.w13.bias.device)
            stock.w13.bias.copy_(
                levels[torch.randint_like(stock.w13.bias, 3, dtype=torch.long)]
            )
        else:
            stock.w13.bias.copy_(torch.randn_like(stock.w13.bias) * 0.5)
        stock.w2.bias.copy_(torch.randn_like(stock.w2.bias) * 0.5)
        quack.load_state_dict(stock.state_dict())
    for module in (stock, quack):
        module.token_dispatcher.init_buffer()
    return stock, quack


def _run_gptoss(module, x, scores, ids, routing_map, grad_out):
    out, grads = _run(module, x, scores, ids, routing_map, grad_out)
    grads["b13"] = module.w13.bias.grad
    grads["b2"] = module.w2.bias.grad
    return out, grads


def _reference_gptoss_fp32(module, x, scores, ids, routing_map, grad_out, limit=7.0):
    """GPT-OSS expert math in fp32: clamped SwiGLU with biases, by expert.

    Returns the output, the gradients, and the fraction of clamped gate/up values.
    """
    x = x.detach().float().requires_grad_()
    scores = scores.detach().float().requires_grad_()
    params = {
        "w13": module.w13.weight,
        "b13": module.w13.bias,
        "w2": module.w2.weight,
        "b2": module.w2.bias,
    }
    params = {k: v.detach().float().requires_grad_() for k, v in params.items()}
    perm = torch.argsort(ids.reshape(-1), stable=True)
    token_idx = perm // _K
    routed = x[token_idx]
    rows, start, clamped, total = [], 0, 0, 0
    for expert, count in enumerate(routing_map.sum(dim=0).tolist()):
        gate_up = (
            routed[start : start + count] @ params["w13"][expert].flatten(0, 1).t()
            + params["b13"][expert].flatten()
        )
        gate, up = gate_up.chunk(2, dim=-1)
        clamped += (gate > limit).sum().item() + (up.abs() > limit).sum().item()
        total += gate_up.numel()
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        rows.append(hidden @ params["w2"][expert].t() + params["b2"][expert])
        start += count
    rows = torch.cat(rows) * scores.reshape(-1)[perm][:, None]
    out = torch.zeros_like(x).index_add(0, token_idx, rows)
    out.backward(grad_out.float())
    grads = {"x": x.grad, "scores": scores.grad}
    grads.update({k: v.grad for k, v in params.items()})
    return out.detach(), grads, clamped / total


@unittest.skipUnless(_HAS_QUACK_GPU, "requires CUDA SM90+ and the quack package")
class TestQuackMoEGptOss(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(_T, _D, device="cuda", dtype=torch.bfloat16)
        self.scores, self.ids, self.routing_map = _routing()
        self.grad_out = torch.randn(_T, _D, device="cuda", dtype=torch.bfloat16)

    def _check(self, clamp, quack_module=None, recompute=True):
        """Out and every grad (incl. both biases) at least as close to fp32 as stock."""
        stock, quack = _build_gptoss_pair(clamp, recompute=recompute)
        self.assertIsInstance(quack, QuackGptOssRoutedExperts)
        args = (self.x, self.scores, self.ids, self.routing_map, self.grad_out)
        out_ref, grads_ref, clamped = _reference_gptoss_fp32(stock, *args)
        if clamp:
            self.assertGreater(clamped, 0.3)
        out_stock, grads_stock = _run_gptoss(stock, *args)
        out_quack, grads_quack = _run_gptoss(
            quack_module(quack) if quack_module else quack, *args
        )
        pairs = {"out": (out_quack, out_stock, out_ref)}
        pairs.update(
            {k: (grads_quack[k], grads_stock[k], grads_ref[k]) for k in grads_ref}
        )
        for name, (q, s, r) in pairs.items():
            with self.subTest(tensor=name):
                self.assertLess(_rel_err(q, r), 1.25 * _rel_err(s, r) + 1e-4)
                self.assertLess(_rel_err(q, r), 1e-2)
        for name in ("w13", "b13", "w2", "b2"):
            with self.subTest(empty_expert=name):
                grad = grads_quack[name][_EMPTY_EXPERT]
                self.assertEqual(grad.abs().max().item(), 0.0)

    def test_matches_stock(self):
        self._check(clamp=False)

    def test_clamping_active_matches_stock(self):
        self._check(clamp=True)

    def test_no_recompute_matches_stock(self):
        self._check(clamp=True, recompute=False)

    def test_compile_fullgraph(self):
        self._check(clamp=True, quack_module=lambda m: torch.compile(m, fullgraph=True))

    def test_opcheck(self):
        _, quack = _build_gptoss_pair(clamp=True)
        perm = torch.argsort(self.ids.reshape(-1).to(torch.uint8), stable=True)
        token_idx = perm // _K
        counts = self.routing_map.sum(dim=0)
        cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(counts, 0, dtype=torch.int32), (1, 0)
        )
        expert_idx = torch.repeat_interleave(torch.arange(_E, device="cuda"), counts)

        def leaf(t):
            return t.detach().bfloat16().clone().requires_grad_()

        w13 = leaf(quack.w13.weight.flatten(1, -2))
        b13 = leaf(quack.w13.bias.flatten(1))
        w2, b2 = leaf(quack.w2.weight), leaf(quack.w2.bias)
        x = self.x.clone().requires_grad_()
        scores = self.scores.clone().requires_grad_()
        fwd_args = (x, scores, w13, b13, w2, b2, token_idx, perm, cu_seqlens)
        torch.library.opcheck(quack_moe_gptoss_fwd, fwd_args)
        _, preact, scores_N = quack_moe_gptoss_fwd(*fwd_args)
        bwd_args = (
            self.grad_out,
            self.x,
            w13.detach(),
            w2.detach(),
            b2.detach(),
            token_idx,
            perm,
            cu_seqlens,
            expert_idx,
            preact.detach(),
            scores_N.detach(),
        )
        torch.library.opcheck(quack_moe_gptoss_bwd, bwd_args)


class TestQuackMoEGptOssConfig(unittest.TestCase):
    def test_dispatches_on_clamped_swiglu(self):
        self.assertIs(
            type(quack_moe(_gptoss_experts_config())), QuackGptOssRoutedExperts.Config
        )
        self.assertIs(
            type(quack_moe(_routed_experts_config())), QuackRoutedExperts.Config
        )

    def test_rejects_other_limit(self):
        with self.assertRaisesRegex(ValueError, "limit=7.0"):
            quack_moe(_gptoss_experts_config(limit=5.0))

    def test_rejects_clamped_swiglu_without_biases(self):
        cfg = _routed_experts_config()
        cfg.activation_fn = ClampedSwiGLU.Config()
        with self.assertRaisesRegex(ValueError, "GptOssGroupedLinear"):
            quack_moe(cfg)

    def test_rejects_biased_projections_with_plain_swiglu(self):
        cfg = _gptoss_experts_config()
        cfg.activation_fn = SwiGLU.Config()
        with self.assertRaisesRegex(ValueError, "GroupedLinear"):
            quack_moe(cfg)


if __name__ == "__main__":
    unittest.main()
