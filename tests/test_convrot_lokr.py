"""Regression tests for ConvRot-Space Zero-Copy Online LoKr (all 3 algebraic regimes + stacking).

Follows AGENTS.md LoRA/LoKr testing discipline:
  - Always verify the ISOLATED adapter update `delta` against exact `X @ kron(W1, W2)^T`
  - Include a disabled-branch negative control proving the assertion rejects a missing update
  - Verify in-place writeback (`apply_into`) and AdaLN gate folding
  - Cover Regime A (`256 | k2`), Regime B (`k2 in {4, 16, 64}`), Regime C (`k2 = 192 / 384`),
    full / factorized / Tucker / sub-ULP DMD-scale weights, and simultaneous LoRA + LoKr stacking.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xpu_fast_ops import (
    ConvRotOnlineLoKr,
    ConvRotOnlineLoRA,
    TrainableLoKr,
    classify_lokr_convrot_regime,
    convrot_aligned_factors,
    kronecker_gram_error_score,
    load_sycl_ext,
    quantize_rowwise_int8,
    rotate_convrot_rows,
)


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _test_device() -> torch.device:
    return torch.device("xpu") if _has_xpu() else torch.device("cpu")


def _rht_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.device.type == "xpu":
        ext = load_sycl_ext()
        if ext is not None:
            return ext.rht256_quant(x)
    return quantize_rowwise_int8(rotate_convrot_rows(x.float(), group_size=256))


def test_classify_lokr_convrot_regimes() -> None:
    # MOSS-Image 5B (K=3072, 8192) & Krea 2 12B (K=6144, 16384)
    assert classify_lokr_convrot_regime(12, 256) == ("A", 256, 1)   # MOSS K=3072 factor=12
    assert classify_lokr_convrot_regime(6, 512) == ("A", 256, 1)    # MOSS K=3072 factor=6
    assert classify_lokr_convrot_regime(16, 512) == ("A", 256, 1)   # MOSS K=8192 factor=16
    assert classify_lokr_convrot_regime(8, 768) == ("A", 256, 1)    # Krea2 K=6144 factor=8
    assert classify_lokr_convrot_regime(48, 64) == ("B", 64, 4)     # Exact divisor k2=64
    assert classify_lokr_convrot_regime(192, 16) == ("B", 16, 16)   # Exact divisor k2=16
    assert classify_lokr_convrot_regime(16, 192) == ("C", 64, 4)    # KohakuMoss default factor=16 on K=3072
    assert classify_lokr_convrot_regime(8, 384) == ("C", 64, 4)     # factor=8 on K=3072


@pytest.mark.parametrize(
    "n1,k1,n2,k2,rank,expected_regime",
    [
        # Regime A: Zero-butterfly exact commutation (256 | k2)
        (12, 12, 256, 256, None, "A"),   # MOSS 3072x3072 full LoKr factor=12
        (12, 12, 256, 256, 16, "A"),     # MOSS 3072x3072 factorized LoKr factor=12
        (16, 16, 192, 512, 32, "A"),     # MOSS ffn_down 3072x8192 factor=16
        # Regime B: Zero-butterfly exact commutation (power-of-4 divisor of 256)
        (16, 16, 64, 64, 16, "B"),       # 1024x1024 k2=64
        (64, 64, 16, 16, None, "B"),     # 1024x1024 k2=16
        # Regime C: Partial-Hadamard outer H_4 butterfly (KohakuMoss default factor=16 / factor=8 on K=3072!)
        (16, 16, 192, 192, 16, "C"),     # MOSS 3072x3072 factor=16 (k2=192 = 3*64, outer H_4 only!)
        (8, 8, 384, 384, 32, "C"),       # MOSS 3072x3072 factor=8 (k2=384 = 6*64, outer H_4 only!)
    ],
)
def test_convrot_online_lokr_isolated_and_negative_control(
    n1: int, k1: int, n2: int, k2: int, rank: int | None, expected_regime: str
) -> None:
    dev = _test_device()
    torch.manual_seed(42 + k2 + (rank or 0))
    m = 64
    k = k1 * k2
    n = n1 * n2

    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(n1, k1, device=dev, dtype=torch.float32) * 0.08
    strength = 0.7
    if rank is None:
        w2 = torch.randn(n2, k2, device=dev, dtype=torch.float32) * 0.04
        dw_exact = strength * torch.kron(w1, w2)
        adapter = ConvRotOnlineLoKr.from_lokr_weights(w1=w1, w2=w2, strength=strength)
    else:
        w2_a = torch.randn(n2, rank, device=dev, dtype=torch.float32) * 0.05
        w2_b = torch.randn(rank, k2, device=dev, dtype=torch.float32) * 0.05
        alpha = float(rank) * 0.5
        dw_exact = (strength * alpha / rank) * torch.kron(w1, w2_a @ w2_b)
        adapter = ConvRotOnlineLoKr.from_lokr_weights(
            w1=w1, w2_a=w2_a, w2_b=w2_b, strength=strength, alpha=alpha
        )

    assert adapter.regime == expected_regime
    xq, xs = _rht_quant(x)

    # 1. Exact isolated delta reference
    delta_ref = x.float() @ dw_exact.T
    # Negative control: a disabled (zero) branch MUST fail the isolated error threshold with rel_err == 1.0
    zero_err = (torch.zeros_like(delta_ref) - delta_ref).norm() / delta_ref.norm()
    assert zero_err > 0.99

    # 2. Isolated adapter output
    delta = torch.zeros((m, n), device=dev, dtype=torch.bfloat16)
    adapter.apply_into(delta, xq, xs)
    rel_err = (delta.float() - delta_ref).norm() / delta_ref.norm()
    cos = F.cosine_similarity(delta.float().flatten(), delta_ref.flatten(), dim=0).item()
    assert rel_err < 0.035, f"regime={expected_regime} ({n1}x{k1}, {n2}x{k2}, r={rank}) rel_err={rel_err:.4f}"
    assert cos > 0.9994, f"regime={expected_regime} cos={cos:.6f}"

    # 3. Gated isolated delta + in-place gated writeback into non-zero base output
    gate = torch.randn((n,), device=dev, dtype=torch.bfloat16) * 0.5
    gated_ref = delta_ref * gate.float()[None, :]
    gated_out = torch.zeros((m, n), device=dev, dtype=torch.bfloat16)
    adapter.apply_into(gated_out, xq, xs, gate=gate)
    gated_err = (gated_out.float() - gated_ref).norm() / gated_ref.norm()
    assert gated_err < 0.035, f"regime={expected_regime} gated_err={gated_err:.4f}"

    base_scale = max(float(gated_ref.std().item()), 1e-4)
    base = torch.randn((m, n), device=dev, dtype=torch.bfloat16) * base_scale
    before = base.clone()
    adapter.apply_into(base, xq, xs, gate=gate)
    assert not torch.equal(base, before)
    write_err = ((base.float() - before.float()) - gated_ref).norm() / gated_ref.norm()
    assert write_err < 0.035, f"regime={expected_regime} write_err={write_err:.4f}"


def test_convrot_lora_plus_lokr_simultaneous_stacking() -> None:
    """Verify stacking sub-ULP 8-step DMD ConvRotOnlineLoRA + Character ConvRotOnlineLoKr on ONE (xq, xs)."""
    dev = _test_device()
    torch.manual_seed(99)
    m, k, n = 64, 3072, 3072
    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
    # Sub-ULP DMD LoRA (||dW|| ~ 1e-4) + Character LoKr (factor=12 -> Regime A, zero-butterfly!)
    a = torch.randn(64, k, device=dev, dtype=torch.float32) * 0.002
    b = torch.randn(n, 64, device=dev, dtype=torch.float32) * 0.002
    w1 = torch.randn(12, 12, device=dev, dtype=torch.float32) * 0.08
    w2_a = torch.randn(256, 16, device=dev, dtype=torch.float32) * 0.04
    w2_b = torch.randn(16, 256, device=dev, dtype=torch.float32) * 0.04

    lora = ConvRotOnlineLoRA.from_lora_ab(a, b, strength=0.7, alpha=64.0)
    lokr = ConvRotOnlineLoKr.from_lokr_weights(w1=w1, w2_a=w2_a, w2_b=w2_b, strength=0.8, alpha=16.0)
    assert lokr.regime == "A"

    xq, xs = _rht_quant(x)
    out = torch.zeros((m, n), device=dev, dtype=torch.bfloat16)
    lora.apply_into(out, xq, xs)
    lokr.apply_into(out, xq, xs)

    delta_ref = x.float() @ (0.7 * (b @ a) + 0.8 * torch.kron(w1, w2_a @ w2_b)).T
    rel_err = (out.float() - delta_ref).norm() / delta_ref.norm()
    assert rel_err < 0.03, f"Stacked LoRA+LoKr rel_err={rel_err:.4f}"


def test_kronecker_gram_error_score_matches_materialized_exact() -> None:
    """Verify Kronecker-Gram identity matches materialized ||(W1 ⊗ W2_up) dT||_F^2 to FP32 precision."""
    dev = _test_device()
    torch.manual_seed(7)
    s, n1, k1, n2, r = 96, 12, 12, 256, 16
    w1 = torch.randn(n1, k1, device=dev, dtype=torch.float32) * 0.1
    w2_up = torch.randn(n2, r, device=dev, dtype=torch.float32) * 0.05
    dt = torch.randn(s, k1, r, device=dev, dtype=torch.float32) * 0.02

    # Materialized exact: Y_m = W1 @ dT_m @ W2_up^T -> [S, n1, n2]
    y_mat = torch.matmul(torch.matmul(w1, dt), w2_up.t())
    exact_sq = float(y_mat.square().sum().item())
    gram_sq = kronecker_gram_error_score(dt, w1, w2_up)
    assert abs(gram_sq - exact_sq) / max(exact_sq, 1e-12) < 1e-5

    # Full-W2 case (w2_up=None): Y_m = W1 @ dT_m
    dt_full = torch.randn(s, k1, n2, device=dev, dtype=torch.float32) * 0.02
    exact_full_sq = float(torch.matmul(w1, dt_full).square().sum().item())
    gram_full_sq = kronecker_gram_error_score(dt_full, w1, None)
    assert abs(gram_full_sq - exact_full_sq) / max(exact_full_sq, 1e-12) < 1e-5


def test_convrot_aligned_factors_and_trainable_lokr_grad_to_online() -> None:
    """Verify convrot_aligned_factors hits Regime A on MOSS & Krea 2 shapes and TrainableLoKr trains + converts cleanly."""
    for in_f, out_f in [(3072, 3072), (3072, 16384), (8192, 3072), (6144, 6144), (6144, 16384), (16384, 6144)]:
        n1, k1, n2, k2 = convrot_aligned_factors(in_f, out_f, target_factor=12, group_size=256)
        assert n1 * n2 == out_f and k1 * k2 == in_f
        regime, _, _ = classify_lokr_convrot_regime(k1, k2, group_size=256)
        assert regime == "A"

    dev = _test_device()
    torch.manual_seed(2026)
    mod = TrainableLoKr(3072, 3072, rank=16, alpha=8.0, target_factor=12).to(dev)
    assert mod.regime == "A"
    x = torch.randn(32, 3072, device=dev, dtype=torch.bfloat16) * 0.5

    # Exact zero output at initialization (w2_a == 0)
    assert float(mod(x).abs().max().item()) == 0.0

    # Non-zero gradients flow cleanly through bottleneck Kronecker path
    target = torch.randn(32, 3072, device=dev, dtype=torch.float32) * 0.1
    loss = F.mse_loss(mod(x).float(), target)
    loss.backward()
    assert mod.lokr_w2_a.grad is not None and float(mod.lokr_w2_a.grad.norm().item()) > 0.0

    # Take one AdamW step and verify in-memory conversion to ConvRotOnlineLoKr matches exact forward!
    with torch.no_grad():
        mod.lokr_w2_a.add_(torch.randn_like(mod.lokr_w2_a) * 0.04)
    online = mod.to_convrot_online(strength=1.0)
    assert online.regime == "A"
    xq, xs = _rht_quant(x)
    ref = mod(x).float()
    got = online.compute_delta(xq, xs, out_dtype=torch.bfloat16).float()
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.9994, f"TrainableLoKr -> ConvRotOnlineLoKr cos={cos:.6f}"
