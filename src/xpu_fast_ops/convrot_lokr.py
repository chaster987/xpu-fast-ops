"""ConvRot-Space Zero-Copy Online LoKr (Kronecker Product Adaptation) for INT8 ConvRot DiTs & LLMs.

Exploits the algebraic closure of ConvRot's Regular Hadamard `H_256 = H_4^{\\otimes 4}` under
Kronecker factorization `dW = s * (W1 \\otimes W2)` (`W1: [n1, k1]`, `W2: [n2, k2]`, `N=n1*n2`, `K=k1*k2`):

Three exact algebraic regimes (selected automatically from `(k1, k2, group_size=256)`):
  - Regime A (`k2 % G == 0`, e.g., MOSS `K=3072` `factor=12/6/4`, `K=8192` `factor=8/16/32`,
    Krea 2 `K=6144` `factor=8/12/24`):
      `H_K = I_{k1} \\otimes (I_{k2/G} \\otimes H_G)`
      -> `(W1 \\otimes W2) H_K = W1 \\otimes (W2 H_{k2})`.
      Zero butterfly, zero `dW` materialization, direct reuse of rotated INT8 `(x_rot_q, x_rot_scale)`
      via Intel oneDNN W8A8 GEMM!
  - Regime B (`k2` is a power-of-4 divisor of `G`, i.e., `k2 in {1, 4, 16, 64}`):
      `H_K = (I_{K/G} \\otimes H_{G/k2}) \\otimes H_{k2}`
      -> `(W1 \\otimes W2) H_K = (W1 H^{(1)}_{k1}) \\otimes (W2 H_{k2})`.
      Zero butterfly, zero `dW` materialization, direct reuse of rotated INT8 `(x_rot_q, x_rot_scale)`!
  - Regime C (non-commuting `k2`, e.g., KohakuMossTrainer default `factor=16` on MOSS `K=3072`
    where `k1=16, k2=192 = 3*64`, or `factor=8` where `k2=384 = 6*64`):
      Let `g = largest power of 4 dividing gcd(k2, G)` (`g=64` for `k2=192/384`), `p = G // g` (`p=4`).
      Since `H_G = H_p \\otimes H_g`, undoing ONLY the tiny outer `p`-point Hadamard `H_p`
      (4-point butterfly for `k2=192/384`) yields `X_g = X (I_{K/g} \\otimes H_g)`, which then
      commutes directly into `W2_rot = W2 (I_{k2/g} \\otimes H_g)` with zero `dW` materialization!

Supports all LyCORIS / KohakuMossTrainer LoKr variants:
  - Full Kronecker (`lokr_w1`, `lokr_w2`)
  - Half-factorized (`lokr_w1`, `lokr_w2_a`, `lokr_w2_b`, optional Tucker `lokr_t2`)
  - Dual-factorized (`lokr_w1_a`, `lokr_w1_b`, `lokr_w2_a`, `lokr_w2_b`)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from xpu_fast_ops.convrot_lora import quantize_rowwise_int8, rotate_convrot_rows
from xpu_fast_ops.sycl_ext import load_sycl_ext
from xpu_fast_ops.triton_kernels import build_regular_hadamard


def _largest_pow4_divisor(val: int, cap: int) -> int:
    g = 1
    while g * 4 <= cap and (val % (g * 4) == 0):
        g *= 4
    return g


def classify_lokr_convrot_regime(k1: int, k2: int, group_size: int = 256) -> tuple[str, int, int]:
    """Return `(regime, g_inner, p_outer)` for `(k1, k2)` under ConvRot `group_size`.

    - `"A"`: `k2 % group_size == 0` -> zero-butterfly exact commutation into `W2` (`g=group_size, p=1`).
    - `"B"`: `k2` is a power-of-4 divisor of `group_size` -> zero-butterfly exact commutation into both `W1, W2`
             (`g=k2, p=group_size // k2`, where `H_p` is absorbed into `W1` offline!).
    - `"C"`: partial-Hadamard commutation -> undo tiny outer `H_p` (`p = group_size // g`) online,
             absorb `H_g` into `W2` offline!
    """
    k_total = k1 * k2
    if k_total % group_size != 0:
        raise ValueError(f"K = k1*k2 = {k_total} must be divisible by group_size={group_size}")
    if k2 % group_size == 0:
        return "A", group_size, 1
    g = _largest_pow4_divisor(k2, group_size)
    if k2 == g:
        return "B", g, group_size // g
    return "C", g, group_size // g


def kronecker_gram_error_score(
    delta_t: torch.Tensor,
    w1: torch.Tensor,
    w2_up: torch.Tensor | None = None,
) -> float:
    """Exact squared Frobenius norm `||(W1 ⊗ W2_up) dT||_F^2` without materializing `[S, N]`.

    Kronecker generalization of the LoRA Gram identity:
      `||(W1 ⊗ W2_up) dT||_F^2 = sum_m <(W1^T W1) dT_m, dT_m (W2_up^T W2_up)>_F`
    where `delta_t` is `[S, k1, d]` (`d = r` for factorized `W2`, or `d = n2` for full `W2`),
    `w1` is `[n1, k1]`, and `w2_up` (optional) is `[n2, r]`.
    """
    dt = delta_t.float()
    g1 = w1.float().t() @ w1.float()
    left = torch.matmul(g1, dt)
    if w2_up is not None:
        g2 = w2_up.float().t() @ w2_up.float()
        right = torch.matmul(dt, g2)
    else:
        right = dt
    return float((left * right).sum().item())


def convrot_aligned_factors(
    in_features: int,
    out_features: int,
    *,
    target_factor: int = 12,
    group_size: int = 256,
) -> tuple[int, int, int, int]:
    """Choose Kronecker `(n1, k1, n2, k2)` guaranteeing ConvRot Regime A (`group_size | k2`).

    For any linear layer whose `in_features` is divisible by `group_size` (e.g., MOSS-Image 5B
    `K=3072/8192`, Krea 2 Turbo 12B `K=6144/16384`), choosing `k1` to divide `in_features // group_size`
    ensures `k2 = in_features // k1` is an exact multiple of `group_size`, unlocking zero-butterfly
    INT8 oneDNN inference (`~3x` faster than unaligned `factor=16`) at zero training cost.
    """
    if in_features % group_size != 0:
        raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
    n_groups = in_features // group_size
    k1_divs = [d for d in range(1, n_groups + 1) if n_groups % d == 0]
    k1 = min(k1_divs, key=lambda d: (abs(d - target_factor), -d))
    k2 = in_features // k1

    n1_divs = [d for d in range(1, min(out_features, 64) + 1) if out_features % d == 0 and (out_features // d) % 8 == 0]
    if not n1_divs:
        n1_divs = [d for d in range(1, out_features + 1) if out_features % d == 0]
    n1 = min(n1_divs, key=lambda d: (abs(d - target_factor), -d))
    n2 = out_features // n1
    return n1, k1, n2, k2


class TrainableLoKr(nn.Module):
    """Memory-efficient LyCORIS-compatible trainable LoKr module (zero `torch.kron` materialization).

    Designed for native Intel Arc XPU (no `bitsandbytes` needed: full 42-layer MOSS-Image `factor=12`
    has only 2.79M trainable parameters = ~44.6 MB FP32 AdamW state!) and CUDA training.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n1: int | None = None,
        k1: int | None = None,
        rank: int = 16,
        alpha: float = 8.0,
        target_factor: int = 12,
        group_size: int = 256,
    ) -> None:
        super().__init__()
        if n1 is None or k1 is None:
            an1, ak1, an2, ak2 = convrot_aligned_factors(
                in_features, out_features, target_factor=target_factor, group_size=group_size
            )
            n1 = an1 if n1 is None else n1
            k1 = ak1 if k1 is None else k1
        if out_features % n1 != 0 or in_features % k1 != 0:
            raise ValueError(
                f"Invalid Kronecker factors ({n1}, {k1}) for shape ({out_features}, {in_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.n1 = n1
        self.k1 = k1
        self.n2 = out_features // n1
        self.k2 = in_features // k1
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(rank)
        self.group_size = group_size
        self.regime, _, _ = classify_lokr_convrot_regime(self.k1, self.k2, group_size=group_size)

        # Standard LyCORIS init: w1 & w2_b Kaiming uniform, w2_a zeros -> exact delta=0 at step 0.
        self.lokr_w1 = nn.Parameter(torch.empty(self.n1, self.k1, dtype=torch.float32))
        self.lokr_w2_a = nn.Parameter(torch.zeros(self.n2, rank, dtype=torch.float32))
        self.lokr_w2_b = nn.Parameter(torch.empty(rank, self.k2, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lokr_w1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lokr_w2_b, a=math.sqrt(5))

    def forward(self, x2d: torch.Tensor) -> torch.Tensor:
        """Bottleneck-space Kronecker forward `[M, K] -> [M, N]` without ever materializing `[N, K]`."""
        m = x2d.shape[0]
        dt = x2d.dtype
        xv = x2d.reshape(m * self.k1, self.k2)
        t = F.linear(xv, self.lokr_w2_b.to(dt))
        t_w1 = torch.matmul(self.lokr_w1.to(dt), t.view(m, self.k1, self.rank))
        out = F.linear(t_w1.reshape(m * self.n1, self.rank), self.lokr_w2_a.to(dt))
        return out.view(m, self.out_features) * self.scale

    def export_lycoris_state(self, prefix: str, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Export standard LyCORIS / ComfyUI `.safetensors` keys."""
        return {
            f"{prefix}.lokr_w1": self.lokr_w1.detach().cpu().to(dtype),
            f"{prefix}.lokr_w2_a": self.lokr_w2_a.detach().cpu().to(dtype),
            f"{prefix}.lokr_w2_b": self.lokr_w2_b.detach().cpu().to(dtype),
            f"{prefix}.alpha": torch.tensor(self.alpha, dtype=torch.float32),
        }

    @torch.no_grad()
    def to_convrot_online(self, *, strength: float = 1.0, use_int8_w2: bool = True) -> "ConvRotOnlineLoKr":
        """Convert directly in memory into a zero-copy inference `ConvRotOnlineLoKr`."""
        return ConvRotOnlineLoKr.from_lokr_weights(
            w1=self.lokr_w1.detach(),
            w2_a=self.lokr_w2_a.detach(),
            w2_b=self.lokr_w2_b.detach(),
            strength=strength,
            alpha=self.alpha,
            group_size=self.group_size,
            use_int8_w2=use_int8_w2,
        )


def _rotate_rows_opt(mat_f32: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size <= 1:
        return mat_f32.contiguous()
    return rotate_convrot_rows(mat_f32, group_size=group_size)


class ConvRotOnlineLoKr(nn.Module):
    """ConvRot-space zero-copy online LoKr adapter for a single linear projection."""

    def __init__(
        self,
        *,
        regime: str,
        g_inner: int,
        p_outer: int,
        group_size: int,
        n1: int,
        k1: int,
        n2: int,
        k2: int,
        w1_bf16: torch.Tensor,           # [n1, k1] bfloat16 (scale folded; pre-rotated in regime B)
        w2_down_q: torch.Tensor | None,  # [r_or_n2, k2] int8 (regime A/B direct INT8 oneDNN path)
        w2_down_s: torch.Tensor | None,  # [r_or_n2] float32
        w2_down_bf16_t: torch.Tensor | None,  # [k2, r_or_n2] bfloat16 (fallback / regime C path)
        w2_up_bf16_t: torch.Tensor | None,    # [r, n2] bfloat16 if W2 is factorized, else None
        h_outer_bf16: torch.Tensor | None,    # [p_outer, p_outer] bfloat16 for regime C only
    ) -> None:
        super().__init__()
        self.regime = regime
        self.g_inner = g_inner
        self.p_outer = p_outer
        self.group_size = group_size
        self.n1 = n1
        self.k1 = k1
        self.n2 = n2
        self.k2 = k2
        self.register_buffer("w1", w1_bf16)
        if w2_down_q is not None:
            self.register_buffer("w2_down_q", w2_down_q)
            self.register_buffer("w2_down_s", w2_down_s)
        else:
            self.w2_down_q = None
            self.w2_down_s = None
        if w2_down_bf16_t is not None:
            self.register_buffer("w2_down_bf16_t", w2_down_bf16_t)
        else:
            self.w2_down_bf16_t = None
        if w2_up_bf16_t is not None:
            self.register_buffer("w2_up_bf16_t", w2_up_bf16_t)
        else:
            self.w2_up_bf16_t = None
        if h_outer_bf16 is not None:
            self.register_buffer("h_outer", h_outer_bf16)
        else:
            self.h_outer = None

    @classmethod
    @torch.no_grad()
    def from_lokr_weights(
        cls,
        *,
        w1: torch.Tensor | None = None,
        w1_a: torch.Tensor | None = None,
        w1_b: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        w2_a: torch.Tensor | None = None,
        w2_b: torch.Tensor | None = None,
        t2: torch.Tensor | None = None,
        strength: float = 1.0,
        alpha: float | None = None,
        group_size: int = 256,
        use_int8_w2: bool = True,
    ) -> "ConvRotOnlineLoKr":
        """Build a ConvRotOnlineLoKr directly from LyCORIS / KohakuMossTrainer tensors.

        Scale convention matches LyCORIS `LoKrModule`:
          - When `w2` is factorized (`w2_a, w2_b`), `dim = w2_b.shape[0]`, `scale = strength * (alpha / dim)`.
          - When both `w1` and `w2` are full matrices, `scale = strength` (LyCORIS ignores alpha for full LoKr).
        """
        # 1. Materialize tiny W1 [n1, k1]
        if w1 is not None:
            w1_f = w1.float()
        elif w1_a is not None and w1_b is not None:
            w1_f = w1_a.float() @ w1_b.float()
        else:
            raise ValueError("Provide either w1 or (w1_a, w1_b)")
        n1, k1 = int(w1_f.shape[0]), int(w1_f.shape[1])

        # 2. Resolve W2 (dense [n2, k2], factorized [n2, r] @ [r, k2], or Tucker)
        is_factorized = False
        if w2 is not None:
            w2_down_f = w2.float()
            w2_up_f = None
            n2, k2 = int(w2_down_f.shape[0]), int(w2_down_f.shape[1])
            scale = float(strength)
        elif w2_a is not None and w2_b is not None:
            if t2 is not None:
                # 2D Tucker core [r_out, r_in] -> collapse into w2_up = w2_a @ t2
                w2_up_f = w2_a.float() @ t2.float().reshape(w2_a.shape[1], w2_b.shape[0])
            else:
                w2_up_f = w2_a.float()
            w2_down_f = w2_b.float()  # [r, k2]
            is_factorized = True
            n2, k2 = int(w2_up_f.shape[0]), int(w2_down_f.shape[1])
            dim = int(w2_down_f.shape[0])
            eff_alpha = float(dim) if alpha is None else float(alpha)
            scale = float(strength) * (eff_alpha / float(dim))
        else:
            raise ValueError("Provide either w2 or (w2_a, w2_b)")

        regime, g_inner, p_outer = classify_lokr_convrot_regime(k1, k2, group_size=group_size)
        dev = w1_f.device

        # 3. Pre-rotate W1 (regime B only) and W2_down (all regimes with g_inner > 1)
        if regime == "B":
            w1_rot = _rotate_rows_opt(w1_f, p_outer) * scale
        else:
            w1_rot = w1_f * scale
        w2_down_rot = _rotate_rows_opt(w2_down_f, g_inner)

        w2_down_q: torch.Tensor | None = None
        w2_down_s: torch.Tensor | None = None
        w2_down_bf16_t: torch.Tensor | None = None
        h_outer_bf16: torch.Tensor | None = None

        if regime in ("A", "B") and use_int8_w2 and (k2 % 8 == 0):
            # Direct zero-copy INT8 oneDNN GEMM reusing rotated (x_rot_q, x_rot_scale)!
            w2_down_q, w2_down_s = quantize_rowwise_int8(w2_down_rot)
        else:
            w2_down_bf16_t = w2_down_rot.to(torch.bfloat16).t().contiguous()

        if regime == "C":
            h_outer_bf16 = build_regular_hadamard(p_outer, device=dev, dtype=torch.bfloat16).contiguous()

        w2_up_bf16_t = w2_up_f.to(torch.bfloat16).t().contiguous() if (is_factorized and w2_up_f is not None) else None

        return cls(
            regime=regime,
            g_inner=g_inner,
            p_outer=p_outer,
            group_size=group_size,
            n1=n1,
            k1=k1,
            n2=n2,
            k2=k2,
            w1_bf16=w1_rot.to(torch.bfloat16).contiguous(),
            w2_down_q=w2_down_q,
            w2_down_s=w2_down_s,
            w2_down_bf16_t=w2_down_bf16_t,
            w2_up_bf16_t=w2_up_bf16_t,
            h_outer_bf16=h_outer_bf16,
        )

    @torch.no_grad()
    def _compute_bottleneck(
        self,
        x_rot_q: torch.Tensor,
        x_rot_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Compute bottleneck tensor `t_w1 [M, n1, d_mid]` (`d_mid = r` if factorized else `n2`)."""
        m, k = x_rot_q.shape
        ext = load_sycl_ext()
        deferred_scale = False

        if self.regime in ("A", "B"):
            # Zero-butterfly! Reshape [M, K] -> [M * k1, k2] with ZERO copy!
            if self.w2_down_q is not None and self.w2_down_s is not None:
                x_view = x_rot_q.view(m * self.k1, self.k2)
                xs_rep = x_rot_scale.reshape(m, 1).expand(m, self.k1).reshape(m * self.k1).contiguous()
                if ext is not None and x_rot_q.device.type == "xpu":
                    t = ext.onednn_w8a8_gemm(
                        x_view, self.w2_down_q, xs_rep, self.w2_down_s, None, None, True, True
                    )
                else:
                    t = (
                        (x_view.float() @ self.w2_down_q.float().t())
                        * (xs_rep.reshape(-1, 1) * self.w2_down_s.reshape(1, -1))
                    ).to(out_dtype)
            else:
                assert self.w2_down_bf16_t is not None
                # Defer per-row scale `x_rot_scale [M]` to tiny bottleneck [M, n1, d_mid] (saves full [M, K] multiply!)
                x_bf = x_rot_q.to(out_dtype).view(m * self.k1, self.k2)
                t = torch.mm(x_bf, self.w2_down_bf16_t.to(out_dtype))
                deferred_scale = True
        else:
            # Regime C: undo ONLY outer H_p (p=4 uses analytical 0.5*(sum - 2x) butterfly!),
            # keeping H_g absorbed in W2 and deferring per-row `x_rot_scale` to tiny bottleneck!
            assert self.w2_down_bf16_t is not None
            n_grp = k // self.group_size
            xg = x_rot_q.to(out_dtype).view(m * n_grp, self.p_outer, self.g_inner)
            if self.p_outer == 4:
                # Regular Hadamard H_4 = 0.5 * (11^T - 2 J) (anti-diagonal -1) -> vectorized sum-sub with ZERO matmul!
                xg = 0.5 * (xg.sum(dim=1, keepdim=True) - 2.0 * xg.flip(1))
            else:
                assert self.h_outer is not None
                xg = torch.matmul(self.h_outer.to(out_dtype), xg)
            t = torch.mm(xg.view(m * self.k1, self.k2), self.w2_down_bf16_t.to(out_dtype))
            deferred_scale = True

        # Apply W1 [n1, k1] in bottleneck space BEFORE W2_up [r, n2] -> up to 32x fewer FLOPs!
        d_mid = t.shape[1]
        t_w1 = torch.matmul(self.w1.to(out_dtype), t.view(m, self.k1, d_mid))
        if deferred_scale:
            t_w1.mul_(x_rot_scale.to(out_dtype).view(m, 1, 1))
        return t_w1

    @torch.no_grad()
    def compute_delta(
        self,
        x_rot_q: torch.Tensor,
        x_rot_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Compute `delta [M, N]` directly from rotated INT8 `(x_rot_q [M, K], x_rot_scale [M])`."""
        m = x_rot_q.shape[0]
        t_w1 = self._compute_bottleneck(x_rot_q, x_rot_scale, out_dtype=out_dtype)
        if self.w2_up_bf16_t is not None:
            d_mid = t_w1.shape[2]
            delta = torch.mm(t_w1.reshape(m * self.n1, d_mid), self.w2_up_bf16_t.to(out_dtype))
            return delta.view(m, self.n1 * self.n2)
        return t_w1.reshape(m, self.n1 * self.n2)

    @torch.no_grad()
    def apply_into(
        self,
        out_2d: torch.Tensor,
        x_rot_q: torch.Tensor,
        x_rot_scale: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """In-place `out_2d += compute_delta(x_rot_q, x_rot_scale) (* gate)` (uses zero-temp `addmm_` when contiguous)."""
        m = x_rot_q.shape[0]
        t_w1 = self._compute_bottleneck(x_rot_q, x_rot_scale, out_dtype=out_2d.dtype)
        if self.w2_up_bf16_t is not None:
            d_mid = t_w1.shape[2]
            if gate is None and out_2d.is_contiguous():
                # Zero-allocation in-place Kronecker up-projection directly into contiguous [M, n1*n2]!
                out_2d.view(m * self.n1, self.n2).addmm_(
                    t_w1.reshape(m * self.n1, d_mid), self.w2_up_bf16_t.to(out_2d.dtype)
                )
                return out_2d
            delta = torch.mm(t_w1.reshape(m * self.n1, d_mid), self.w2_up_bf16_t.to(out_2d.dtype)).view(
                m, self.n1 * self.n2
            )
        else:
            delta = t_w1.reshape(m, self.n1 * self.n2)
        if gate is not None:
            out_2d.addcmul_(delta, gate.to(out_2d.dtype)[None, :])
        else:
            out_2d.add_(delta)
        return out_2d
