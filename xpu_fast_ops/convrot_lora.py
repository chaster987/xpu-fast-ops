"""Online LoRA for a linear layer with block-rotated INT8 activations.

For orthogonal H, X A.T B.T equals (X H) (A H).T B.T before rounding.
Quantizing the rotated A lets the adapter reuse the fused backbone's INT8
codes and row scales. The rank-sized intermediate and B stay in BF16 on
the native XPU path. No extra unrotated input tensor is required.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from xpu_fast_ops.sycl_ext import load_sycl_ext
from xpu_fast_ops.triton_kernels import build_regular_hadamard


def rotate_convrot_rows(mat_f32: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Apply group-wise Regular Hadamard rotation `mat @ H_G` along the last dimension."""
    r, k = mat_f32.shape
    if k % group_size != 0:
        raise ValueError(f"Inner dim K={k} must be divisible by group_size={group_size}")
    h = build_regular_hadamard(group_size, device=mat_f32.device, dtype=torch.float32)
    return (mat_f32.view(r, k // group_size, group_size) @ h).view(r, k)


def quantize_rowwise_int8(mat_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization returning `(q_i8 [R, K], scale_f32 [R])`."""
    amax = mat_f32.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=1e-12)
    q = (mat_f32 / scale).round().clamp(-128.0, 127.0).to(torch.int8).contiguous()
    return q, scale.reshape(-1).contiguous()


class ConvRotOnlineLoRA(nn.Module):
    """ConvRot online LoRA adapter for a single linear projection."""

    def __init__(self, a_rot_q: torch.Tensor, a_rot_scale: torch.Tensor, b_t_bf16: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("a_rot_q", a_rot_q)         # [rank, K] int8 (pre-rotated by H_G)
        self.register_buffer("a_rot_scale", a_rot_scale) # [rank] float32
        self.register_buffer("b_t", b_t_bf16)            # [rank, N] bfloat16 contiguous (scale folded)

    @classmethod
    @torch.no_grad()
    def from_lora_ab(
        cls,
        lora_down: torch.Tensor,
        lora_up: torch.Tensor,
        *,
        strength: float = 1.0,
        alpha: float | None = None,
        group_size: int = 256,
    ) -> "ConvRotOnlineLoRA":
        """Build a ConvRot-space online LoRA directly from Kohya `(lora_down [R, K], lora_up [N, R])`."""
        rank = int(lora_down.shape[0])
        eff_alpha = float(rank) if alpha is None else float(alpha)
        scale = float(strength) * (eff_alpha / float(rank))
        a_rot = rotate_convrot_rows(lora_down.float(), group_size=group_size)
        a_q, a_s = quantize_rowwise_int8(a_rot)
        b_t = (lora_up.float() * scale).to(torch.bfloat16).t().contiguous()
        return cls(a_q, a_s, b_t)

    @torch.no_grad()
    def apply_into(
        self,
        out_2d: torch.Tensor,
        x_rot_q: torch.Tensor,
        x_rot_scale: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """In-place `out_2d += ((x_rot_q @ A_rot^T) @ B^T) * gate` reusing rotated INT8 `(x_rot_q, x_rot_scale)`."""
        ext = load_sycl_ext()
        if ext is not None and x_rot_q.device.type == "xpu":
            h = ext.onednn_w8a8_gemm(x_rot_q, self.a_rot_q, x_rot_scale, self.a_rot_scale, None, None, True, True)
        else:
            h = ((x_rot_q.float() @ self.a_rot_q.float().t()) * (x_rot_scale.reshape(-1, 1) * self.a_rot_scale.reshape(1, -1))).to(out_2d.dtype)
        b_eff = self.b_t * gate[None, :] if gate is not None else self.b_t
        out_2d.addmm_(h, b_eff)
        return out_2d
