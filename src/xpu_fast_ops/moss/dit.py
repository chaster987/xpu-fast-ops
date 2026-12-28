"""Full 100%-Resident MOSS-Image 5B Single-Stream DiT + Scheduler on Intel XPU (xpu-fast-ops).

Accelerates EVERY block of `moss_image_sft_int8_convrot.safetensors` (`5.41 GB` -> `~4.7 GiB` XPU RAM,
100% resident with ZERO weight streaming!) using:
  - Native SYCL 2020 `rmsnorm_adaln_rht256_quant` + `situ_rht256_quant` + `head_rmsnorm_halfrope_quant_perblock_i8`
  - Pre-transposed NN `ffn_down` (`transpose_2d_i8`) + Intel oneDNN v3.11.2 INT8 GEMM + fused residual epilogue
  - Triton-XPU Per-Block INT8 SageAttention (`SageV7`) with optional exact BF16 SDPA toggle
  - 100% bit-exact invariant hoisting: precomputes `rope_pos/neg` and `text_embedder` (2 BF16 blocks) ONCE per image,
    and shares `video_embedder(latents)` across positive & negative CFG branches!
  - Optional CFG negative-branch reuse / CFG-interval stop / Taylor feature forecasting / mid-step Flow preview!
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from xpu_fast_ops import (
    ConvRotOnlineLoKr,
    FastPinnedSafetensorsReader,
    load_sycl_ext,
    query_host_memory,
    sage_attention_prequant_xpu,
)
from xpu_fast_ops.triton_kernels import _hybrid_xpu_gemm_epilogue, build_regular_hadamard


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return y.to(x.dtype) * weight


def _situ_torch(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _moss_half_rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class _TextBlockBF16(nn.Module):
    def __init__(self, dim: int = 3072, ffn_dim: int = 8192, heads: int = 24) -> None:
        super().__init__()
        self.heads = heads
        self.norm1_w: torch.Tensor
        self.norm2_w: torch.Tensor
        self.q_norm_w: torch.Tensor
        self.k_norm_w: torch.Tensor
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)
        self.register_buffer("norm1_w", torch.ones(dim, dtype=torch.bfloat16))
        self.register_buffer("norm2_w", torch.ones(dim, dtype=torch.bfloat16))
        self.register_buffer("q_norm_w", torch.ones(dim // heads, dtype=torch.bfloat16))
        self.register_buffer("k_norm_w", torch.ones(dim // heads, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(_rms_norm_bf16(x, self.norm1_w)).chunk(3, -1)
        shape = (*q.shape[:2], self.heads, q.shape[-1] // self.heads)
        q = _rms_norm_bf16(q.view(shape), self.q_norm_w)
        k = _rms_norm_bf16(k.view(shape), self.k_norm_w)
        q = _moss_half_rotate(q, rope).transpose(1, 2).to(v.dtype)
        k = _moss_half_rotate(k, rope).transpose(1, 2).to(v.dtype)
        v = v.view(shape).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.proj(ao)
        y = _rms_norm_bf16(x, self.norm2_w)
        return x + self.ffn_down(_situ_torch(self.ffn_up(y), self.ffn_gate(y)))


class MOSSImageFusedBlock(nn.Module):
    """Single MOSS-Image 5B INT8 ConvRot DiT block (SYCL + oneDNN + Triton SageAttention)."""

    def __init__(
        self,
        w_qkv: torch.Tensor, ws_qkv: torch.Tensor,
        w_o: torch.Tensor, ws_o: torch.Tensor,
        w_up_gate: torch.Tensor, ws_up_gate: torch.Tensor,
        w_down: torch.Tensor, ws_down: torch.Tensor,
        norm1_w: torch.Tensor, norm2_w: torch.Tensor,
        q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
        *, w_down_is_nn: bool = True,
    ) -> None:
        super().__init__()
        self.register_buffer("w_qkv", w_qkv)
        self.register_buffer("ws_qkv", ws_qkv)
        self.register_buffer("w_o", w_o)
        self.register_buffer("ws_o", ws_o)
        self.register_buffer("w_up_gate", w_up_gate)
        self.register_buffer("ws_up_gate", ws_up_gate)
        self.register_buffer("w_down", w_down)
        self.register_buffer("ws_down", ws_down)
        self.register_buffer("norm1_w", norm1_w)
        self.register_buffer("norm2_w", norm2_w)
        self.register_buffer("q_norm_w", q_norm_w)
        self.register_buffer("k_norm_w", k_norm_w)
        self.w_down_is_nn = w_down_is_nn
        # Optional ConvRot-space online LoRA & LoKr adapters (can stack simultaneously!)
        self.lora_online: dict[str, torch.Tensor] | None = None
        self.lokr_online: dict[str, ConvRotOnlineLoKr] | None = None

    def set_online_lora(
        self,
        aq_qkv: torch.Tensor, as_qkv: torch.Tensor, b_q: torch.Tensor, b_k: torch.Tensor, b_v: torch.Tensor,
        aq_o: torch.Tensor, as_o: torch.Tensor, b_o: torch.Tensor,
        aq_ug: torch.Tensor, as_ug: torch.Tensor, b_ug: torch.Tensor,
        aq_down: torch.Tensor, as_down: torch.Tensor, b_down: torch.Tensor,
    ) -> None:
        self.lora_online = {
            "aq_qkv": aq_qkv, "as_qkv": as_qkv,
            "b_q_t": b_q.t().contiguous(), "b_k_t": b_k.t().contiguous(), "b_v_t": b_v.t().contiguous(),
            "aq_o": aq_o, "as_o": as_o, "b_o_t": b_o.t().contiguous(),
            "aq_ug": aq_ug, "as_ug": as_ug, "b_ug_t": b_ug.t().contiguous(),
            "aq_down": aq_down, "as_down": as_down, "b_down_t": b_down.t().contiguous(),
        }

    def clear_online_lora(self) -> None:
        self.lora_online = None

    def set_online_lokr(self, adapters: dict[str, ConvRotOnlineLoKr]) -> None:
        self.lokr_online = adapters

    def clear_online_lokr(self) -> None:
        self.lokr_online = None

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        sa: torch.Tensor, sha: torch.Tensor, ga: torch.Tensor,
        sf: torch.Tensor, shf: torch.Tensor, gf: torch.Tensor,
        ext,
        *,
        use_sage: bool = True,
    ) -> torch.Tensor:
        # x: [1, M, 3072] BF16, rope: [1, M, 128] FP32, mod vectors: [3072] BF16
        bsz, seq_len, dim = x.shape
        x2d = x.reshape(seq_len, dim)

        # 1. Fused RMSNorm + AdaLN + RHT256 -> Packed QKV [9216, 3072]
        lora = self.lora_online
        lokr = self.lokr_online
        xq, xs = ext.rmsnorm_adaln_rht256_quant(x2d, self.norm1_w, 1e-6, sa, sha)
        qkv_2d = ext.onednn_w8a8_gemm(xq, self.w_qkv, xs, self.ws_qkv, None, None, True, True)
        if lora is not None:
            hqkv = ext.onednn_w8a8_gemm(xq, lora["aq_qkv"], xs, lora["as_qkv"], None, None, True, True)
            r = lora["b_q_t"].shape[0]
            qkv_2d[:, :3072].addmm_(hqkv[:, :r], lora["b_q_t"])
            qkv_2d[:, 3072:6144].addmm_(hqkv[:, r : 2 * r], lora["b_k_t"])
            qkv_2d[:, 6144:9216].addmm_(hqkv[:, 2 * r :], lora["b_v_t"])
            del hqkv
        if lokr is not None:
            if "qkv" in lokr:
                lokr["qkv"].apply_into(qkv_2d, xq, xs)
            else:
                if "q" in lokr:
                    lokr["q"].apply_into(qkv_2d[:, :3072], xq, xs)
                if "k" in lokr:
                    lokr["k"].apply_into(qkv_2d[:, 3072:6144], xq, xs)
                if "v" in lokr:
                    lokr["v"].apply_into(qkv_2d[:, 6144:9216], xq, xs)
        del xq, xs
        qkv = qkv_2d.view(1, seq_len, 9216)
        q4 = qkv[:, :, :3072].view(1, seq_len, 24, 128)
        k4 = qkv[:, :, 3072:6144].view(1, seq_len, 24, 128)
        v4 = qkv[:, :, 6144:9216].view(1, seq_len, 24, 128)

        # 2. Fused QK-Norm + MOSS 4-Axis Half-Split RoPE + Attention
        if use_sage:
            qi, qs = ext.head_rmsnorm_halfrope_quant_perblock_i8(q4, self.q_norm_w, 1e-6, 64, False, rope)
            ki, ks = ext.head_rmsnorm_halfrope_quant_perblock_i8(k4, self.k_norm_w, 1e-6, 32, True, rope)
            vf = ext.transpose_bmd_bf16_to_bhm_fp16(v4)
            ao = sage_attention_prequant_xpu(qi, ki, vf, qs, ks, out_dtype=torch.bfloat16)
            del qi, ki, vf, qs, ks
        else:
            qb = ext.head_rmsnorm_halfrope_transpose_bf16(q4, self.q_norm_w, 1e-6, rope)
            kb = ext.head_rmsnorm_halfrope_transpose_bf16(k4, self.k_norm_w, 1e-6, rope)
            vb = ext.transpose_bmd_to_bhm_bf16(v4)
            ao = F.scaled_dot_product_attention(qb, kb, vb)
            del qb, kb, vb
        del qkv, qkv_2d, q4, k4, v4

        # 3. Output proj `o` + fused residual*gate_a (zero-copy 4D BHM -> RHT256 + INT8 when available!)
        if hasattr(ext, "rht256_bhm_quant"):
            oq, os_ = ext.rht256_bhm_quant(ao)
            del ao
        else:
            ao_2d = ao.transpose(1, 2).reshape(seq_len, dim).contiguous()
            del ao
            oq, os_ = ext.rht256_quant(ao_2d)
            del ao_2d
        h2d = _hybrid_xpu_gemm_epilogue(
            oq, self.w_o, os_, self.ws_o, None, out_dtype=torch.bfloat16,
            residual=x2d, residual_scale=ga, prefer_tn_layout=True,
        )
        if lora is not None:
            ho = ext.onednn_w8a8_gemm(oq, lora["aq_o"], os_, lora["as_o"], None, None, True, True)
            h2d.addmm_(ho, lora["b_o_t"] * ga[None, :])
            del ho
        if lokr is not None and "o" in lokr:
            lokr["o"].apply_into(h2d, oq, os_, gate=ga)
        del oq, os_

        # 4. Fused RMSNorm + AdaLN + RHT256 -> ffn_up_gate -> Fused SYCL SiTU + RHT256 -> ffn_down + residual
        mq, ms = ext.rmsnorm_adaln_rht256_quant(h2d, self.norm2_w, 1e-6, sf, shf)
        ug = ext.onednn_w8a8_gemm(mq, self.w_up_gate, ms, self.ws_up_gate, None, None, True, True)
        if lora is not None:
            hug = ext.onednn_w8a8_gemm(mq, lora["aq_ug"], ms, lora["as_ug"], None, None, True, True)
            ug.addmm_(hug, lora["b_ug_t"])
            del hug
        if lokr is not None and "ffn_up_gate" in lokr:
            lokr["ffn_up_gate"].apply_into(ug, mq, ms)
        del mq, ms
        dq, ds = ext.situ_rht256_quant(ug[:, :8192], ug[:, 8192:])
        del ug
        out2d = _hybrid_xpu_gemm_epilogue(
            dq, self.w_down, ds, self.ws_down, None, out_dtype=torch.bfloat16,
            residual=h2d, residual_scale=gf, prefer_tn_layout=not self.w_down_is_nn,
            weight_is_nn=self.w_down_is_nn,
        )
        if lora is not None:
            hd = ext.onednn_w8a8_gemm(dq, lora["aq_down"], ds, lora["as_down"], None, None, True, True)
            out2d.addmm_(hd, lora["b_down_t"] * gf[None, :])
            del hd
        if lokr is not None and "ffn_down" in lokr:
            lokr["ffn_down"].apply_into(out2d, dq, ds, gate=gf)
        del dq, ds
        return out2d.view(1, seq_len, dim)


class MOSSImageScheduler:
    """Exact MOSSImageScheduler (V2 nearest-grid FlowMatchEulerDiscreteScheduler)."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, training_shift: float = 1.0) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.training_shift = training_shift

    def build_schedule(self, num_inference_steps: int) -> tuple[list[float], list[float]]:
        """Returns `(timesteps, sigmas_with_zero)` matching official MOSSImageScheduler."""
        total = self.num_train_timesteps

        def grid(count: int, sh: float) -> torch.Tensor:
            lower = sh / (total + sh - 1)
            values = torch.linspace(1.0, lower, count, dtype=torch.float32)
            return sh * values / (1.0 + (sh - 1.0) * values)

        sigmas = grid(num_inference_steps, self.shift)
        training = grid(total, self.training_shift).flip(0)
        upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
        lower = (upper - 1).clamp(min=0)
        nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
        snapped = torch.unique_consecutive(training[nearest])
        timesteps = (snapped * total).tolist()
        sigmas_ext = snapped.tolist() + [0.0]
        return timesteps, sigmas_ext


@dataclass
class MOSSGenConfig:
    height: int = 1024
    width: int = 1024
    steps: int = 50
    guidance_scale: float = 3.0
    shift: float = 5.0
    seed: int = 42
    use_sage: bool = True
    uncond_skip_layers: tuple[int, ...] = (22,)
    # Optional acceleration knobs (default = 100% official exact!)
    cfg_stop_ratio: float = 1.0          # e.g. 0.88 skips negative branch in final 12% steps
    uncond_reuse_stride: int = 1         # e.g. 2 reuses v_uncond every 2nd step after warmup
    uncond_warmup_steps: int = 6         # full CFG during early composition steps
    cond_forecast_stride: int = 1        # simple Taylor stride (superseded by spectrum_max_consec)
    forecast_start_ratio: float = 0.20
    forecast_stop_ratio: float = 0.90
    # Spectrum Chebyshev Spectral Feature Forecasting (arXiv:2603.01623, pre-head x_video!)
    spectrum_max_consec: int = 0         # 0=off, 1=~1.6x faster (25s/50s), 2=~2.2x faster (50s)
    spectrum_warmup: int = 6             # exact evals at start for composition + text layout
    spectrum_tail: int = 2               # exact evals at end for razor-sharp strokes
    spectrum_degree: int = 4
    spectrum_ridge: float = 0.1
    spectrum_blend: float = 0.5
    spectrum_history: int = 8


class _ChebyshevFeatureForecaster:
    """History-weighted Ridge-Chebyshev feature forecaster (Spectrum, arXiv:2603.01623).

    Forecasts pre-head video hidden states `x_video [1, H*W, 3072]` so the exact timestep's
    `video_head_modulation` + `final_linear_video` still run on every forecasted step!
    """

    def __init__(
        self,
        degree: int = 4,
        ridge_lambda: float = 0.1,
        max_history: int = 8,
        blend_weight: float = 0.5,
    ) -> None:
        self.degree = degree
        self.ridge_lambda = ridge_lambda
        self.max_history = max(2, max_history)
        self.blend_weight = blend_weight
        self._coords: list[float] = []
        self._feats: list[torch.Tensor] = []  # stored in BF16 on XPU (~24 MB per anchor at 1024^2)

    @staticmethod
    def _basis(coords: torch.Tensor, degree: int) -> torch.Tensor:
        cols = [torch.ones_like(coords)]
        if degree >= 1:
            cols.append(coords)
        for _ in range(2, degree + 1):
            cols.append(2.0 * coords * cols[-1] - cols[-2])
        return torch.stack(cols[: degree + 1], dim=-1)

    def ready(self) -> bool:
        return len(self._coords) >= self.degree + 1

    def update(self, coord: float, feat: torch.Tensor) -> None:
        self._coords.append(float(coord))
        self._feats.append(feat.detach())
        if len(self._coords) > self.max_history:
            self._coords.pop(0)
            self._feats.pop(0)

    def predict(self, coord: float) -> torch.Tensor:
        xs = torch.tensor(self._coords, dtype=torch.float32)
        design = self._basis(xs, self.degree)  # [K, P]
        p = design.shape[1]
        lhs = design.T @ design + self.ridge_lambda * torch.eye(p, dtype=torch.float32)
        chol = torch.linalg.cholesky(lhs)
        phi = self._basis(torch.tensor([float(coord)], dtype=torch.float32), self.degree)
        w_spec = (phi @ torch.cholesky_solve(design.T, chol)).reshape(-1)

        k = len(self._coords)
        w_lin = torch.zeros(k, dtype=torch.float32)
        spacing = self._coords[-1] - self._coords[-2]
        if abs(spacing) > 1e-12:
            ratio = (float(coord) - self._coords[-1]) / spacing
            w_lin[-2] = -ratio
            w_lin[-1] = 1.0 + ratio
        else:
            w_lin[-1] = 1.0

        w = self.blend_weight * w_spec + (1.0 - self.blend_weight) * w_lin
        acc = torch.zeros_like(self._feats[0], dtype=torch.float32)
        for wi, fi in zip(w.tolist(), self._feats):
            if abs(wi) > 1e-9:
                acc.add_(fi.float(), alpha=wi)
        return acc.to(self._feats[0].dtype)


class MOSSImageDiT(nn.Module):
    """Complete 42-layer MOSS-Image 5B Single-Stream DiT (100% resident on Intel XPU)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.ext = load_sycl_ext()
        if self.ext is None:
            raise RuntimeError("xpu-fast-ops SYCL extension unavailable")
        self.latent_channels = 128
        self.dim = 3072
        self.freq_dim = 256
        self.video_embedder = nn.Linear(128, 3072)
        self.text_proj = nn.Linear(4096, 3072)
        self.text_blocks = nn.ModuleList([_TextBlockBF16(), _TextBlockBF16()])
        self.time_fc0 = nn.Linear(256, 3072)
        self.time_fc2 = nn.Linear(3072, 3072)
        self.shared_block_modulation = nn.Linear(3072, 6 * 3072)
        self.video_head_modulation = nn.Linear(3072, 2 * 3072)
        self.final_linear_video = nn.Linear(3072, 128, bias=False)
        self.register_buffer("final_norm_video_w", torch.ones(3072, dtype=torch.bfloat16))
        self.register_buffer("rope_bands", torch.empty(16, dtype=torch.float32))
        self.layers = nn.ModuleList()

    @classmethod
    @torch.no_grad()
    def from_safetensors(cls, path: str, device: str | torch.device = "xpu", verbose: bool = True) -> "MOSSImageDiT":
        t0 = time.perf_counter()
        dev = torch.device(device)
        model = cls(dev)
        ext = model.ext

        # CPU FP32 bands (matches training exact precision)
        exp = torch.arange(16, dtype=torch.float32) / 16.0
        model.rope_bands = (1.0 / (10000.0 ** exp)).to(dev)

        with FastPinnedSafetensorsReader(path, use_pin_memory=True) as sf:
            def load_lin(lin: nn.Linear, key: str) -> None:
                lin.weight.data = sf.read_cpu_small(f"{key}.weight").to(dev, torch.bfloat16)
                if lin.bias is not None:
                    lin.bias.data = sf.read_cpu_small(f"{key}.bias").to(dev, torch.bfloat16)

            load_lin(model.video_embedder, "video_embedder")
            load_lin(model.text_proj, "text_embedder.proj")
            for bi in range(2):
                tb: _TextBlockBF16 = model.text_blocks[bi]  # type: ignore[assignment]
                bp = f"text_embedder.blocks.{bi}"
                tb.norm1_w = sf.read_cpu_small(f"{bp}.norm1.weight").to(dev, torch.bfloat16)
                tb.norm2_w = sf.read_cpu_small(f"{bp}.norm2.weight").to(dev, torch.bfloat16)
                tb.q_norm_w = sf.read_cpu_small(f"{bp}.q_norm.weight").to(dev, torch.bfloat16)
                tb.k_norm_w = sf.read_cpu_small(f"{bp}.k_norm.weight").to(dev, torch.bfloat16)
                load_lin(tb.qkv, f"{bp}.qkv")
                load_lin(tb.proj, f"{bp}.proj")
                load_lin(tb.ffn_gate, f"{bp}.ffn_gate")
                load_lin(tb.ffn_up, f"{bp}.ffn_up")
                load_lin(tb.ffn_down, f"{bp}.ffn_down")

            load_lin(model.time_fc0, "time_embedding.0")
            load_lin(model.time_fc2, "time_embedding.2")
            load_lin(model.shared_block_modulation, "shared_block_modulation")
            load_lin(model.video_head_modulation, "video_head_modulation")
            load_lin(model.final_linear_video, "final_linear_video")
            model.final_norm_video_w = sf.read_cpu_small("final_norm_video.weight").to(dev, torch.bfloat16)

            w_down_scratch = torch.empty((3072, 8192), device=dev, dtype=torch.int8)
            for i in range(42):
                p = f"layers.{i}"
                w_qkv = sf.read_to_device(f"{p}.proj.qkv.weight", dev)
                ws_qkv = sf.read_cpu_small(f"{p}.proj.qkv.weight_scale").reshape(-1).to(dev, torch.float32)
                w_o = sf.read_to_device(f"{p}.proj.o.weight", dev)
                ws_o = sf.read_cpu_small(f"{p}.proj.o.weight_scale").reshape(-1).to(dev, torch.float32)
                w_ug = sf.read_to_device(f"{p}.proj.ffn_up_gate.weight", dev)
                ws_ug = sf.read_cpu_small(f"{p}.proj.ffn_up_gate.weight_scale").reshape(-1).to(dev, torch.float32)
                sf.read_to_device(f"{p}.proj.ffn_down.weight", dev, dst=w_down_scratch)
                w_down_nn = ext.transpose_2d_i8(w_down_scratch)
                ws_down = sf.read_cpu_small(f"{p}.proj.ffn_down.weight_scale").reshape(-1).to(dev, torch.float32)
                n1 = sf.read_cpu_small(f"{p}.norm1.weight").to(dev, torch.bfloat16)
                n2 = sf.read_cpu_small(f"{p}.norm2.weight").to(dev, torch.bfloat16)
                qn = sf.read_cpu_small(f"{p}.q_norm.weight").to(dev, torch.float32)
                kn = sf.read_cpu_small(f"{p}.k_norm.weight").to(dev, torch.float32)
                model.layers.append(
                    MOSSImageFusedBlock(
                        w_qkv, ws_qkv, w_o, ws_o, w_ug, ws_ug, w_down_nn, ws_down,
                        n1, n2, qn, kn, w_down_is_nn=True,
                    )
                )
            del w_down_scratch

        torch.xpu.synchronize()
        model.eval()
        if verbose:
            dt = time.perf_counter() - t0
            alloc_gb = torch.xpu.memory_allocated() / (1024 ** 3)
            print(f"[MOSS-DiT] Loaded 42/42 layers 100% resident in {dt:.2f}s | XPU={alloc_gb:.2f} GiB | {query_host_memory().summary()}", flush=True)
        return model

    @torch.no_grad()
    def apply_lora(
        self,
        lora_path: str,
        *,
        strength: float = 0.7,
        mode: str = "online",
        verbose: bool = True,
    ) -> dict[str, float]:
        """Apply a Kohya-format MOSS-Image LoRA in ConvRot rotated space!

        Because ConvRot Hadamard H_256 is orthogonal (`H @ H^T = I`):
          - `mode="online"`: pre-rotates ONLY `A_rot = A @ H_256` and quantizes to INT8, reusing the
            EXACT already-quantized `(xq, xs)` from all 4 fused SYCL kernels with ZERO unrotated
            activation copies (`+471 MB` VRAM, ~0.08 s/step, strength applied at load time).
          - `mode="merge"`: fuses `W_rot_merged = (W_q * ws) + (scale * B) @ (A @ H_256)` directly in
            rotated space on XPU and re-quantizes per-row to INT8 -> **0 ms runtime overhead & 0 MB extra VRAM!**
        """
        assert mode in ("online", "merge")
        t0 = time.perf_counter()
        dev = self.device
        h256 = build_regular_hadamard(256, device=dev, dtype=torch.float32)

        def rot_rows(mat_f32: torch.Tensor) -> torch.Tensor:
            r, k = mat_f32.shape
            return (mat_f32.view(r, k // 256, 256) @ h256).view(r, k)

        def quant_rowwise_i8(mat_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            amax = mat_f32.abs().amax(dim=-1, keepdim=True)
            sc = (amax / 127.0).clamp(min=1e-12)
            q = (mat_f32 / sc).round().clamp(-128.0, 127.0).to(torch.int8).contiguous()
            return q, sc.reshape(-1).contiguous()

        delta_rel_norms: list[float] = []
        with FastPinnedSafetensorsReader(lora_path, staging_bytes=16 * 1024 * 1024, use_pin_memory=True) as sf:
            for i in range(len(self.layers)):
                blk: MOSSImageFusedBlock = self.layers[i]  # type: ignore[assignment]
                lp = f"diffusion_model.layers.{i}.proj"

                def load_ab(name: str) -> tuple[torch.Tensor, torch.Tensor, float]:
                    a = sf.read_to_device(f"{lp}.{name}.lora_down.weight", dev).float()
                    b = sf.read_to_device(f"{lp}.{name}.lora_up.weight", dev).float()
                    ak = f"{lp}.{name}.alpha"
                    alpha = float(sf.read_cpu_small(ak).item()) if ak in sf.tensors else float(a.shape[0])
                    sc = float(strength) * (alpha / float(a.shape[0]))
                    return rot_rows(a), b * sc, sc

                aq_r, bq, _ = load_ab("q")
                ak_r, bk, _ = load_ab("k")
                av_r, bv, _ = load_ab("v")
                ao_r, bo, _ = load_ab("o")
                aug_r, bug, _ = load_ab("ffn_up_gate")
                ad_r, bd, _ = load_ab("ffn_down")

                if mode == "online":
                    aq_qkv, as_qkv = quant_rowwise_i8(torch.cat((aq_r, ak_r, av_r), dim=0))
                    aq_o, as_o = quant_rowwise_i8(ao_r)
                    aq_ug, as_ug = quant_rowwise_i8(aug_r)
                    aq_d, as_d = quant_rowwise_i8(ad_r)
                    blk.set_online_lora(
                        aq_qkv, as_qkv, bq.to(torch.bfloat16), bk.to(torch.bfloat16), bv.to(torch.bfloat16),
                        aq_o, as_o, bo.to(torch.bfloat16).contiguous(),
                        aq_ug, as_ug, bug.to(torch.bfloat16),
                        aq_d, as_d, bd.to(torch.bfloat16).contiguous(),
                    )
                else:
                    blk.clear_online_lora()
                    # In-place rotated-space fusion: W_rot_new = W_q * ws + B @ A_rot -> quant_rowwise_i8!
                    def merge_into(wq: torch.Tensor, ws: torch.Tensor, delta_rot: torch.Tensor, *, is_nn: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
                        base = (wq.t().float() if is_nn else wq.float()) * ws[:, None]
                        if i == 0:
                            delta_rel_norms.append(delta_rot.norm().item() / max(base.norm().item(), 1e-8))
                        base.add_(delta_rot)
                        qn, sn = quant_rowwise_i8(base)
                        if is_nn:
                            qn = self.ext.transpose_2d_i8(qn)
                        return qn, sn

                    dqkv = torch.cat((bq @ aq_r, bk @ ak_r, bv @ av_r), dim=0)
                    blk.w_qkv, blk.ws_qkv = merge_into(blk.w_qkv, blk.ws_qkv, dqkv)
                    blk.w_o, blk.ws_o = merge_into(blk.w_o, blk.ws_o, bo @ ao_r)
                    blk.w_up_gate, blk.ws_up_gate = merge_into(blk.w_up_gate, blk.ws_up_gate, bug @ aug_r)
                    blk.w_down, blk.ws_down = merge_into(blk.w_down, blk.ws_down, bd @ ad_r, is_nn=blk.w_down_is_nn)
                del aq_r, bq, ak_r, bk, av_r, bv, ao_r, bo, aug_r, bug, ad_r, bd

        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        dt = time.perf_counter() - t0
        alloc_gb = torch.xpu.memory_allocated() / (1024 ** 3)
        if verbose:
            rel_s = f" | L0 ||dW||/||W||={[round(x, 4) for x in delta_rel_norms]}" if delta_rel_norms else ""
            print(f"[MOSS-LoRA] Applied ({mode}, strength={strength}) in {dt:.2f}s | XPU={alloc_gb:.2f} GiB{rel_s}", flush=True)
        return {"lora_load_s": dt, "xpu_gib": alloc_gb}

    @torch.no_grad()
    def apply_lokr(
        self,
        lokr_path: str,
        *,
        strength: float = 1.0,
        verbose: bool = True,
    ) -> dict[str, object]:
        """Attach a LyCORIS / KohakuMossTrainer LoKr checkpoint in ConvRot rotated space.

        Can be stacked simultaneously with `apply_lora(..., mode="online")` (e.g., 8-step DMD LoRA
        + 5-minute character/style LoKr!). Supports both ComfyUI (`diffusion_model.layers.{i}.proj.*`)
        and LyCORIS (`lora_unet_layers_{i}_proj_*`) key schemas, including fused `qkv`.
        """
        t0 = time.perf_counter()
        dev = self.device
        regimes: dict[str, int] = {"A": 0, "B": 0, "C": 0}
        loaded_projs = 0

        with FastPinnedSafetensorsReader(lokr_path, staging_bytes=16 * 1024 * 1024, use_pin_memory=True) as sf:
            tkeys = sf.tensors

            def find_prefix(layer_idx: int, proj: str) -> str | None:
                candidates = (
                    f"diffusion_model.layers.{layer_idx}.proj.{proj}",
                    f"layers.{layer_idx}.proj.{proj}",
                    f"lora_unet_layers_{layer_idx}_proj_{proj}",
                    f"lycoris_layers_{layer_idx}_proj_{proj}",
                )
                for p in candidates:
                    if f"{p}.lokr_w1" in tkeys or f"{p}.lokr_w1_a" in tkeys:
                        return p
                return None

            def read_opt(k: str) -> torch.Tensor | None:
                return sf.read_to_device(k, dev) if k in tkeys else None

            for i in range(len(self.layers)):
                blk: MOSSImageFusedBlock = self.layers[i]  # type: ignore[assignment]
                adapters: dict[str, ConvRotOnlineLoKr] = {}
                for proj in ("qkv", "q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                    pref = find_prefix(i, proj)
                    if pref is None:
                        continue
                    ak = f"{pref}.alpha"
                    alpha = float(sf.read_cpu_small(ak).item()) if ak in tkeys else None
                    ad = ConvRotOnlineLoKr.from_lokr_weights(
                        w1=read_opt(f"{pref}.lokr_w1"),
                        w1_a=read_opt(f"{pref}.lokr_w1_a"),
                        w1_b=read_opt(f"{pref}.lokr_w1_b"),
                        w2=read_opt(f"{pref}.lokr_w2"),
                        w2_a=read_opt(f"{pref}.lokr_w2_a"),
                        w2_b=read_opt(f"{pref}.lokr_w2_b"),
                        t2=read_opt(f"{pref}.lokr_t2"),
                        strength=strength,
                        alpha=alpha,
                    )
                    adapters[proj] = ad
                    regimes[ad.regime] += 1
                    loaded_projs += 1
                blk.set_online_lokr(adapters if adapters else None)

        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        dt = time.perf_counter() - t0
        alloc_gb = torch.xpu.memory_allocated() / (1024 ** 3)
        if verbose:
            print(
                f"[MOSS-LoKr] Applied {loaded_projs} projections (strength={strength}, regimes={regimes}) "
                f"in {dt:.2f}s | XPU={alloc_gb:.2f} GiB",
                flush=True,
            )
        return {"lokr_load_s": dt, "xpu_gib": alloc_gb, "loaded_projs": loaded_projs, "regimes": regimes}

    def build_rope(self, height: int, width: int, text_length: int) -> torch.Tensor:
        """Exact MOSS-Image 4-axis RoPE `[1, H*W + text_len, 128]` FP32."""
        dev = self.device
        h, w = torch.meshgrid(
            torch.arange(height, device=dev), torch.arange(width, device=dev), indexing="ij"
        )
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2.0
        image[:, 3] -= (width - 1) / 2.0
        text = torch.zeros(text_length, 4, device=dev, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=dev)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.rope_bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0).contiguous()

    @torch.no_grad()
    def prepare_text_cond(self, text_embeds: torch.Tensor, h_lat: int, w_lat: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Hoisted once-per-image RoPE + 2-layer BF16 text refiner (100% bit-exact!)."""
        ctx = text_embeds.to(device=self.device, dtype=torch.bfloat16)
        text_len = ctx.shape[1]
        rope_fp32 = self.build_rope(h_lat, w_lat, text_len)
        rope_txt_bf16 = rope_fp32[:, h_lat * w_lat :].to(torch.bfloat16)
        txt = self.text_proj(ctx)
        for blk in self.text_blocks:
            txt = blk(txt, rope_txt_bf16)
        return txt.contiguous(), rope_fp32

    @torch.no_grad()
    def compute_time_mods(self, timestep: float) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        """Exact FP64-sinusoid -> BF16 time MLP -> modulation & head vectors."""
        half = self.freq_dim // 2
        freq = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = float(timestep) * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float().unsqueeze(0).to(self.device, torch.bfloat16)
        t = self.time_fc2(F.silu(self.time_fc0(emb))).float().to(torch.bfloat16)
        mod = self.shared_block_modulation(t).view(6, self.dim)
        head = self.video_head_modulation(t).view(2, self.dim)
        sa = (1.0 + mod[1]).contiguous()
        sha = mod[0].contiguous()
        ga = mod[2].contiguous()
        sf = (1.0 + mod[4]).contiguous()
        shf = mod[3].contiguous()
        gf = mod[5].contiguous()
        return (sa, sha, ga, sf, shf, gf), head[0], head[1]

    @torch.no_grad()
    def apply_video_head(
        self,
        x_video: torch.Tensor,
        head_shift: torch.Tensor,
        head_scale: torch.Tensor,
        h_lat: int,
        w_lat: int,
    ) -> torch.Tensor:
        v = _rms_norm_bf16(x_video, self.final_norm_video_w)
        v = v * (1.0 + head_scale[None, None, :]) + head_shift[None, None, :]
        v = self.final_linear_video(v)
        return v.transpose(1, 2).reshape(1, self.latent_channels, h_lat, w_lat).float()

    @torch.no_grad()
    def forward_branch_hidden(
        self,
        video_emb: torch.Tensor,
        text_emb: torch.Tensor,
        rope_fp32: torch.Tensor,
        mods: tuple[torch.Tensor, ...],
        h_lat: int,
        w_lat: int,
        *,
        use_sage: bool = True,
        skip_layers: frozenset[int] = frozenset(),
    ) -> torch.Tensor:
        """Single branch forward returning pre-head video hidden state `[1, H*W, 3072]` BF16."""
        sa, sha, ga, sf, shf, gf = mods
        x = torch.cat((video_emb, text_emb), dim=1)
        for idx, blk in enumerate(self.layers):
            if idx not in skip_layers:
                x = blk(x, rope_fp32, sa, sha, ga, sf, shf, gf, self.ext, use_sage=use_sage)
        return x[:, : h_lat * w_lat].contiguous()

    @torch.no_grad()
    def forward_branch(
        self,
        video_emb: torch.Tensor,
        text_emb: torch.Tensor,
        rope_fp32: torch.Tensor,
        mods: tuple[torch.Tensor, ...],
        head_shift: torch.Tensor,
        head_scale: torch.Tensor,
        h_lat: int,
        w_lat: int,
        *,
        use_sage: bool = True,
        skip_layers: frozenset[int] = frozenset(),
    ) -> torch.Tensor:
        """Single branch forward returning FP32 velocity `[1, 128, h_lat, w_lat]`."""
        x_vid = self.forward_branch_hidden(
            video_emb, text_emb, rope_fp32, mods, h_lat, w_lat,
            use_sage=use_sage, skip_layers=skip_layers,
        )
        return self.apply_video_head(x_vid, head_shift, head_scale, h_lat, w_lat)

    @torch.no_grad()
    def generate_latents(
        self,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor | None,
        cfg: MOSSGenConfig,
        *,
        step_callback: Callable[[int, int, float, torch.Tensor], None] | None = None,
        verbose: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run full Flow-Matching Euler denoising and return `(latents_fp32, stats)`."""
        assert cfg.height % 16 == 0 and cfg.width % 16 == 0
        h_lat, w_lat = cfg.height // 16, cfg.width // 16
        dev = self.device

        # Exact CPU FP32 Gaussian noise for 100% cross-device reproducibility
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        latents = torch.randn((1, self.latent_channels, h_lat, w_lat), generator=gen, dtype=torch.float32).to(dev)

        scheduler = MOSSImageScheduler(shift=cfg.shift)
        timesteps, sigmas = scheduler.build_schedule(cfg.steps)
        num_steps = len(timesteps)

        t_prep0 = time.perf_counter()
        text_pos, rope_pos = self.prepare_text_cond(pos_embeds, h_lat, w_lat)
        do_cfg = cfg.guidance_scale != 1.0 and neg_embeds is not None
        if do_cfg:
            text_neg, rope_neg = self.prepare_text_cond(neg_embeds, h_lat, w_lat)
        else:
            text_neg, rope_neg = None, None
        skip_neg = frozenset(cfg.uncond_skip_layers)
        torch.xpu.synchronize()
        t_prep = time.perf_counter() - t_prep0

        t_denoise0 = time.perf_counter()
        v_uncond_prev: torch.Tensor | None = None
        v_uncond_prev2: torch.Tensor | None = None
        v_cond_prev: torch.Tensor | None = None
        v_cond_prev2: torch.Tensor | None = None
        cond_evals = 0
        uncond_evals = 0

        use_spectrum = cfg.spectrum_max_consec > 0
        spec_cond = _ChebyshevFeatureForecaster(
            cfg.spectrum_degree, cfg.spectrum_ridge, cfg.spectrum_history, cfg.spectrum_blend
        ) if use_spectrum else None
        spec_uncond = _ChebyshevFeatureForecaster(
            cfg.spectrum_degree, cfg.spectrum_ridge, cfg.spectrum_history, cfg.spectrum_blend
        ) if (use_spectrum and do_cfg) else None
        consec_forecasted = 0

        for step_idx, t_val in enumerate(timesteps):
            frac = step_idx / num_steps
            coord = 2.0 * step_idx / max(num_steps - 1, 1) - 1.0
            sigma_curr = sigmas[step_idx]
            sigma_next = sigmas[step_idx + 1]
            dt = sigma_next - sigma_curr

            mods, head_shift, head_scale = self.compute_time_mods(t_val)
            # Determine if Spectrum forecasts this step (after warmup, before tail, <= max_consec!)
            in_spectrum_window = (
                use_spectrum
                and step_idx >= cfg.spectrum_warmup
                and step_idx < num_steps - cfg.spectrum_tail
                and spec_cond is not None and spec_cond.ready()
                and consec_forecasted < cfg.spectrum_max_consec
            )

            if in_spectrum_window:
                assert spec_cond is not None
                x_vid_c = spec_cond.predict(coord)
                v_cond = self.apply_video_head(x_vid_c, head_shift, head_scale, h_lat, w_lat)
                if do_cfg and frac < cfg.cfg_stop_ratio and spec_uncond is not None and spec_uncond.ready():
                    x_vid_u = spec_uncond.predict(coord)
                    v_uncond = self.apply_video_head(x_vid_u, head_shift, head_scale, h_lat, w_lat)
                    v_pred = v_uncond + cfg.guidance_scale * (v_cond - v_uncond)
                else:
                    v_pred = v_cond
                consec_forecasted += 1
            else:
                consec_forecasted = 0
                # Compute video_embedder ONCE and reuse for both cond and uncond!
                video_emb = self.video_embedder(
                    latents.flatten(2).transpose(1, 2).to(torch.bfloat16).contiguous()
                )

                # Optional simple Taylor forecast (when Spectrum is off)
                can_forecast_cond = (
                    not use_spectrum
                    and cfg.cond_forecast_stride > 1
                    and v_cond_prev is not None
                    and v_cond_prev2 is not None
                    and cfg.forecast_start_ratio <= frac < cfg.forecast_stop_ratio
                    and (step_idx % cfg.cond_forecast_stride != 0)
                )
                if can_forecast_cond:
                    v_cond = 2.0 * v_cond_prev - v_cond_prev2
                else:
                    x_vid_c = self.forward_branch_hidden(
                        video_emb, text_pos, rope_pos, mods, h_lat, w_lat, use_sage=cfg.use_sage,
                    )
                    if spec_cond is not None:
                        spec_cond.update(coord, x_vid_c)
                    v_cond = self.apply_video_head(x_vid_c, head_shift, head_scale, h_lat, w_lat)
                    cond_evals += 1
                    v_cond_prev2 = v_cond_prev
                    v_cond_prev = v_cond

                if do_cfg and frac < cfg.cfg_stop_ratio:
                    can_reuse_uncond = (
                        not use_spectrum
                        and cfg.uncond_reuse_stride > 1
                        and step_idx >= cfg.uncond_warmup_steps
                        and v_uncond_prev is not None
                        and ((step_idx - cfg.uncond_warmup_steps) % cfg.uncond_reuse_stride != 0)
                    )
                    if can_reuse_uncond:
                        v_uncond = (1.5 * v_uncond_prev - 0.5 * v_uncond_prev2) if v_uncond_prev2 is not None else v_uncond_prev
                    else:
                        assert text_neg is not None and rope_neg is not None
                        x_vid_u = self.forward_branch_hidden(
                            video_emb, text_neg, rope_neg, mods, h_lat, w_lat,
                            use_sage=cfg.use_sage, skip_layers=skip_neg,
                        )
                        if spec_uncond is not None:
                            spec_uncond.update(coord, x_vid_u)
                        v_uncond = self.apply_video_head(x_vid_u, head_shift, head_scale, h_lat, w_lat)
                        uncond_evals += 1
                        v_uncond_prev2 = v_uncond_prev
                        v_uncond_prev = v_uncond
                    v_pred = v_uncond + cfg.guidance_scale * (v_cond - v_uncond)
                else:
                    v_pred = v_cond

            # Instant Flow-Matching x_0 prediction before Euler update (for live streaming preview!)
            if step_callback is not None:
                z0_hat = latents - sigma_curr * v_pred
                step_callback(step_idx, num_steps, sigma_curr, z0_hat)

            latents = latents + dt * v_pred

            if verbose and (step_idx == 0 or (step_idx + 1) % 5 == 0 or step_idx + 1 == num_steps):
                torch.xpu.synchronize()
                elapsed = time.perf_counter() - t_denoise0
                sps = elapsed / (step_idx + 1)
                print(
                    f"  [Step {step_idx + 1:2d}/{num_steps}] t={t_val:6.1f} | elapsed={elapsed:5.1f}s ({sps:.2f} s/step) | evals(c={cond_evals},u={uncond_evals})",
                    flush=True,
                )

        torch.xpu.synchronize()
        t_denoise = time.perf_counter() - t_denoise0
        stats = {
            "prep_s": t_prep,
            "denoise_s": t_denoise,
            "steps": float(num_steps),
            "s_per_step": t_denoise / num_steps,
            "cond_evals": float(cond_evals),
            "uncond_evals": float(uncond_evals),
        }
        return latents, stats
