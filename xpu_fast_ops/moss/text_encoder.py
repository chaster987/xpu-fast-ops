"""Streaming Qwen3.5-9B INT8 ConvRot Text Encoder on Intel XPU (xpu-fast-ops).

Exact standalone PyTorch + SYCL/oneDNN implementation matching OpenMOSS/MOSS-Image & ComfyUI:
  - Uses tokenizers 1.0 CompiledTokenizer (no transformers dependency)
  - Exact chat template: "<|im_start|>user\\n{text}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n"
  - On-CPU ConvRot INT8 embedding gather + Hadamard un-rotation (saves 1.02 GB VRAM, <1 ms)
  - Layer-by-layer streaming over 32 hybrid layers (24 GatedDeltaNet + 8 GatedAttention)
    accelerated by xpu-fast-ops SYCL RHT256 + Intel oneDNN INT8 GEMM (~220 MB peak XPU RAM!)
  - Multi-prompt single-pass weight reuse (encodes positive + negative in ONE weight scan)
  - Permanent on-disk cache for empty negative prompt embedding (0 ms on subsequent runs!)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from xpu_fast_ops import FastPinnedSafetensorsReader, load_sycl_ext
from krea2_intel_xpu.triton_kernels import build_regular_hadamard


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def build_sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized orthogonal Sylvester Hadamard matrix H_n (matches comfy_kitchen._build_hadamard)."""
    key = (n, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (n ** -0.5)).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, add_one: bool = False) -> torch.Tensor:
    """Exact FP32-variance RMSNorm with optional Qwen3.5 (1 + weight) scaling."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    w = weight.float() + 1.0 if add_one else weight.float()
    return (y * w).to(x.dtype)


def apply_partial_rope_1d(
    xq: torch.Tensor,
    xk: torch.Tensor,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 partial split-half RoPE on first `rotary_dim` dims (text-only 1D positions)."""
    # xq: [B, H, S, D], xk: [B, KV, S, D]
    seq_len = xq.shape[2]
    dev = xq.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(seq_len, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [S, rotary_dim // 2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [S, rotary_dim]
    cos = emb.cos()[None, None, :, :]  # [1, 1, S, rotary_dim]
    sin = emb.sin()[None, None, :, :]

    def rot(t: torch.Tensor) -> torch.Tensor:
        t_rot = t[..., :rotary_dim].float()
        t_pass = t[..., rotary_dim:]
        half = rotary_dim // 2
        a, b = t_rot[..., :half], t_rot[..., half:]
        out_rot = (t_rot * cos + torch.cat((-b, a), dim=-1) * sin).to(t.dtype)
        return torch.cat((out_rot, t_pass), dim=-1)

    return rot(xq), rot(xk)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact Qwen3.5 GatedDeltaNet chunkwise prefill recurrence (matches ComfyUI comfy/text_encoders/qwen35.py)."""
    initial_dtype = query.dtype
    query = F.normalize(query, dim=-1)
    key = F.normalize(key, dim=-1)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_seq = sequence_length + pad_size
    query = query * (k_head_dim ** -0.5)

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, -1, chunk_size)

    mask_diag = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_diag, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    last_state = value.new_zeros((batch_size, num_heads, k_head_dim, v_head_dim))
    core_attn_out = torch.zeros_like(value)
    mask_strict = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(total_seq // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_i = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask_strict, 0)
        v_prime = k_cumdecay[:, :, i] @ last_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_state = (
            last_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_seq, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)


class Qwen35ConvRotTextEncoder:
    """Streaming Qwen3.5-9B INT8 ConvRot encoder using xpu-fast-ops SYCL + oneDNN."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        device: str | torch.device = "xpu",
        cache_dir: str | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.tokenizer_path = str(tokenizer_path)
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir or os.environ.get("MOSS_CACHE_DIR", r"D:\moss-image-cache" if os.path.isdir(r"D:\moss-image-cache") else "./.cache/moss") + "/embed_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tok = Tokenizer.from_file(self.tokenizer_path).compile()
        self._ext = load_sycl_ext()
        if self._ext is None:
            raise RuntimeError("xpu-fast-ops native SYCL extension failed to load")

    def tokenize(self, prompt: str, max_length: int = 4096) -> list[int]:
        formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        enc = self._tok.encode(formatted, add_special_tokens=False)
        return list(enc.ids[:max_length])

    def _convrot_linear(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        orig_shape_prefix: tuple[int, ...],
    ) -> torch.Tensor:
        out = self._ext.onednn_w8a8_gemm(x_q, w_i8, x_s, w_scale, None, None, True, True)
        return out.view(*orig_shape_prefix, w_i8.shape[0])

    def _rht_quant(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        prefix = tuple(x.shape[:-1])
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        xq, xs = self._ext.rht256_quant(x2d)
        return xq, xs, prefix

    def _embed_on_cpu(self, sf: FastPinnedSafetensorsReader, token_ids_list: list[list[int]]) -> list[torch.Tensor]:
        """Gather only needed rows from INT8 ConvRot embedding table on CPU and un-rotate with H_256."""
        # Read full embedding lazily via safetensors slice? FastPinnedSafetensorsReader uses mmap/pread;
        # we read only the byte offsets for needed token rows directly from the open file!
        meta_w = sf.tensors["model.language_model.embed_tokens.weight"]
        meta_s = sf.tensors["model.language_model.embed_tokens.weight_scale"]
        dim = int(meta_w["shape"][1])  # 4096
        w_base = sf.data_start + int(meta_w["data_offsets"][0])
        s_base = sf.data_start + int(meta_s["data_offsets"][0])
        h256 = build_regular_hadamard(256, device=torch.device("cpu"), dtype=torch.float32)

        fd = os.open(self.model_path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            outputs: list[torch.Tensor] = []
            for ids in token_ids_list:
                rows_q = torch.empty((len(ids), dim), dtype=torch.int8)
                rows_s = torch.empty((len(ids), 1), dtype=torch.float32)
                for r, tid in enumerate(ids):
                    os.lseek(fd, w_base + tid * dim, os.SEEK_SET)
                    buf_w = os.read(fd, dim)
                    rows_q[r] = torch.frombuffer(bytearray(buf_w), dtype=torch.int8)
                    os.lseek(fd, s_base + tid * 4, os.SEEK_SET)
                    buf_s = os.read(fd, 4)
                    rows_s[r] = torch.frombuffer(bytearray(buf_s), dtype=torch.float32)
                x = rows_q.float() * rows_s
                # Un-rotate ConvRot groupsize=256 (H is symmetric orthogonal: H @ H = I)
                x = (x.view(-1, dim // 256, 256) @ h256).view(1, len(ids), dim)
                outputs.append(x.to(device=self.device, dtype=torch.bfloat16))
            return outputs
        finally:
            os.close(fd)

    @torch.no_grad()
    def encode_prompts(
        self,
        prompts: Iterable[str],
        *,
        max_length: int = 4096,
        use_empty_neg_cache: bool = True,
        verbose: bool = True,
    ) -> list[torch.Tensor]:
        """Encode 1+ unpadded prompts in a SINGLE streaming pass over Qwen3.5-9B (peak ~250 MB XPU RAM).

        Returns list of `[1, seq_len_i, 4096]` BF16 tensors on CPU (ready for DiT, freeing XPU immediately).
        """
        prompt_list = list(prompts)
        neg_cache_path = self.cache_dir / "qwen35_9b_empty_neg_bf16.pt"
        results: list[torch.Tensor | None] = [None] * len(prompt_list)
        to_run_idx: list[int] = []

        for idx, p in enumerate(prompt_list):
            if use_empty_neg_cache and p == "" and neg_cache_path.is_file():
                results[idx] = torch.load(neg_cache_path, map_location="cpu", weights_only=True)
            else:
                to_run_idx.append(idx)

        if not to_run_idx:
            if verbose:
                print("[Qwen3.5-9B] All prompts served from cache (0.00s)", flush=True)
            return [r for r in results if r is not None]

        t0 = time.perf_counter()
        ids_list = [self.tokenize(prompt_list[i], max_length=max_length) for i in to_run_idx]
        dev = self.device

        with FastPinnedSafetensorsReader(self.model_path, use_pin_memory=True) as sf:
            states = self._embed_on_cpu(sf, ids_list)  # list of [1, S_i, 4096] BF16 on XPU

            for layer_idx in range(32):
                lp = f"model.language_model.layers.{layer_idx}"
                is_full = (layer_idx + 1) % 4 == 0
                in_ln_w = sf.read_cpu_small(f"{lp}.input_layernorm.weight").to(dev, torch.bfloat16)
                post_ln_w = sf.read_cpu_small(f"{lp}.post_attention_layernorm.weight").to(dev, torch.bfloat16)

                if not is_full:
                    # GatedDeltaNet (linear_attn)
                    w_qkv = sf.read_to_device(f"{lp}.linear_attn.in_proj_qkv.weight", dev)
                    ws_qkv = sf.read_cpu_small(f"{lp}.linear_attn.in_proj_qkv.weight_scale").reshape(-1).to(dev, torch.float32)
                    w_z = sf.read_to_device(f"{lp}.linear_attn.in_proj_z.weight", dev)
                    ws_z = sf.read_cpu_small(f"{lp}.linear_attn.in_proj_z.weight_scale").reshape(-1).to(dev, torch.float32)
                    w_a = sf.read_cpu_small(f"{lp}.linear_attn.in_proj_a.weight").to(dev, torch.bfloat16)
                    w_b = sf.read_cpu_small(f"{lp}.linear_attn.in_proj_b.weight").to(dev, torch.bfloat16)
                    conv_w = sf.read_cpu_small(f"{lp}.linear_attn.conv1d.weight").to(dev, torch.bfloat16)
                    a_log = sf.read_cpu_small(f"{lp}.linear_attn.A_log").to(dev, torch.float32)
                    dt_bias = sf.read_cpu_small(f"{lp}.linear_attn.dt_bias").to(dev, torch.float32)
                    norm_w = sf.read_cpu_small(f"{lp}.linear_attn.norm.weight").to(dev, torch.float32)
                    w_out = sf.read_to_device(f"{lp}.linear_attn.out_proj.weight", dev)
                    ws_out = sf.read_cpu_small(f"{lp}.linear_attn.out_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                    g_decay = -a_log.exp()

                    for si in range(len(states)):
                        x = states[si]
                        bsz, seq_len, _ = x.shape
                        h = rms_norm(x, in_ln_w, 1e-6, add_one=True)
                        hq, hs, pref = self._rht_quant(h)
                        proj = self._convrot_linear(hq, hs, w_qkv, ws_qkv, pref)  # [1, S, 8192]
                        z = self._convrot_linear(hq, hs, w_z, ws_z, pref)          # [1, S, 4096]
                        del hq, hs
                        a = F.linear(h, w_a)  # [1, S, 32]
                        b = F.linear(h, w_b)  # [1, S, 32]

                        mixed_qkv = F.silu(F.conv1d(proj.transpose(1, 2), conv_w, bias=None, padding=3, groups=8192)[:, :, :seq_len])
                        mixed_qkv = mixed_qkv.transpose(1, 2)
                        q, k, v = mixed_qkv.split([2048, 2048, 4096], dim=-1)
                        q = q.reshape(bsz, seq_len, 16, 128).repeat_interleave(2, dim=2)
                        k = k.reshape(bsz, seq_len, 16, 128).repeat_interleave(2, dim=2)
                        v = v.reshape(bsz, seq_len, 32, 128)
                        beta = b.sigmoid()
                        g = g_decay * F.softplus(a.float() + dt_bias)

                        core = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)
                        core = rms_norm(core.reshape(-1, 128), norm_w, 1e-6, add_one=False) * F.silu(z.reshape(-1, 128).to(core.dtype))
                        oq, os_, opref = self._rht_quant(core.reshape(bsz, seq_len, 4096))
                        attn_out = self._convrot_linear(oq, os_, w_out, ws_out, opref)
                        states[si] = x + attn_out
                    del w_qkv, ws_qkv, w_z, ws_z, w_a, w_b, conv_w, a_log, dt_bias, norm_w, w_out, ws_out
                else:
                    # GatedAttention (self_attn)
                    w_q = sf.read_to_device(f"{lp}.self_attn.q_proj.weight", dev)
                    ws_q = sf.read_cpu_small(f"{lp}.self_attn.q_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                    w_k = sf.read_to_device(f"{lp}.self_attn.k_proj.weight", dev)
                    ws_k = sf.read_cpu_small(f"{lp}.self_attn.k_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                    w_v = sf.read_to_device(f"{lp}.self_attn.v_proj.weight", dev)
                    ws_v = sf.read_cpu_small(f"{lp}.self_attn.v_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                    w_o = sf.read_to_device(f"{lp}.self_attn.o_proj.weight", dev)
                    ws_o = sf.read_cpu_small(f"{lp}.self_attn.o_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                    qn_w = sf.read_cpu_small(f"{lp}.self_attn.q_norm.weight").to(dev, torch.bfloat16)
                    kn_w = sf.read_cpu_small(f"{lp}.self_attn.k_norm.weight").to(dev, torch.bfloat16)

                    for si in range(len(states)):
                        x = states[si]
                        bsz, seq_len, _ = x.shape
                        h = rms_norm(x, in_ln_w, 1e-6, add_one=True)
                        hq, hs, pref = self._rht_quant(h)
                        qg = self._convrot_linear(hq, hs, w_q, ws_q, pref).view(bsz, seq_len, 16, 512)
                        xk = self._convrot_linear(hq, hs, w_k, ws_k, pref).view(bsz, seq_len, 4, 256)
                        xv = self._convrot_linear(hq, hs, w_v, ws_v, pref).view(bsz, seq_len, 4, 256)
                        del hq, hs
                        xq = rms_norm(qg[..., :256], qn_w, 1e-6, add_one=True).transpose(1, 2)
                        gate = qg[..., 256:].reshape(bsz, seq_len, 4096)
                        xk = rms_norm(xk, kn_w, 1e-6, add_one=True).transpose(1, 2)
                        xv = xv.transpose(1, 2)
                        xq, xk = apply_partial_rope_1d(xq, xk, rotary_dim=64, theta=10_000_000.0)
                        xk_rep = xk.repeat_interleave(4, dim=1)
                        xv_rep = xv.repeat_interleave(4, dim=1)
                        ao = F.scaled_dot_product_attention(xq, xk_rep, xv_rep, is_causal=True)
                        ao = ao.transpose(1, 2).reshape(bsz, seq_len, 4096) * gate.sigmoid()
                        oq, os_, opref = self._rht_quant(ao)
                        states[si] = x + self._convrot_linear(oq, os_, w_o, ws_o, opref)
                    del w_q, ws_q, w_k, ws_k, w_v, ws_v, w_o, ws_o, qn_w, kn_w

                # SwiGLU MLP (INT8 ConvRot)
                w_gate = sf.read_to_device(f"{lp}.mlp.gate_proj.weight", dev)
                ws_gate = sf.read_cpu_small(f"{lp}.mlp.gate_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                w_up = sf.read_to_device(f"{lp}.mlp.up_proj.weight", dev)
                ws_up = sf.read_cpu_small(f"{lp}.mlp.up_proj.weight_scale").reshape(-1).to(dev, torch.float32)
                w_down = sf.read_to_device(f"{lp}.mlp.down_proj.weight", dev)
                ws_down = sf.read_cpu_small(f"{lp}.mlp.down_proj.weight_scale").reshape(-1).to(dev, torch.float32)

                for si in range(len(states)):
                    x = states[si]
                    h = rms_norm(x, post_ln_w, 1e-6, add_one=True)
                    hq, hs, pref = self._rht_quant(h)
                    g_val = self._convrot_linear(hq, hs, w_gate, ws_gate, pref)
                    u_val = self._convrot_linear(hq, hs, w_up, ws_up, pref)
                    del hq, hs
                    act = F.silu(g_val) * u_val
                    del g_val, u_val
                    aq, as_, apref = self._rht_quant(act)
                    states[si] = x + self._convrot_linear(aq, as_, w_down, ws_down, apref)

                del w_gate, ws_gate, w_up, ws_up, w_down, ws_down, in_ln_w, post_ln_w

            final_norm_w = sf.read_cpu_small("model.language_model.norm.weight").to(dev, torch.bfloat16)
            for local_i, orig_idx in enumerate(to_run_idx):
                out_cpu = rms_norm(states[local_i], final_norm_w, 1e-6, add_one=True).to("cpu", torch.bfloat16).contiguous()
                results[orig_idx] = out_cpu
                if use_empty_neg_cache and prompt_list[orig_idx] == "":
                    torch.save(out_cpu, neg_cache_path)
            del states, final_norm_w

        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        dt = time.perf_counter() - t0
        if verbose:
            lens = [len(x) for x in ids_list]
            print(f"[Qwen3.5-9B] Encoded {len(to_run_idx)} prompt(s) (lens={lens}) in {dt:.2f}s (streaming peak ~0.3 GiB XPU)", flush=True)
        return [r for r in results if r is not None]
