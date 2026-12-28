"""Standalone End-to-End MOSS-Image 5B INT8 ConvRot Text-to-Image CLI on Intel Arc XPU.

Powered by `xpu-fast-ops` (native SYCL 2020 + Intel oneDNN + Triton-XPU SageAttention):
  - Streaming Qwen3.5-9B INT8 ConvRot text encoder (~0.3 GiB peak XPU, optional subprocess RAM isolation)
  - 42/42 full-resident MOSS-Image 5B DiT (~5.08 GiB XPU) with zero-copy `rht256_bhm_quant`
  - ConvRot-Space Zero-Copy Online LoRA (`--lora`, preserves ultra-small 8-step DMD deltas)
  - Spectrum Chebyshev Spectral Feature Forecasting (`--spectrum-consec`)
  - 16.7x faster `channels_last` BF16 FLUX.2 small VAE (`~0.56 s` @ 1024^2, 48.05 dB PSNR vs FP32)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = str(_REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from xpu_fast_ops import query_host_memory
from xpu_fast_ops.moss import (
    Flux2SmallVAEDecoder,
    MOSSGenConfig,
    MOSSImageDiT,
    Qwen35ConvRotTextEncoder,
)


def _default_cache_dir() -> Path:
    env = os.environ.get("MOSS_CACHE_DIR")
    if env:
        return Path(env)
    if Path(r"D:\moss-image-cache").is_dir():
        return Path(r"D:\moss-image-cache")
    return _REPO_ROOT / ".cache" / "moss"


def _save_png(rgb01: torch.Tensor, path: Path) -> None:
    arr = (rgb01[0].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def main() -> None:
    cache_root = _default_cache_dir()
    models_root = cache_root / "models"

    ap = argparse.ArgumentParser(description="MOSS-Image 5B Native Intel XPU Text-to-Image CLI")
    ap.add_argument("--prompt", type=str, required=True, help="Text prompt (supports dense CN/EN text & JSON layouts)")
    ap.add_argument("--negative", type=str, default="", help="Negative prompt (empty string is cached permanently)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=25, help="25 (base) or 6-8 (with 8-step DMD --lora and --cfg 1.0)")
    ap.add_argument("--cfg", type=float, default=3.0, help="3.0 (base) or 1.0 (distilled LoRA)")
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", type=str, default="", help="Optional Kohya LoRA safetensors path (ConvRot online mode)")
    ap.add_argument("--lora-strength", type=float, default=0.7)
    ap.add_argument("--lokr", type=str, default="", help="Optional LyCORIS/KohakuMossTrainer LoKr safetensors path (stacks with --lora)")
    ap.add_argument("--lokr-strength", type=float, default=1.0)
    ap.add_argument("--no-sage", action="store_true", help="Use exact BF16 SDPA instead of Triton-XPU SageV7")
    ap.add_argument("--spectrum-consec", type=int, default=0, help="Spectrum Chebyshev forecast horizon (0=off, 1=~1.8x)")
    ap.add_argument("--cfg-stop", type=float, default=1.0, help="Stop negative CFG after fraction (e.g. 0.88)")
    ap.add_argument("--vae-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--dit", type=str, default=str(models_root / "diffusion_models" / "moss_image_sft_int8_convrot.safetensors"))
    ap.add_argument("--te", type=str, default=str(models_root / "text_encoders" / "qwen3.5_9b_int8_convrot.safetensors"))
    ap.add_argument("--tokenizer", type=str, default=str(models_root / "qwen3.5_tokenizer" / "tokenizer.json"))
    ap.add_argument("--vae", type=str, default=str(models_root / "vae" / "flux2-vae_small.safetensors"))
    ap.add_argument("--out", type=str, default=str(cache_root / "outputs" / "moss_out.png"))
    args = ap.parse_args()

    print(f"=== xpu-fast-ops · MOSS-Image 5B ({torch.xpu.get_device_name(0)}) ===", flush=True)
    print(f"Host: {query_host_memory().summary()}", flush=True)

    # 1. Streaming Qwen3.5-9B Text Encoding
    te = Qwen35ConvRotTextEncoder(args.te, args.tokenizer, device="xpu", cache_dir=str(cache_root / "embed_cache"))
    if args.cfg != 1.0:
        pos_emb, neg_emb = te.encode_prompts([args.prompt, args.negative], verbose=True)
    else:
        (pos_emb,) = te.encode_prompts([args.prompt], verbose=True)
        neg_emb = None
    del te
    gc.collect()
    torch.xpu.empty_cache()

    # 2. Load 42/42 Full-Resident MOSS-Image DiT + optional ConvRot-Space Online LoRA
    dit = MOSSImageDiT.from_safetensors(args.dit, device="xpu", verbose=True)
    if args.lora:
        dit.apply_lora(args.lora, strength=args.lora_strength, mode="online", verbose=True)
    if args.lokr:
        dit.apply_lokr(args.lokr, strength=args.lokr_strength, verbose=True)
    vae_dt = torch.bfloat16 if args.vae_dtype == "bf16" else torch.float32
    vae = Flux2SmallVAEDecoder.from_safetensors(args.vae, device="xpu", dtype=vae_dt)

    cfg = MOSSGenConfig(
        height=args.height,
        width=args.width,
        steps=args.steps,
        guidance_scale=args.cfg,
        shift=args.shift,
        seed=args.seed,
        use_sage=not args.no_sage,
        spectrum_max_consec=args.spectrum_consec,
        cfg_stop_ratio=args.cfg_stop,
    )
    latents, stats = dit.generate_latents(pos_emb, neg_emb, cfg, verbose=True)
    tv0 = time.perf_counter()
    rgb = vae.decode(latents)
    torch.xpu.synchronize()
    vae_ms = (time.perf_counter() - tv0) * 1000.0

    out_path = Path(args.out)
    _save_png(rgb, out_path)
    print(
        f"[DONE] denoise={stats['denoise_s']:.2f}s ({stats['s_per_step']:.2f} s/step) | "
        f"VAE({args.vae_dtype})={vae_ms:.0f} ms | TOTAL={stats['denoise_s'] + vae_ms/1000:.2f}s | saved={out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
