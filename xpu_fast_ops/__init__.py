"""xpu-fast-ops: Native SYCL 2020 + Intel oneDNN + Triton-XPU Fast Operators for Intel Arc XPU (Xe3 / Xe2).

General Intel Arc XPU acceleration backend for ComfyUI / comfy-kitchen (INT8 / ConvRot,
Triton-XPU Per-Block INT8 SageAttention, bit-exact NHWC BF16 VAE, and 32 GB UMA DiT inference).
Re-exports all symbols from the backward-compatible `krea2_intel_xpu` package.
"""

from krea2_intel_xpu import *  # noqa: F401, F403
from krea2_intel_xpu import __all__ as _base_all  # noqa: F401
from xpu_fast_ops.convrot_lora import ConvRotOnlineLoRA, rotate_convrot_rows, quantize_rowwise_int8

__all__ = list(_base_all) + ["ConvRotOnlineLoRA", "rotate_convrot_rows", "quantize_rowwise_int8"]
