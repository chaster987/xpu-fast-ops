"""ComfyUI custom_nodes entry point for xpu-fast-ops on Intel XPU.

Drop this folder into `ComfyUI/custom_nodes/xpu-fast-ops` to automatically unlock:
- `comfy.model_management.supports_int8_compute()` on Intel Arc XPU
- `comfy_kitchen.tensor.int8.TensorWiseINT8Layout.supports_fast_matmul()` on Intel Arc XPU
- Fused Triton-XPU Kronecker-16x16 ConvRot RHT + cached weight transpose + XMX `torch._int_mm`
  + fused INT32 rescale/bias/residual epilogue.
"""

from __future__ import annotations

import logging
import os
import sys

# ComfyUI 0.50 loads custom nodes via importlib.util.spec_from_file_location without
# adding the plugin directory to sys.path; ensure `xpu_fast_ops.*` resolves cleanly.
_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_PLUGIN_DIR, "src")
if _SRC_DIR not in sys.path:
	sys.path.insert(0, _SRC_DIR)

from xpu_fast_ops.comfy_bridge import (
	get_xpu_bridge_config,
	is_xpu_available,
	patch_comfyui_xpu_int8,
	register_comfy_kitchen_backend,
	unregister_comfy_kitchen_backend,
)

logger = logging.getLogger("xpu_fast_ops")

_PATCH_STATUS = patch_comfyui_xpu_int8()
if _PATCH_STATUS.get("kitchen_registry") or _PATCH_STATUS.get("model_management") or _PATCH_STATUS.get("int8_layout"):
	logger.info(
		"[xpu-fast-ops] Active for Intel XPU (xpu_available=%s, sycl_ext=%s): %s",
		is_xpu_available(),
		get_xpu_bridge_config()["sycl_ext_available"],
		_PATCH_STATUS,
	)

NODE_CLASS_MAPPINGS: dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}

__all__ = [
	"NODE_CLASS_MAPPINGS",
	"NODE_DISPLAY_NAME_MAPPINGS",
	"get_xpu_bridge_config",
	"patch_comfyui_xpu_int8",
	"register_comfy_kitchen_backend",
	"unregister_comfy_kitchen_backend",
]
