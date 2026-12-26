"""Compatibility imports for applications using the former package name."""

from importlib import import_module as _import_module
import sys as _sys

from xpu_fast_ops import *  # noqa: F401,F403
from xpu_fast_ops import __all__ as __all__

# Reuse module objects so patches, caches and kernel registrations are unique.
# The optional text encoder and native extension have lazy forwarding modules.
for _name in (
	"comfy_bridge", "krea2_model", "loader", "modules", "reference", "roofline",
	"runtime", "sage_attn_xpu", "sycl_ext", "triton_kernels", "vae_fast",
):
	_module = _import_module(f"xpu_fast_ops.{_name}")
	_sys.modules[f"{__name__}.{_name}"] = globals()[_name] = _module
