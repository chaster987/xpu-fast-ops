"""Runtime options shared by the plugin, kernels and native loader."""

import os


def get_config(name: str, default: str = "") -> str:
	"""Read the new option first and honor legacy settings on every call."""
	return os.environ.get("XPU_FAST_OPS_" + name, os.environ.get("KREA2_XPU_" + name, default))
