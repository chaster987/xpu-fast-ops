"""Load a Windows binary left in place by a pre-src checkout.

Python prefers a native extension beside this file. Only probe the old
filenames in this checkout, without adding stale Python modules to sys.path.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def _find_binary() -> Path:
	src = Path(__file__).resolve().parents[1]
	if sys.platform == "win32" and src.name == "src" and (src.parent / "pyproject.toml").is_file():
		for package in ("xpu_fast_ops", "krea2_intel_xpu"):
			binary = src.parent / package / "_krea2_xpu_sycl.pyd"
			if binary.is_file():
				return binary
	raise ModuleNotFoundError(f"No module named {__name__!r}", name=__name__)


_spec = spec_from_file_location(__name__, _find_binary())
_module = module_from_spec(_spec)
_spec.loader.exec_module(_module)
sys.modules[__name__] = _module
