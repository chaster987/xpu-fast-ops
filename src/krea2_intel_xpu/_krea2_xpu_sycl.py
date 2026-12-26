"""Forward the legacy import without loading optional dependencies at startup."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("xpu_fast_ops._krea2_xpu_sycl")
