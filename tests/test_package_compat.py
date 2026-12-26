"""Migration contracts for the ComfyUI plugin, Python packages and environment."""
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest


def test_legacy_imports_share_canonical_modules():
	import krea2_intel_xpu as old
	import xpu_fast_ops as current

	assert current.Krea2UMAEngine.__module__ == "xpu_fast_ops.loader"
	assert all(getattr(old, key) is getattr(current, key) for key in current.__all__)
	for name in (
		"comfy_bridge", "krea2_model", "loader", "modules", "reference", "roofline",
		"runtime", "sage_attn_xpu", "sycl_ext", "triton_kernels", "vae_fast",
	):
		module = importlib.import_module(f"xpu_fast_ops.{name}")
		assert importlib.import_module(f"krea2_intel_xpu.{name}") is module
		assert getattr(old, name) is module


def test_legacy_optional_text_encoder():
	pytest.importorskip("tokenizers")
	pytest.importorskip("safetensors")
	from krea2_intel_xpu import text_encoder
	assert text_encoder is importlib.import_module("xpu_fast_ops.text_encoder")


def test_config_precedence_and_runtime_updates(monkeypatch):
	from xpu_fast_ops import get_xpu_bridge_config
	from xpu_fast_ops.sycl_ext import load_sycl_ext

	for key, legacy, new in (
		("ENABLE", "1", "0"), ("SCOPE", "krea2", "all"),
		("BACKEND", "auto", "triton"), ("PATCH_COMFY_CORE", "0", "1"),
		("SAGE_ATTN", "1", "0"),
	):
		monkeypatch.setenv("KREA2_XPU_" + key, legacy)
		monkeypatch.setenv("XPU_FAST_OPS_" + key, new)
	config = get_xpu_bridge_config()
	assert not config["enabled"] and config["scope"] == "all"
	assert config["backend"] == "triton" and load_sycl_ext() is None
	assert config["patch_comfy_core"] == "1" and not config["sage_attn_enabled"]
	monkeypatch.delenv("XPU_FAST_OPS_SCOPE")
	assert get_xpu_bridge_config()["scope"] == "krea2"
	assert os.environ["KREA2_XPU_SCOPE"] == "krea2"


def test_plugin_load_under_hyphenated_folder_name(monkeypatch, caplog):
	import xpu_fast_ops.comfy_bridge as bridge

	root = Path(__file__).resolve().parents[1]
	monkeypatch.setattr(bridge, "patch_comfyui_xpu_int8", lambda: {"kitchen_registry": True})
	monkeypatch.setattr(bridge, "get_xpu_bridge_config", lambda: {"sycl_ext_available": False})
	spec = importlib.util.spec_from_file_location("xpu-fast-ops", root / "__init__.py")
	module = importlib.util.module_from_spec(spec)
	with caplog.at_level("INFO", logger="xpu_fast_ops"):
		spec.loader.exec_module(module)
	assert "[xpu-fast-ops] Active" in caplog.text
	assert module.NODE_CLASS_MAPPINGS == {}
	assert module.patch_comfyui_xpu_int8 is bridge.patch_comfyui_xpu_int8


def test_runtime_options_are_compatible(monkeypatch):
	from xpu_fast_ops._env import get_config

	for key in ("ENABLE", "SCOPE", "BACKEND", "PATCH_COMFY_CORE", "SAGE_ATTN", "TILE_MLP", "ONEDNN_DIR"):
		legacy, new = "KREA2_XPU_" + key, "XPU_FAST_OPS_" + key
		monkeypatch.delenv(new, raising=False)
		monkeypatch.delenv(legacy, raising=False)
		assert get_config(key, "auto") == "auto"
		monkeypatch.setenv(legacy, "legacy")
		assert get_config(key) == "legacy"
		monkeypatch.setenv(new, "current")
		assert get_config(key) == "current"
		assert os.environ[legacy] == "legacy"


def test_sycl_paths_share_native_module():
	from xpu_fast_ops import load_sycl_ext

	ext = load_sycl_ext()
	if ext is None:
		pytest.skip("Requires a built extension and Intel XPU")
	assert importlib.import_module("krea2_intel_xpu._krea2_xpu_sycl") is ext


@pytest.mark.parametrize("folder", ["xpu_fast_ops", "krea2_intel_xpu"])
def test_pre_src_native_lookup(tmp_path, monkeypatch, folder):
	"""A git pull can leave a .pyd in either old directory, alongside stale Python files."""
	import shutil
	from types import ModuleType

	package = Path(__file__).resolve().parents[1] / "src" / "xpu_fast_ops"
	shim = tmp_path / "src" / "xpu_fast_ops" / "_krea2_xpu_sycl.py"
	shim.parent.mkdir(parents=True)
	shutil.copyfile(package / shim.name, shim)
	(tmp_path / "pyproject.toml").touch()
	old = tmp_path / folder
	old.mkdir()
	(old / shim.name).write_text("raise AssertionError('stale Python file')")
	name = "_test_checkout._krea2_xpu_sycl"
	spec = importlib.util.spec_from_file_location(name, shim)
	module = importlib.util.module_from_spec(spec)
	monkeypatch.setitem(sys.modules, name, module)
	monkeypatch.setattr(sys, "platform", "win32")
	with pytest.raises(ModuleNotFoundError) as missing:
		spec.loader.exec_module(module)
	assert missing.value.name == name

	binary = (old / "_krea2_xpu_sycl.pyd").resolve()
	binary.touch()
	native = ModuleType(name)

	def native_spec(fullname, path):
		assert (fullname, path) == (name, binary)
		return importlib.util.spec_from_loader(name, loader=FakeLoader())

	class FakeLoader:
		def create_module(self, spec):
			return native

		def exec_module(self, module):
			assert module is native

	monkeypatch.setattr(importlib.util, "spec_from_file_location", native_spec)
	spec.loader.exec_module(module)
	assert sys.modules[name] is native
