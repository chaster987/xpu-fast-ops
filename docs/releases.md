# Release notes

## v0.5.0 · Intel Arc image generation and MOSS LoKr training

[Windows build and checksums](https://github.com/chaster987/xpu-fast-ops/releases/tag/v0.5.0) · [Install](../README.md#quick-start) · [中文说明](zh.md) · [Compare v0.4.0 with v0.5.0](https://github.com/chaster987/xpu-fast-ops/compare/v0.4.0...v0.5.0)

### What changed

- **MOSS-Image 5B** now has a standalone generation script, streaming Qwen3.5 text encoding, a FLUX.2 small VAE encoder and decoder, and optional DMD LoRA acceleration. The tokenizer and DMD adapter are separate downloads.
- **Online LoRA and LoKr** can run together on MOSS. The [LoKr trainer](../scripts/train_moss_lokr.py) freezes the INT8 base model. The [technical note](convrot_lokr.md) separates the B390 ten-step training check, T4 study and adapter microbenchmarks.
- **Native kernels** add the ungated 4D attention quantization path. Existing extension builds without this entry point can use the previous reshape and quantize path in MOSS.
- **Packaging** moves the Python packages under `src/`. The ComfyUI entry point and Windows launcher add the directory automatically. Other integrations should update their Python path or reinstall the project in editable mode.
- **Research** · [LoRA Precision Lab](https://github.com/chaster987/lora-precision-lab) provides a separate offline replay and six image pairs. Its experimental precision choices do not change inference defaults.

### Upgrade from v0.4.0

Keep one plugin folder, `custom_nodes/xpu-fast-ops`. Exit ComfyUI before updating. For archive installs, keep the previous version outside `custom_nodes` for rollback and extract the new folder. A Git checkout can fast-forward and retain its existing binary if the platform still matches.

| Existing integration | v0.5.0 |
| --- | --- |
| `import krea2_intel_xpu` | Still forwards to the same modules as `import xpu_fast_ops` |
| `KREA2_XPU_*` | Still read when the matching `XPU_FAST_OPS_*` option is absent |
| `xpu_krea2` backend ID | Unchanged |
| Native extension in either former top-level package | Discovered by the checkout loader. New builds go to `src/xpu_fast_ops/`. |

### Scope

The prebuilt extension targets B390 (`ptl-h`), Windows x64, CPython 3.11 and PyTorch 2.16.0+xpu with oneDNN 3.11.2. Other devices and ABIs require their own compatible build. We welcome [hardware reports](https://github.com/chaster987/xpu-fast-ops/issues) with driver, runtime, model settings, warmup and separate timing for loading, encoding, denoising and decoding. The archive includes no model weights.
