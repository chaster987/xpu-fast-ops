# xpu-fast-ops

**Open-source native SYCL 2020 + Intel oneDNN + Triton-XPU operator and inference stack for quantized DiT & VLM models on Intel Arc GPUs (Xe2 / Xe3).**

`xpu-fast-ops` closes a critical systems gap in the PyTorch XPU / ComfyUI ecosystem: bringing near-roofline **INT8 ConvRot GEMMs (`87–89%` of Arc B390's 120 TOPS ceiling)**, **Triton-XPU Per-Block INT8 `SageAttention` (`44–50.4 TFLOPs`)**, **ConvRot-Space Zero-Copy Online LoRA**, and **zero-swap 32 GB UMA inference** to Intel Arc integrated and discrete GPUs—both as a drop-in **ComfyUI / `comfy-kitchen` XPU backend** and as standalone multi-model engines for **MOSS-Image 5B** and **Krea 2 12B**.

[Quick Start](#quick-start) · [ConvRot Online LoRA](#featured-innovation-convrot-space-zero-copy-online-lora) · [Technical Highlights](#core-engineering-innovations) · [MOSS-Image 5B (<10s)](#moss-image-5b-sub-10s-end-to-end-benchmarks) · [Krea 2 12B](#krea-2-12b-end-to-end-and-operator-benchmarks) · [Upstream Work](#upstream-and-ecosystem-impact) · [Apache 2.0](LICENSE)

![Anime girl holding a sparkling soda bottle by a sunlit seaside train window](benchmarks/hero-seaside-train.jpg)

*Generated locally on Intel Arc B390 integrated GPU (Xe3, 32 GB UMA) with `xpu-fast-ops` · Krea 2 12B (`15.37 s` 4-step / `27.04 s` 6-step warm · [Rainy City run log & SHA-256](P1-B390.md)) & MOSS-Image 5B (`7.67–8.93 s` @ `1024²` / `9.34–13.58 s` @ `1536×1024`)*

---

## Featured Innovation: ConvRot-Space Zero-Copy Online LoRA

> **A model-agnostic technique ([`xpu_fast_ops/convrot_lora.py`](xpu_fast_ops/convrot_lora.py)) applicable to MOSS-Image 5B, Krea 2 12B, and any INT8 ConvRot DiT or LLM.**

Modern distillation & fine-tuning LoRAs (such as 8-step DMD LoRAs) have **extremely small weight deltas** (`||ΔW|| / ||W|| = 0.0001–0.0004`—**20× smaller than an INT8 or BF16 rounding step**), creating a classic dilemma for quantized fused-kernel inference:

$$y A^T B^T = (y H)(A H)^T B^T \qquad (H = H^T,\; H H^T = I)$$

| Approach on INT8 ConvRot Models | Fused SYCL Kernels Preserved? | Ultra-Small DMD Delta Preserved? | Real Arc B390 Result (`MOSS-Image 5B`, 8 steps) |
| :--- | :---: | :---: | :--- |
| **Merge LoRA into INT8 (`W_q + B@A`)** | Yes | **No** (rounded to zero!) | Collapses to milky fog (`1.5/10`, `cos = 0.438`, `14.0 dB` PSNR) |
| **Conventional Unmerged Online LoRA** | **No** (must materialize unrotated BF16 `y` to DRAM) | Yes | Breaks `RMSNorm+RHT`, `BHM+RHT`, `SiTU/SwiGLU+RHT` fusion |
| **`xpu-fast-ops` ConvRot-Space Online LoRA** 🏆 | **100% Yes (0 unrotated copies!)** | **100% Yes (`cos = 0.99992` vs FP32)** | **`9.5/10` quality · `30 ms` for all 42 `A` projs · `7.67–8.93 s` (`1024²`) / `9.34–13.58 s` (`1536×1024`)** |

**How it works:** At load time, only the tiny `lora_down` matrix `A [rank, K]` is rotated by the same Regular Hadamard `H_256` (`A_rot = A @ H_256`) and row-quantized to INT8. At inference time, every layer **directly reuses the rotated INT8 activation `(x_q, x_scale)` already produced by our fused SYCL kernels** via Intel oneDNN INT8 GEMM (`30 ms` total across all 42 layers), while keeping `B` in BF16 and accumulating in-place with `addmm_` (`2.11×` faster than `mm + add_`). Works with hot-swappable style/character/distillation LoRAs on **both MOSS-Image 5B and Krea 2 12B** without ever re-quantizing the base model.

---

## Core Engineering Innovations

| Area | Problem in Existing XPU Stack | What `xpu-fast-ops` Builds & Proves |
| :--- | :--- | :--- |
| **1. Native SYCL 2020 + Intel oneDNN v3.11.2** | PyTorch XPU eager INT8/ConvRot suffers huge DRAM round-trips, `bfloat16` SPIR-V missing ops, and `4×` slower transposed-copy GEMMs. | **2 KB Ping-Pong SLM** fused SYCL kernels (`rht256_quant`, `rmsnorm_adaln_rht256`, `swiglu_rht256`, `situ_rht256`, zero-copy 4D `rht256_bhm_quant` & `sigmoid_gate_bhm`, `64×64` SLM `transpose_2d_i8`, NHWC BF16 VAE RMSNorm+SiLU) + cached `dnnl::stream` `s8→bf16` post-ops hitting **`104–107 TOPS` (87–89% of Arc B390's 120 TOPS peak)** and **`119×` faster AOT startup**. |
| **2. Triton-XPU Per-Block INT8 `SageAttention`** | oneDNN BF16 SDPA dominates long-sequence DiT steps (`1536×1024`, `M=6232`). | Custom Xe2/Xe3 `tl.make_tensor_descriptor` + `grf_mode="256"` INT8 `SageAttention` paired with fused SYCL `QK-Norm + 3/4-Axis RoPE + exact FP32 K-Mean Smooth + Per-Block INT8`, reaching **`44–50.4 TFLOPs` (`1.56×–1.88×` vs oneDNN SDPA)** with zero-sync outlier auto-guard (`34.74 dB` PSNR on Krea 2). |
| **3. ConvRot-Space Zero-Copy Online LoRA** | Ultra-small DMD distillation LoRAs (`\|\|ΔW\|\|/\|\|W\|\| = 0.0001–0.0004`, **20× smaller than INT8/BF16 rounding**) are erased to fog (`1.5/10`) if merged into INT8, while naive unmerged LoRA breaks fused SYCL kernels by materializing unrotated BF16 activations. | Exploits orthogonal invariance $y A^T B^T = (y H)(A H)^T B^T$: pre-rotates & row-quantizes only tiny `lora_down` (`A_rot = A @ H_256`) at load time, then **directly reuses the rotated INT8 `(xq, xs)` already produced by all 4 fused SYCL kernels**—**0 unrotated copies, `30 ms` total for all 42 `A` projections**, BF16 in-place `addmm_` (`2.11×` vs `mm+add_`), taking MOSS-Image 5B from `~120 s` down to **`7.67–8.93 s`** (`1024²`) and **`9.34–13.58 s`** (`1536×1024`). |
| **4. 32 GB UMA Systems Engineering** | Windows WDDM cold `mmap` stalls (`0.82 GB/s`) and 32 GB UMA commit pressure trigger pagefile thrashing and GPU clock throttling. | `FastPinnedSafetensorsReader` (**`52.5 GB/s`** pinned DMA, `3.17×` cold NVMe), dynamic resident/streaming `Krea2UMAEngine`, **layer-streaming `Qwen3.5-9B` hybrid GatedDeltaNet (`~0.3 GiB` peak XPU)** with subprocess RAM reclamation & permanent negative-prompt cache, Chebyshev **Spectrum** forecasting (`1.87×` on undistilled 25-step CFG=3), and **`16.7×` faster `channels_last` BF16 `FLUX.2` VAE** (`9.39 s → 0.56 s`, `48.05 dB` PSNR vs FP32). |

---

## Upstream and Ecosystem Impact

- **Upstream `Comfy-Org/comfy-kitchen` PR [#443](https://github.com/Comfy-Org/comfy-kitchen/pull/443)**: Identified and fixed a `4.12×` INT8 GEMM layout regression (`qweight.t().contiguous()` vs zero-copy `qweight.t()` view) affecting both NVIDIA cuBLASLt IMMA (`35.4 vs 8.6 TOPS`) and Intel oneDNN `format_tag::ba`. Standalone 30-line reproducer in [`patches/repro_4x_tn_layout_bug.py`](patches/repro_4x_tn_layout_bug.py).
- **Drop-In ComfyUI / `comfy-kitchen` Backend**: Covers **100% of `comfy-kitchen`'s 5 `input_act` modes** (`none`, `gelu_tanh`, `swiglu`, `situ`, `rms_norm`) with version-resilient `FunctionConstraints`, clean fallback to `ComfyUI-OmniXPU` / `triton` / `eager`, and full backward compatibility with former `krea2-intel-xpu` imports & `KREA2_XPU_*` env vars.
- **Companion Xe3 ESIMD Hardware Lab**: [`chaster987/krea2-xe3-esimd`](https://github.com/chaster987/krea2-xe3-esimd) documents raw Xe3 register `dpas.s8` (`118.97 TOPS`), 2D copy (`125.58 GB/s`), and empirical proofs of where oneDNN / Triton-XPU beat hand-written ESIMD.

---

## Performance at a Glance

Windows 11 · Intel Arc B390 (`Xe3`, 32 GB shared memory) · All **33 / 33 `pytest`** checks passing on real hardware:

| Model & Mode | Resolution | Baseline / Reference | **xpu-fast-ops** | Speedup / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **MOSS-Image 5B** (6–7 step DMD, Online ConvRot LoRA) | `1024×1024` | `~120 s` (50-step CFG=3 + FP32 VAE) | **`7.67 s` (6s) / `8.93 s` (7s)** | **`13.4×–15.6×`**, 100% exact CN/EN typography, `5.55 GiB` XPU |
| **MOSS-Image 5B** (4–6 step DMD, Online ConvRot LoRA) | `1536×1024` | `~200 s` (50-step CFG=3 + FP32 VAE) | **`9.34 s` (4s) / `11.32 s` (5s) / `13.58 s` (6s)** | **`14.7×–21.4×`**, 1.57MP widescreen, `9.5/10` lighting @ 6 steps |
| **MOSS-Image 5B** (Undistilled 25-step CFG=3, Spectrum Turbo) | `1024×1024` | `55.37 s` (exact 25-step BF16 SDPA) | **`29.66 s`** (+ `0.55 s` BF16 VAE) | **`1.87×` vs 25-step BF16** (`~3.7×` vs 50-step), 27/27 CN chars exact |
| **FLUX.2 Small VAE** (`channels_last` BF16 vs FP32) | `1024×1024` | `9,388.6 ms` (official FP32) | **`563.3 ms`** | **`16.7×` faster**, `PSNR = 48.05 dB`, `MAE = 0.57/255` |
| **Krea 2 12B** (4-step Turbo, SageV7 + Block-0 Guard) | `1536×1024` | `17.42 s` (exact BF16 SDPA warm avg) | **`15.37 s` best / `16.46 s` ABBA avg** | `34.74 dB` PSNR (`cos = 0.999318`), `18/28` resident |
| **Krea 2 12B** (6-step Anime, `seed 682`) | `1536×1024` | `34.86 s` (unoptimized warm) | **`27.04 s`** warm (`48.29 s` cold) | Identical PNG SHA-256 (`P1-B390.md`) |

---

## Quick Start

### 1. Build Native SYCL Extension & Verify Tests (Windows 11 + Intel Arc XPU)
Set `KREA2_VENV` (your PyTorch XPU venv) and `KREA2_CACHE_DIR` (defaults to `D:\krea2-xpu-cache` or `./.cache`), then:
```cmd
scripts\build_sycl_ext_win.cmd
scripts\activate_xpu_env.cmd
python -m pytest -v tests\test_convrot_kernels.py
python scripts\smoke_krea2_b390.py
```
> **Windows 11 Tip**: Load VS 2022 `vcvars64.bat` (`cl.exe` for Triton-XPU) and do **not** run Intel oneAPI `setvars.bat` in the same PyTorch shell (avoids SYCL runtime DLL version clashes between oneAPI and PyTorch's bundled `sycl9.dll`). `scripts/activate_xpu_env.cmd` handles this automatically.

### 2. Run MOSS-Image 5B End-to-End (`< 10 s` with Online ConvRot LoRA or Undistilled Spectrum)
```cmd
call scripts\activate_xpu_env.cmd
python scripts\download_moss_weights.py --te int8

:: Undistilled 25-step CFG=3 with Spectrum Turbo (~29.7 s @ 1024x1024)
python scripts\generate_moss_xpu.py --prompt "A sleek futuristic poster reading: 开源原生算子引擎 xpu-fast-ops" --steps 25 --cfg 3.0 --spectrum-consec 1 --cfg-stop 0.88

:: Sub-10s mode with 8-step DMD LoRA via ConvRot-Space Zero-Copy Online LoRA (~8.9 s @ 1024^2, ~11.3 s @ 1536x1024)
python scripts\generate_moss_xpu.py --prompt "Masterpiece widescreen 2D anime..." --width 1536 --height 1024 --steps 6 --cfg 1.0 --lora D:\moss-image-cache\models\loras\moss_8step_dmd_lora_latest.safetensors --lora-strength 0.7
```

### 3. Run Krea 2 12B End-to-End (`scripts/generate_krea2_b390.py` & `Krea2-Session.cmd`)
```cmd
call scripts\activate_xpu_env.cmd
python scripts\download_krea2_weights.py --mode full
python scripts\download_krea2_weights.py --mode vae
python scripts\download_krea2_weights.py --mode te
python scripts\generate_krea2_b390.py --prompt "a red fox in snow, photo" --width 1536 --height 1024 --seed 42 --out fox.png
```
Or launch **`Krea2-Session.cmd`** for an interactive resident session (prompt LRU cache, dynamic UMA resident budget, async CPU VAE preload). To reproduce `benchmarks/rainy-city-682.png`, paste into `Krea2-Session.cmd`:
```json
{"prompt":"Atmospheric hand drawn anime key visual, rainy night in a steep hillside city, a young adult woman with a long black ponytail in a red raincoat carrying a transparent umbrella, seen from behind on wet stone steps, glowing amber lanterns and tiny storefronts, electric blue rooftops in mist, dramatic perspective, luminous reflections, exquisite line art, cel shaded character, painterly detail, no text","seed":682,"steps":6,"width":1536,"height":1024}
```

### 4. ComfyUI / `comfy-kitchen` Integration (General XPU INT8 Backend)
Copy or symlink this repo into `ComfyUI/custom_nodes/xpu-fast-ops` (no `COMFY_KITCHEN_ENABLE_TRITON_WINDOWS=1` needed), **or** `pip install -e . --no-build-isolation` and call `register_comfy_kitchen_backend()`.

| Environment Switch | Values (Default) | Effect |
| :--- | :---: | :--- |
| `KREA2_XPU_ENABLE` | `1` / `0` (`1`) | Master kill-switch without removing the plugin folder |
| `KREA2_XPU_SCOPE` | `all` / `krea2` (`all`) | `all`: global ComfyUI XPU INT8/ConvRot acceleration; `krea2`: restrict to Krea 2 / Qwen3-VL shapes |
| `KREA2_XPU_BACKEND` | `auto` / `sycl` / `sycl_only` / `triton` (`auto`) | `sycl_only` declines dispatch if `.pyd` fails to load; `triton` forces Triton-XPU for A/B tests |
| `KREA2_XPU_PATCH_COMFY_CORE` | `auto` / `0` / `1` (`auto`) | `auto`: probe-first (no duplicate monkeypatches); `0`: pure `comfy_kitchen.registry` only |
| `KREA2_XPU_SAGE_ATTN` | `auto` / `1` / `0` (`auto`) | Enable/disable Triton-XPU Per-Block INT8 `SageAttention` (auto-protects extreme QK-Norm outliers) |
| `KREA2_XPU_TILE_MLP` | `auto` / `1` / `0` (`auto`) | Bounds transient MLP VRAM when `seq_len > 4096` on 32 GB UMA laptops |

> **Discrete Intel Arc GPUs (e.g., Arc B580 12 GB) + `ComfyUI-OmniXPU` Coexistence**:
> Keep `OMNIXPU_ENABLE=1` so `aimdo xpu` manages 12 GB VRAM offloading, and disable only overlapping OmniXPU operator flags (`OMNIXPU_ATTENTION=0`, `OMNIXPU_INT8_FFN=0`, `OMNIXPU_KREA2_RMSNORM=0`, `OMNIXPU_KREA2_SWIGLU=0`, etc.) when benchmarking `xpu-fast-ops`. For Xe2 (`bmg-g21`), rebuild with `set KREA2_AOT_DEVICE=bmg-g21` + `scripts\build_sycl_ext_win.cmd`.

---

## MOSS-Image 5B Sub-10s End-to-End Benchmarks

Measured on **Intel Arc B390 (32 GB UMA, Windows 11)** with real weights (`moss_image_sft_int8_convrot.safetensors` `5.41 GB` 42/42 resident in `5.08 GiB` XPU, `qwen3.5_9b_int8_convrot.safetensors` streaming at `~0.3 GiB` peak XPU, `flux2-vae_small.safetensors` `0.25 GB` in `channels_last` BF16):

<table>
  <tr>
    <td width="34%" align="center">
      <img src="benchmarks/moss-conservatory-6step-1536x1024.jpg" alt="MOSS-Image 5B 1536x1024 6-step volumetric god rays" />
      <br />
      <b>1536×1024 · 6 steps · <code>13.58 s</code></b><br />
      <sub>5-step: <code>11.32 s</code> · Online ConvRot LoRA</sub>
    </td>
    <td width="34%" align="center">
      <img src="benchmarks/moss-poster-8step-1536x1024.jpg" alt="MOSS-Image 5B 1536x1024 8-step bilingual poster" />
      <br />
      <b>1536×1024 · 8 steps · <code>16.96 s</code></b><br />
      <sub>Bilingual CN/EN · 100% zero typos</sub>
    </td>
    <td width="32%" align="center">
      <img src="benchmarks/moss-note-7step-1024.jpg" alt="MOSS-Image 5B 1024x1024 7-step handwritten Chinese" />
      <br />
      <b>1024×1024 · 7 steps · <code>8.93 s</code></b><br />
      <sub>6-step: <code>7.67 s</code> · 27/27 CN chars exact</sub>
    </td>
  </tr>
</table>

### 1. Sub-10s Distilled Modes (8-Step DMD LoRA `strength=0.7, shift=5.0, CFG=1.0`, Online ConvRot LoRA)

| Workload | Resolution | Steps | Denoise | BF16 VAE | **Total (incl. VAE)** | Verified Output Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Handwritten Chinese Sticky Note | `1024×1024` | 6 | `7.13 s` | `543 ms` | **`7.67 s`** | `8.0/10` · 27/27 Chinese chars exact |
| Bilingual Cyberpunk Poster | `1024×1024` | 6 | `7.30 s` | `534 ms` | **`7.83 s`** | `8.5/10` · 100% exact CN/EN typography |
| Handwritten Chinese Sticky Note (Default) | `1024×1024` | 7 | `8.37 s` | `561 ms` | **`8.93 s`** | `8.5/10` · 27/27 exact ([sample](benchmarks/moss-note-7step-1024.jpg)) |
| Widescreen Anime Key Visual | `1536×1024` | 4 | `8.50 s` | `845 ms` | **`9.34 s`** | `9.0/10` · Clean `海风站 SEABREEZE` signage |
| Widescreen Volumetric Lighting Anime | `1536×1024` | 5 | `10.34 s` | `990 ms` | **`11.32 s`** | `9.0/10` · `9.5/10` god rays & caustics |
| Widescreen Volumetric Lighting Anime | `1536×1024` | 6 | `12.51 s` | `1072 ms` | **`13.58 s`** | `9.5/10` · Gallery-grade ([sample](benchmarks/moss-conservatory-6step-1536x1024.jpg)) |
| Widescreen Bilingual Cyberpunk Poster | `1536×1024` | 8 | `16.10 s` | `854 ms` | **`16.96 s`** | `9.5/10` · 100% exact typography ([sample](benchmarks/moss-poster-8step-1536x1024.jpg)) |

> **Why ConvRot-Space Online LoRA matters**: Measuring Layer 0 of `lodestones/MOSS-Image-SFT-8-steps-dmd` (`lora_latest.safetensors`) gives `||ΔW||/||W|| = [0.0004, 0.0004, 0.0002, 0.0001]`—**20× smaller than an INT8 quantization step (`1/127 = 0.0078`)**. Merging it directly into INT8 collapses output quality to `1.5/10` (`cos = 0.438`, `14.0 dB` PSNR), whereas our orthogonal ConvRot-Space Online LoRA preserves full `9.5/10` quality with `0` unrotated activation copies (`30 ms` for all 42 `A` projections, `cos = 0.99992` vs FP32).

### 2. Undistilled Base SFT Modes (`1024×1024`, `CFG=3.0`, Official Layer-22 Uncond Skip)

| Mode | Denoise | Speedup vs BF16 | Branch Evals (`c+u`) | BF16 VAE | Verified Chinese Text |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Exact 25-step BF16 SDPA (Golden Ref) | `55.37 s` | `1.00×` | `25 + 25` | `602 ms` | 27/27 exact |
| Exact 25-step SageV7 + Zero-Copy `rht256_bhm_quant` | `51.66 s` | `1.07×` | `25 + 25` | `659 ms` | 27/27 exact |
| Spectrum-25 (`consec=1`) + SageV7 | `39.69 s` | `1.40×` | `16 + 16` | `553 ms` | 27/27 exact |
| **Spectrum-25 Turbo (`consec=1, cfg_stop=0.88`) + SageV7** | **`29.66 s`** | **`1.87×`** (`~3.7×` vs 50s) | **`16 + 14`** | **`554 ms`** | **27/27 exact**, `0.989 s/branch` (`23.5 ms/blk`) |

---

## Krea 2 12B End-to-End and Operator Benchmarks

[Raw measurements](benchmarks) · [Benchmark script](scripts/bench_krea2_xpu.py) · [Real-weight checks](scripts/bench_real_weights_b390.py)

### 1. Real End-to-End `1536×1024` Text-to-Image (`Qwen3-VL-4B` → `Krea 2 12B` → `Qwen Image VAE 2D NHWC`)

| Workload (`1536×1024`, Real Prompts) | Cold First Image | Warm Repeat | Resident Blocks | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **v7 4-Step Turbo (Fused SYCL + SageV7 + Block-0 Guard)** | — | **`15.37 s` best / `16.46 s` ABBA avg** (`3.28 s/it`) | `18 / 28` | **`cos = 0.999318`**, **`PSNR = 34.74 dB`**, `MAE = 2.80/255` vs exact BF16 |
| **v6/v7 4-Step Turbo (Exact BF16 oneDNN SDPA + Zero-Copy SYCL)** | — | **`16.37 s` best / `17.42 s` ABBA avg** (`3.56 s/it`) | `18 / 28` | Exact BF16 attention baseline (`-5.17 s` vs v5) |
| **v5 6-Step Anime Key Visual** (`seed 682`, [P1-B390.md](P1-B390.md)) | `48.29 s` | **`27.04 s`** (`25.86 s` sample) | `23 → 19 / 28` | Identical PNG SHA-256 (`53AAD39F…`) |

### 2. Core SYCL + oneDNN + Triton-XPU Operator Timings on Arc B390 (`Xe3`, Real Random Tensors)

| Operator (`1536×1024`, `M=6232`, `H=48, Hkv=12, D=128`) | Baseline | **xpu-fast-ops (SYCL + Triton-XPU)** | Speedup / Throughput |
| :--- | :---: | :---: | :---: |
| **Per-Block INT8 `SageAttention` + Fused SYCL QK-Norm/RoPE/K-Smooth (`M=4096`)** | `16.87 ms` (BF16 prep + oneDNN SDPA) | **`10.16 ms`** (`8.18–8.81 ms` attn, **50.4 TFLOPs**) | **1.66×–1.88×** (`cos=0.999996`) |
| **Per-Block INT8 `SageAttention` + Fused SYCL QK-Norm/RoPE/K-Smooth (`M=6232`)** | `36.72 ms` (BF16 prep + oneDNN SDPA) | **`23.58 ms`** (`21.38 ms` attn, **44.0 TFLOPs**) | **1.56×–1.85×** (`cos=0.999996`) |
| **Zero-Copy 4D `sigmoid_gate_bhm_rht256_quant` / `rht256_bhm_quant`** | `4.32 ms` (transpose + gate + RHT) | **`2.13 ms`** (`-76 MB` peak VRAM) | **2.03×** (`max_i8_diff = 0`) |
| **`64×64` Bank-Conflict-Free SLM SYCL `transpose_2d_i8` (`6144×16384`)** | `7.69 ms` (`26.2 GB/s`, PyTorch XPU) | **`2.26 ms`** (**`89.0 GB/s`**) | **3.40×** (bit-exact `torch.equal`) |
| **Bit-Exact SYCL NHWC BF16 `vae_rmsnorm_silu` (`1536×1024` Qwen VAE)** | `851.8 ms` (PyTorch XPU) | **`535.6 ms`** (`1204 ms` @ `2048×1536`) | **1.59×–1.62×** (bit-exact `torch.equal`) |
| **oneDNN `s8→bf16` GEMMs + Cached `dnnl::stream` (`M=6232`)** | — | **`104–107 TOPS`** / `120 TOPS` peak | **87–89%** of Arc B390 INT8 ceiling |

### 3. Full 28-Block Krea 2 Linear + Norm + SwiGLU Scaling (`M = 64 .. 4096`)

| Tokens (`M`) | NVIDIA T4 `ck_eager` | NVIDIA T4 `FP16` | NVIDIA T4 `krea2 v4` | **Arc B390 `BF16`** | **Arc B390 `v4` (Triton-XPU)** | **Arc B390 `Hybrid v5` (SYCL+oneDNN)** | **v5 vs T4 v4** | **v5 vs B390 BF16** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `818.0 ms` | `98.9 ms` | `72.8 ms` | `259.0 ms` | `139.8 ms` | **`122.6 ms`** (`12.7 TOPS`) | 0.59× | **2.11×** |
| `256` | `1273.6 ms` | `292.2 ms` | `185.2 ms` | `270.8 ms` | `171.1 ms` | **`145.6 ms`** (`42.7 TOPS`) | **1.27×** | **1.86×** |
| `512` | `2002.2 ms` | `635.0 ms` | `350.6 ms` | `360.0 ms` | `229.2 ms` | **`181.5 ms`** (`68.6 TOPS`) | **1.93×** | **1.98×** |
| **`1024`** | `3553.2 ms` | `1041.3 ms` | `690.6 ms` | `710.7 ms` | `411.7 ms` | **`326.4 ms`** (`76.3 TOPS`)\* | **2.12×** | **2.18×** |
| **`2048`** | `6815.9 ms` | `2256.6 ms` | `1345.4 ms` | `1543.3 ms` | `795.3 ms` | **`775.1 ms`** (`64.2 TOPS`) | **1.74×** | **1.99×** |
| **`4096`** | `13296.6 ms` | `5193.2 ms` | `2724.6 ms` | `3247.8 ms` | `1634.0 ms` | **`1735.6 ms`** (`57.4 TOPS`)\* | **1.57×** | **1.87×** |

*\*Cool standalone runs ([`benchmarks/b390_hybrid_v5_smoke.json`](benchmarks/b390_hybrid_v5_smoke.json)) reached **`309.4 ms` (`80.5 Eff TOPS`, `2.23×` vs T4)** at `M=1024` and **`1317.3 ms` (`75.6 Eff TOPS`, `2.07×` vs T4)** at `M=4096`.*

---

## Repository Architecture

| Module | Purpose |
| :--- | :--- |
| `sycl/w8a8_convrot_xpu.cpp` & `torch_xpu_binding.cpp` | Native SYCL 2020 (2 KB Ping-Pong SLM RHT256 / RMSNorm+AdaLN / SwiGLU / SiTU / zero-copy 4D BHM / QK-Norm+3&4-Axis RoPE / `64×64` SLM `transpose_2d_i8` / NHWC BF16 VAE) + oneDNN v3.11.2 `s8→bf16` backend |
| `krea2_intel_xpu/sage_attn_xpu.py` | Xe2/Xe3 Triton-XPU Per-Block INT8 `SageAttention` (`tl.make_tensor_descriptor`, `44–50.4 TFLOPs`) |
| `krea2_intel_xpu/triton_kernels.py` | Atomic-free Split-K Kronecker-16×16 Triton fallback, v4 fused kernels, weak-ref ConvRot cache |
| `krea2_intel_xpu/comfy_bridge.py` | Drop-in ComfyUI / `comfy_kitchen.registry` XPU backend (all 5 `input_act` modes, safe fallback) |
| `krea2_intel_xpu/loader.py` | `FastPinnedSafetensorsReader` (`52.5 GB/s` DMA) + `Krea2UMAEngine` dynamic 32 GB UMA scheduler |
| `xpu_fast_ops/moss/` (`dit.py`, `text_encoder.py`, `vae.py`) | Complete **MOSS-Image 5B** XPU stack: 42/42 resident DiT, **ConvRot-Space Zero-Copy Online LoRA**, Chebyshev **Spectrum** forecasting, streaming `Qwen3.5-9B` hybrid GatedDeltaNet, and `16.7×` BF16 `FLUX.2` VAE |
| `krea2_intel_xpu/` (`krea2_model.py`, `text_encoder.py`, `vae_fast.py`) | Complete **Krea 2 12B** XPU stack (`Qwen3-VL-4B` streaming TE, 878-tensor DiT, 2D NHWC VAE) |
| `scripts/` | Turnkey CLIs (`generate_moss_xpu.py`, `generate_krea2_b390.py`, `krea2_session.py`, `download_*_weights.py`, `build_sycl_ext_win.cmd`, `bench_krea2_xpu.py`, `smoke_krea2_b390.py`) |
| `tests/test_convrot_kernels.py` | **33 real-hardware unit & parity tests** covering SYCL kernels, oneDNN, SageAttention, SiTU, Half-RoPE, ConvRot Online LoRA, UMA engine, and ComfyUI dispatch |
| `patches/` | Upstream `Comfy-Org/comfy-kitchen` PR #443 notes + 30-line `4.12×` TN layout reproducer |

---

## Report a Result & Acknowledgments

[Open an issue](https://github.com/chaster987/xpu-fast-ops/issues) with your GPU, driver, OS, PyTorch XPU version, commit, model, resolution, and steps to add community hardware data.

Built directly on top of the open-source ComfyUI, OpenMOSS, and Intel XPU ecosystem:
- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) & [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)
- [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) & [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)
- [intel/torch-xpu-ops](https://github.com/intel/torch-xpu-ops) & [intel/llm-scaler](https://github.com/intel/llm-scaler)
- [Jianmiao/triton-xpu-windows-kitchen](https://github.com/Jianmiao/triton-xpu-windows-kitchen), [xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu), [Blackwood416/ComfyUI-OmniXPU](https://github.com/Blackwood416/ComfyUI-OmniXPU)
