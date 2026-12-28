# ConvRot-Aligned LoKr: Native Intel XPU Fine-Tuning & Zero-Copy Online Inference

This note documents the **ConvRot-Aligned LoKr** training and inference stack in [`xpu-fast-ops`](../README.md), implemented in [`src/xpu_fast_ops/convrot_lokr.py`](../src/xpu_fast_ops/convrot_lokr.py), [`src/xpu_fast_ops/moss/dit.py`](../src/xpu_fast_ops/moss/dit.py), and [`scripts/train_moss_lokr.py`](../scripts/train_moss_lokr.py).

> **Prior art & scope.** LoKr (Low-Rank Kronecker Product Adaptation) was introduced by [LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) and brought to MOSS-Image by [KohakuMoss](https://github.com/KohakuBlueleaf/KohakuMossTrainer). Orthogonal Hadamard rotation quantization follows QuaRot / Comfy-Kitchen ConvRot ($H_{256} = H_4^{\otimes 4}$). First-step Gram-based per-projection INT8 allocation builds directly on our companion study [LoRA Precision Lab](https://github.com/chaster987/lora-precision-lab). What this module adds is: (1) **three-regime Kronecker-ConvRot algebraic closure** for zero-copy rotated-space LoKr execution, (2) the **`factor=12` hardware-aligned training rule** ($256 \mid k_2$) that puts 100% of MOSS-Image projections into zero-butterfly INT8 oneDNN Regime A, (3) an **exact Kronecker-Gram first-step quantization error predictor** without `[S, N]` materialization, and (4) a **zero-`bitsandbytes` native Intel Arc XPU LoKr trainer** (`6.05 GiB` peak VRAM).

---

## 1. Why LoKr Fits Native Windows Intel Arc XPU Training

The Windows results cover an **Arc B390 with 32 GB of shared system memory**. We measured a ten-step training loop. The 120-step comparison used a separate Tesla T4. Training on discrete Arc cards still needs independent validation.

With **frozen INT8 ConvRot base weights** (`5.09 GiB` resident) + per-block activation checkpointing + **bottleneck-space LoKr** (`TrainableLoKr`, zero `torch.kron` materialization):
- Full 42-layer MOSS-Image 5B `convrot_f12` (`rank=16`) has only **`2,792,832` trainable parameters** (`13.3×` fewer than `rank=16` LoRA's `37.16M`).
- Pure native PyTorch FP32 `AdamW` (weights + grads + `m, v`) takes only **`~44.6 MB`** total—completely bypassing `bitsandbytes`.
- **Measured on Intel Arc B390 integrated GPU (`Xe3`, Windows 11, `512×512`, BF16)**:
  - **Peak PyTorch XPU allocation during the training loop: `6.05 GiB`** (frozen INT8 DiT `5.09 GiB` + LoKr + checkpointed activations).
  - **Steady-state throughput: `~5.46 s/step`** (step 1 cold compile `14.04 s`, steps 2–10 steady `5.43–5.50 s/step`), exporting a standard **`5.43 MiB`** LyCORIS `.safetensors` file.
  - **Instant post-train zero-copy preview**: reloads the `5.43 MiB` LoKr in **`0.37 s`** (`+4.19 MB` XPU RAM) stacked simultaneously with the 8-step DMD LoRA (`5.59 GiB` total) for a `1024×1024` 6-step preview (`12.24 s` denoise) on the same iGPU.

---

## 2. Three-Regime Kronecker-ConvRot Algebraic Closure

For a ConvRot backbone with Regular Hadamard block transform $H_{256} = H_4^{\otimes 4}$ ($H^T = H,\; H^2 = I$) and a LoKr adapter $\Delta W = s\,(W_1 \otimes W_2)$ with $W_1 \in \mathbb{R}^{n_1 \times k_1}$, $W_2 \in \mathbb{R}^{n_2 \times k_2}$ (dense or factorized $W_2 = W_{2a} W_{2b}$), $K = k_1 k_2$:

| Regime | Condition on $(k_2, G=256)$ | Exact Algebraic Identity | Runtime Path on Rotated INT8 $(\hat{X}_{\text{rot}}, s_X)$ |
| :---: | :--- | :--- | :--- |
| **A** | $256 \mid k_2$ | $(W_1 \otimes W_2) H_K = W_1 \otimes (W_2 H_{k_2})$ | **Zero butterfly**, zero `torch.kron`; reshape `[M, K] -> [M*k1, k2]` directly into **oneDNN W8A8 GEMM** + zero-temp in-place `addmm_` |
| **B** | $k_2 \in \{1, 4, 16, 64\}$ | $(W_1 \otimes W_2) H_K = (W_1 H^{(1)}_{k_1}) \otimes (W_2 H_{k_2})$ | **Zero butterfly**, both small Hadamards absorbed offline |
| **C** | Non-commuting $k_2$ (e.g. `factor=16` on `K=3072` $\Rightarrow k_2=192=3\cdot 64$) | Let $g = \max\{4^j : 4^j \mid \gcd(k_2, 256)\}$, $p = 256/g$; $H_{256} = H_p \otimes H_g$ | Undo **only** outer $p$-point Hadamard online (for $p=4$, vectorized $\tfrac{1}{2}(\sum - 2\,\text{flip})$ with zero matmul!), absorb $H_g$ into $W_2$ offline, defer row scale $s_X$ to bottleneck |

### Hardware-Aligned Training Rule (`convrot_aligned_factors`)
Standard `KohakuMossTrainer` defaults to `factor=16`, which on MOSS-Image `K=3072` yields $k_2 = 192$ (**210/252 projections in Regime C**). Choosing **`factor=12`** on `K=3072` (`k1=12, k2=256`) and `factor=16` on `K=8192` (`k1=16, k2=512`) puts **252/252 MOSS-Image projections (100%) into Regime A** at zero training cost. The same helper (`convrot_aligned_factors(..., target_factor=12, group_size=256)`) puts 100% of **Krea 2 12B** projections (`K=6144, 16384`) into Regime A as well.

---

## 3. Real Trained Weights: INT8 Merge Collapse vs ConvRot Online Fidelity

Controlled 3-way MOSS-Image 5B training on Colab Tesla T4 High-RAM (`lambdalabs/naruto-blip-captions`, 16 images @ `512×512`, exact `Flux2SmallVAEEncoder` round-trip `PSNR = 45.65 dB`, 120 steps, same seed/schedule/frozen INT8 base):

| Trained Checkpoint (120 steps) | Params | File Size | Peak Train VRAM | Mean $\|\Delta W\|/\|W\|$ | **INT8 Merge $\Delta Y$ RelErr ↓** | **ConvRot Online $\Delta Y$ RelErr ↓** | Online Cosine ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`lokr_f12` (ConvRot-Aligned, 252A)** | `2.79 M` | **`5.43 MiB`** | `6.10 GiB` | `0.00259` | **`1.0141`** (collapsed) | **`0.0103`** (`98.5×` lower) | **`0.999944`** |
| `lokr_f16` (Default, 42A + 210C) | `2.39 M` | **`4.66 MB`** | `6.10 GiB` | `0.00251` | **`1.0174`** (collapsed) | **`0.0093`** (`109×` lower) | **`0.999954`** |
| `lora_r16` (Standard Kohya LoRA) | `37.16 M` | `70.96 MB` | `6.49 GiB` | `0.00235` | `0.9762` (collapsed) | `0.0043` | `0.999989` |

Even standard 120-step style LoKr checkpoints have $\|\Delta W\|/\|W\| \approx 0.0025$ (below the INT8 step size $1/127 \approx 0.0079$), so naive INT8 weight merging wipes out the trained adaptation. Online ConvRot stacking preserves it cleanly:

**6-Step Dual-Adapter Stacking Fidelity (`512×512`, 8-step DMD LoRA `0.7` + Trained LoKr `1.0`, `CFG=1.0`, `seed=777`)**:
- `Base DMD6` vs `+lokr_f12 (Exact FP16)`: `PSNR = 16.76 dB`, `RGB MAE = 20.28/255` (confirms strong visual style shift).
- **`lokr_f12` (Regime A INT8 Online) vs Exact FP16**: **`PSNR = 32.33 dB`, `RGB MAE = 2.665/255`** (visually indistinguishable on inspection).
- `lokr_f16` (Regime C Online) vs Exact FP16: `PSNR = 28.02 dB`, `RGB MAE = 3.766/255` (**`factor=12` wins by `+4.31 dB` PSNR**).

---

## 4. Exact Kronecker-Gram First-Step Precision Allocator (`83/84` Oracle Recovery)

Generalizing [LoRA Precision Lab](https://github.com/chaster987/lora-precision-lab)'s Gram identity to Kronecker adapters, let $\Delta T_m \in \mathbb{R}^{k_1 \times r}$ be the down-projection quantization error on token $m$. The exact squared output error is computed without materializing $[S, N]$ via `kronecker_gram_error_score`:

$$\sum_{m=1}^{S} \| (W_1 \otimes W_{2a}) \Delta T_m \|_F^2 = \sum_{m=1}^{S} \left\langle (W_1^T W_1)\,\Delta T_m,\; \Delta T_m\,(W_{2a}^T W_{2a}) \right\rangle_F.$$

Evaluated across all **42 MOSS blocks × 4 sites (168 real trained `lokr_f12` projections)** selecting 21/42 (50%) lowest-error blocks for INT8 using 96 tokens from step 1 and scored against true step-4 error:

| Projection Site (`42` blocks, 50% INT8) | **Step-1 Kronecker-Gram Recovery ↑** | Weight-Norm Recovery | **Gram 50%-INT8 Err Share ↓** | Weight-Norm Err Share | **Oracle Lower Bound** |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `q` | **`20 / 21`** | `14 / 21` | **`1.73%`** | `27.56%` | `1.62%` |
| `o` | **`21 / 21`** | `15 / 21` | **`0.94%`** | `74.33%` (`79×` worse) | `0.94%` |
| `ffn_up_gate` | **`21 / 21`** | `17 / 21` | **`6.54%`** | `11.54%` | `6.54%` |
| `ffn_down` | **`21 / 21`** | `18 / 21` | **`0.19%`** | `0.46%` | `0.19%` |
| **Total (`84` groups)** | **`83 / 84` (`98.8%`)** | `64 / 84` (`76.2%`) | Matches Oracle on 3/4 sites | — | — |

---

## 5. Intel Arc B390 (`Xe3`) Hardware Benchmarks

### A. 42-Layer Micro-Benchmark (`M = 4224` = `1024×1024`, Real Random Tensors, Warmed)
| Adapter Path | ms / Block (Idle / 58% RAM load) | **ms / 42-Layer Step** | **42-Layer Adapter VRAM** | Speedup vs Naive `torch.kron` |
| :--- | ---: | ---: | ---: | ---: |
| Naive `torch.kron(W1, W2)` BF16 | `36.31 / 41.44 ms` | `1,524.8 / 1,740.5 ms` | `9,072 MB` (if stored) | `1.00×` |
| `lokr_f16` (Default, 42A + 210C) | `22.31 / 32.10 ms` | `937.1 / 1,348.0 ms` | `4.23 MB` | `1.63× / 1.29×` |
| **`lokr_f12` (ConvRot-Aligned, 252A)** | **`7.11 / 8.01 ms`** | **`298.7 / 336.4 ms`** | **`4.19 MB`** (`106.5×` < r128 LoRA) | **`5.10×–5.17×`** (`3.14×–4.01×` vs `f16`) |
| Reference: Rank-128 Online ConvRot LoRA | `6.29 / 7.39 ms` | `264.0 / 310.4 ms` | `446.37 MB` | — |

### B. Full 42-Layer `1024×1024` 6-Step Dual-Adapter E2E on Arc B390
Measured on **Windows 11, Intel Arc B390 (`Xe3`, 32 GB UMA, 65% host RAM load during test, 1× 2-step warmup)** stacking 8-step DMD Online LoRA (`strength=0.7`) + our cloud-trained LoKr checkpoints (`strength=1.0`), `CFG=1.0`, `SageV7`. Text encoding (`10.50 s`), DiT load (`10.76 s`), and DMD LoRA load (`2.23 s`) reported separately:

| Configuration | LoKr Load | 6-Step Denoise | s/step (LoKr Delta) | BF16 VAE | Peak XPU VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dmd6_lora_only` | — | `9.15 s` | `1.525 s/step` | `681 ms` | `5.63 GiB` |
| **`dmd6 + colab_lokr_f12` (252A, `5.43 MiB`)** | **`0.70 s`** | **`11.91 s`** | **`1.986 s/step` (`+0.461 s/step`)** | `1,914 ms`\* | **`5.63 GiB` (`+0.00 GiB`)** |
| `dmd6 + colab_lokr_f16` (42A+210C, `4.66 MB`) | `0.84 s` | `16.39 s` | `2.732 s/step` (`+1.207 s/step`) | `826 ms` | `5.63 GiB` |

*\*Single-run WDDM memory jitter on that VAE pass (typical `0.6–0.8 s`). In this run, the 6-step denoising delta shows `factor=12` reduced the measured denoising overhead by **`2.62×`** (`+2.76 s` vs `+7.24 s`).*

---

## 6. Quick Commands

Follow the [Windows setup and model downloads](../README.md#quick-start) first. These commands assume the example paths and a folder of your own images. The 120-step command illustrates a longer run.

```cmd
:: 1. Train a 5.4 MB ConvRot-Aligned (factor=12) MOSS-Image 5B LoKr natively on Intel Arc XPU (~6.05 GiB VRAM!)
python scripts\train_moss_lokr.py --dataset D:\my_style_images --trigger sks_style --steps 120 --preset convrot_f12 --out D:\moss-image-cache\outputs\my_style_f12.safetensors --preview-prompt "sks_style, portrait under warm lantern light" --dmd-lora D:\moss-image-cache\models\loras\moss_8step_dmd_lora_latest.safetensors

:: 2. Zero-copy dual-adapter inference: 8-step DMD LoRA + 5.4 MB LoKr simultaneously on Intel Arc XPU
python scripts\generate_moss_xpu.py --prompt "sks_style, portrait under warm lantern light" --width 1024 --height 1024 --steps 6 --cfg 1.0 --lora D:\moss-image-cache\models\loras\moss_8step_dmd_lora_latest.safetensors --lora-strength 0.7 --lokr D:\moss-image-cache\outputs\my_style_f12.safetensors --lokr-strength 1.0
```
