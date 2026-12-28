# xpu-fast-ops 中文快速上手

面向 Intel Arc 的图像生成与 LoKr 训练工具。核显与 CPU 共用系统内存，运行前请给模型加载和系统进程留出余量。

[下载 v0.5.0](https://github.com/chaster987/xpu-fast-ops/releases/tag/v0.5.0) · [版本变化](releases.md) · [样图](../README.md#moss-image-5b-benchmarks) · [反馈问题](https://github.com/chaster987/xpu-fast-ops/issues)

## 选择入口

| 你想做什么 | 从哪里开始 |
| --- | --- |
| 让现有 ComfyUI 工作流调用 XPU INT8 算子 | 先看下面的插件安装。插件在后台注册算子，画布上不会新增模型节点。 |
| 用 MOSS-Image 5B 或 Krea 2 12B 出图 | 在独立 Python 环境里按第 1、2 节运行。 |
| 训练 MOSS 风格适配器，再与 DMD LoRA 叠加 | 准备好 MOSS 权重后按第 3 节运行。 |

**预编译包适用范围**　Windows x64、Arc B390 核显（Xe3，`ptl-h`）、CPython 3.11、PyTorch `2.16.0+xpu`。验证机为 Windows 11、32 GB 系统内存。其他设备、Python 或 PyTorch 版本请按目标重新编译。欢迎独显用户提交实测数据。

## 插件安装与升级

1. 下载 `xpu-fast-ops-0.5.0-win-x64-py311-b390.zip` 和 `SHA256SUMS.txt`。在下载目录运行下列命令，核对同名文件的摘要。GitHub 自动生成的 Source code 只含源码。
2. 关闭 ComfyUI。如果已有 `krea2-intel-xpu` 或 `xpu-fast-ops`，先把旧版整个文件夹移到 `custom_nodes` 外备份。解压后应能直接找到 `ComfyUI\custom_nodes\xpu-fast-ops\__init__.py`。只保留一份插件。
3. 使用下文的环境检查确认 ComfyUI 自己使用的 Python 和扩展匹配。重启后查看 `[xpu-fast-ops] Active` 与 `sycl_ext=True`。前者表示注册或补丁生效，后者表示成功载入原生扩展。具体算子是否命中还取决于工作流和张量形状。
4. 如需临时关闭，在启动 ComfyUI 的同一窗口执行 `set "XPU_FAST_OPS_ENABLE=0"` 再启动。回滚时关闭 ComfyUI，把新版移出插件目录，放回备份。

```cmd
certutil -hashfile xpu-fast-ops-0.5.0-win-x64-py311-b390.zip SHA256
```

Git 用户可以在工作区干净时执行 `git pull --ff-only`。旧导入 `krea2_intel_xpu`、旧配置 `KREA2_XPU_*` 和后端 ID `xpu_krea2` 继续有效。同名开关以 `XPU_FAST_OPS_*` 为先。新扩展位置为 `src\xpu_fast_ops\_krea2_xpu_sycl.pyd`。只更新源码时，加载器仍会探测旧包目录下的同名文件。

## 1. 检查运行环境

压缩包包含项目代码和原生扩展。显卡驱动、Python、PyTorch XPU、oneDNN 运行库和模型需另行准备。实测使用 oneDNN 3.11.2 和 Triton-XPU 3.9.1。Triton 编译需要 VS 2022 C++ Build Tools。找不到 `dnnl.dll` 时，把 `XPU_FAST_OPS_ONEDNN_DIR` 设为该 DLL 所在目录。

在解压后的项目根目录打开 **cmd.exe**，按实际环境修改以下盘符和路径。若环境由 uv 管理，可用 `uv pip install` 代替 `python -m pip install`。先确认已安装匹配的 PyTorch XPU，再安装辅助依赖。

```cmd
set "KREA2_VENV=D:\krea2-xpu-env"
set "KREA2_CACHE_DIR=D:\krea2-xpu-cache"
set "MOSS_CACHE_DIR=D:\moss-image-cache"
call scripts\activate_xpu_env.cmd
python -m pip install numpy Pillow safetensors einops "tokenizers>=1.0,<2" pytest
python -c "import torch,xpu_fast_ops as x; print(torch.__version__,torch.xpu.get_device_name()); print(x.get_xpu_bridge_config()); assert x.load_sycl_ext() is not None"
python -m pytest -q tests
```

如果扩展检查失败，先核对 Python 位数、PyTorch 版本和 oneDNN 路径。插件的 `auto` 模式可走备用后端，独立 MOSS 路径需要原生扩展。自行编译时，安装 Intel oneAPI 和 VS 2022，设置 `KREA2_AOT_DEVICE` 为目标架构，运行 `scripts\build_sycl_ext_win.cmd`。编译与推理分开开窗口，避免 SYCL 运行库冲突。

## 2. 生成第一张图

**MOSS-Image 5B**　下载器提供 DiT、文本编码器和 VAE，还需单独准备 [Qwen3.5 分词器](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/tokenizer.json)。下列命令面向新目录，已经有文件时跳过相应下载。请先阅读模型发布页的使用条件。

```cmd
python scripts\download_moss_weights.py --te int8
curl.exe -fL --create-dirs -o "%MOSS_CACHE_DIR%\models\qwen3.5_tokenizer\tokenizer.json" https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/tokenizer.json
python scripts\generate_moss_xpu.py --prompt "A red tram at sunset" --steps 25 --cfg 3 --out tram.png
```

用 [DMD LoRA](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/tree/main) 跑六步时，单独下载适配器，保持同一命令窗口。

```cmd
set "DMD=%MOSS_CACHE_DIR%\models\loras\moss_8step_dmd_lora_latest.safetensors"
curl.exe -fL --create-dirs -o "%DMD%" https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/resolve/main/lora_latest.safetensors
python scripts\generate_moss_xpu.py --prompt "A red tram at sunset" --width 1024 --height 1024 --steps 6 --cfg 1 --lora "%DMD%" --lora-strength 0.7 --out tram-6.png
```

**Krea 2 12B**　该模型使用独立权重和分词器。连续出图可使用 [Krea2-Session.cmd](../scripts/Krea2-Session.cmd)。

```cmd
python scripts\download_krea2_weights.py --mode full
python scripts\download_krea2_weights.py --mode vae
python scripts\download_krea2_weights.py --mode te
python scripts\generate_krea2_b390.py --prompt "A red fox in snow" --width 1536 --height 1024 --steps 6 --seed 42 --out fox.png
```

## 3. 训练和叠加 MOSS LoKr

先用合成样本跑十步，确认能写出适配器。仍需第 2 节的 MOSS 基础权重和分词器。换自己的数据时，用 `--dataset "D:\my_style_images" --trigger sks_style` 替换 `--synthetic-smoke`，使用独立输出文件。每张图片可以配同名 `.txt` 描述。十步只用于检查训练流程。

```cmd
set "LOKR=%MOSS_CACHE_DIR%\outputs\smoke-f12.safetensors"
python scripts\train_moss_lokr.py --device xpu --synthetic-smoke --size 512 --steps 10 --preset convrot_f12 --out "%LOKR%"
python scripts\generate_moss_xpu.py --prompt "sks_style, a red tram at sunset" --steps 6 --cfg 1 --lora "%DMD%" --lora-strength 0.7 --lokr "%LOKR%" --lokr-strength 1 --out tram-lokr.png
```

## 怎么对比耗时

| B390 实测 | 计时口径 |
| --- | --- |
| MOSS 1024×1024，DMD LoRA 0.7，CFG 1，六步，样例 7.67 秒 | 仅去噪和 BF16 VAE。加载、文本编码和保存图像另计。[样图与分项](../README.md#moss-image-5b-benchmarks) |
| Krea 2 1536×1024，六步，首张 48.29 秒，重复请求 27.04 秒 | 首张从进程启动计至保存，热请求复用文本缓存。[复现实验](P1-B390.md) |
| MOSS LoKr 512×512，BF16，十步，训练循环 XPU 峰值 6.05 GiB | 首步 14.04 秒，第 2–10 步约 5.46 秒/步。峰值仅计 PyTorch 在 XPU 上的分配。120 步对照在另一台 T4 上完成。[记录](../benchmarks/convrot_lokr_b390_colab.json) |

反馈时请附 GPU 型号、驱动、内存、系统、PyTorch 版本、扩展状态、模型和采样参数，分开写加载、去噪、VAE 和整次请求的时间。提交前去掉个人路径和令牌。
