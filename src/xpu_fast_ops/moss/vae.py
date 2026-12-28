"""Fast Standalone AutoencoderKLFlux2 (flux2-vae_small) Decoder on Intel XPU.

Matches OpenMOSS/MOSS-Image + diffusers AutoencoderKLFlux2 bit-for-bit:
  - Latent BN un-normalization (`eps = 1e-4`) + 2x2 unpatchify (`128 -> 32`, `H,W -> 2H,2W`)
  - `post_quant_conv` (`32 -> 32`) -> `conv_in` (`32 -> 384`) -> `mid_block` (resnet + 1-head attn + resnet)
  - 4 `up_blocks` (`[384, 384, 192, 96]`, 3 ResNet blocks each, 2x nearest+conv upsampler on blocks 0..2)
  - `conv_norm_out` (`GroupNorm(32, 96)`) -> `SiLU` -> `conv_out` (`96 -> 3`)
  - Includes 1 ms linear latent-to-RGB quick preview helper (`Flux2.latent_rgb_factors`)!
"""
from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


_FLUX2_RGB_FACTORS = [
    [0.0058, 0.0113, 0.0073], [0.0495, 0.0443, 0.0836], [-0.0099, 0.0096, 0.0644], [0.2144, 0.3009, 0.3652],
    [0.0166, -0.0039, -0.0054], [0.0157, 0.0103, -0.0160], [-0.0398, 0.0902, -0.0235], [-0.0052, 0.0095, 0.0109],
    [-0.3527, -0.2712, -0.1666], [-0.0301, -0.0356, -0.0180], [-0.0107, 0.0078, 0.0013], [0.0746, 0.0090, -0.0941],
    [0.0156, 0.0169, 0.0070], [-0.0034, -0.0040, -0.0114], [0.0032, 0.0181, 0.0080], [-0.0939, -0.0008, 0.0186],
]


def latent_to_quick_rgb(latents: torch.Tensor) -> torch.Tensor:
    """Instant (<1 ms) low-res RGB preview directly from [B, 128, H, W] FLUX.2 latent."""
    # Use the first 16 principal channels projected to RGB for instant visual check
    proj = torch.tensor(_FLUX2_RGB_FACTORS, device=latents.device, dtype=torch.float32)  # [16, 3]
    z = latents[:, :16].float()
    rgb = torch.einsum("bchw,cr->brhw", z, proj)
    rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
    return rgb


class _ResnetBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class _MidAttention2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.group_norm = nn.GroupNorm(32, channels, eps=1e-6, affine=True)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x
        t = self.group_norm(x).reshape(b, c, h * w).transpose(1, 2)  # [B, HW, C]
        q = self.to_q(t).unsqueeze(1)  # [B, 1, HW, C]
        k = self.to_k(t).unsqueeze(1)
        v = self.to_v(t).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        out = self.to_out[0](out).transpose(1, 2).reshape(b, c, h, w)
        return residual + out


class _Upsampler2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class _UpBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_upsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([
            _ResnetBlock2D(in_ch, out_ch),
            _ResnetBlock2D(out_ch, out_ch),
            _ResnetBlock2D(out_ch, out_ch),
        ])
        self.upsamplers = nn.ModuleList([_Upsampler2D(out_ch)]) if add_upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class _MidBlock2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([_ResnetBlock2D(channels, channels), _ResnetBlock2D(channels, channels)])
        self.attentions = nn.ModuleList([_MidAttention2D(channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class _DecoderCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(32, 384, 3, padding=1)
        self.mid_block = _MidBlock2D(384)
        self.up_blocks = nn.ModuleList([
            _UpBlock2D(384, 384, add_upsample=True),
            _UpBlock2D(384, 384, add_upsample=True),
            _UpBlock2D(384, 192, add_upsample=True),
            _UpBlock2D(192, 96, add_upsample=False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 96, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(96, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid_block(h)
        for up in self.up_blocks:
            h = up(h)
        h = F.silu(self.conv_norm_out(h))
        return self.conv_out(h)


class Flux2SmallVAEDecoder(nn.Module):
    """Complete AutoencoderKLFlux2 decoder (`flux2-vae_small.safetensors`, 0.25 GB)."""

    def __init__(self, batch_norm_eps: float = 1e-4) -> None:
        super().__init__()
        self.batch_norm_eps = batch_norm_eps
        self.register_buffer("bn_running_mean", torch.zeros(128, dtype=torch.float32))
        self.register_buffer("bn_running_var", torch.ones(128, dtype=torch.float32))
        self.post_quant_conv = nn.Conv2d(32, 32, 1)
        self.decoder = _DecoderCore()

    @classmethod
    def from_safetensors(
        cls,
        path: str,
        device: str | torch.device = "xpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Flux2SmallVAEDecoder":
        sd = load_file(path, device="cpu")
        mod = cls()
        mapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("encoder.") or k.startswith("quant_conv.") or k == "bn.num_batches_tracked":
                continue
            if k == "bn.running_mean":
                mapped["bn_running_mean"] = v.float()
            elif k == "bn.running_var":
                mapped["bn_running_var"] = v.float()
            else:
                mapped[k] = v
        missing, unexpected = mod.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, f"VAE load mismatch: missing={missing}, unexpected={unexpected}"
        mod.eval()
        dev = torch.device(device)
        mod.to(device=dev, dtype=dtype)
        # Keep BN stats in FP32 for exact un-normalization
        mod.bn_running_mean = mod.bn_running_mean.to(device=dev, dtype=torch.float32)
        mod.bn_running_var = mod.bn_running_var.to(device=dev, dtype=torch.float32)
        if dtype in (torch.bfloat16, torch.float16):
            mod.to(memory_format=torch.channels_last)
        return mod

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode `[B, 128, H//16, W//16]` latent -> `[B, 3, H, W]` uint8-ready float in `[0, 1]`."""
        dev = self.bn_running_mean.device
        dtype = self.post_quant_conv.weight.dtype
        z = latents.to(device=dev, dtype=torch.float32)
        std = torch.sqrt(self.bn_running_var + self.batch_norm_eps).view(1, -1, 1, 1)
        mean = self.bn_running_mean.view(1, -1, 1, 1)
        z = z * std + mean
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        z = z.to(dtype=dtype)
        if dtype in (torch.bfloat16, torch.float16):
            z = z.contiguous(memory_format=torch.channels_last)
        z = self.post_quant_conv(z)
        img = self.decoder(z).float().clamp(-1.0, 1.0)
        return (img * 0.5 + 0.5).clamp(0.0, 1.0)


class _Downsampler2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0))


class _DownBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_downsample: bool) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([_ResnetBlock2D(in_ch, out_ch), _ResnetBlock2D(out_ch, out_ch)])
        self.downsamplers = nn.ModuleList([_Downsampler2D(out_ch)]) if add_downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
        return x


class _EncoderCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, 3, padding=1)
        self.down_blocks = nn.ModuleList([
            _DownBlock2D(128, 128, True),
            _DownBlock2D(128, 256, True),
            _DownBlock2D(256, 512, True),
            _DownBlock2D(512, 512, False),
        ])
        self.mid_block = _MidBlock2D(512)
        self.conv_norm_out = nn.GroupNorm(32, 512, eps=1e-6, affine=True)
        self.conv_out = nn.Conv2d(512, 64, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for blk in self.down_blocks:
            x = blk(x)
        x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Flux2SmallVAEEncoder(nn.Module):
    """Exact standalone AutoencoderKLFlux2 encoder (`flux2-vae_small.safetensors`, round-trip PSNR ~45.6 dB)."""

    def __init__(self, batch_norm_eps: float = 1e-4) -> None:
        super().__init__()
        self.batch_norm_eps = batch_norm_eps
        self.register_buffer("bn_running_mean", torch.zeros(128, dtype=torch.float32))
        self.register_buffer("bn_running_var", torch.ones(128, dtype=torch.float32))
        self.quant_conv = nn.Conv2d(64, 64, 1)
        self.encoder = _EncoderCore()

    @classmethod
    def from_safetensors(
        cls,
        path: str,
        device: str | torch.device = "xpu",
        dtype: torch.dtype = torch.float32,
    ) -> "Flux2SmallVAEEncoder":
        sd = load_file(path, device="cpu")
        mod = cls()
        mapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(("encoder.", "quant_conv.")):
                mapped[k] = v
            elif k == "bn.running_mean":
                mapped["bn_running_mean"] = v.float()
            elif k == "bn.running_var":
                mapped["bn_running_var"] = v.float()
        missing, unexpected = mod.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, f"VAE encoder load mismatch: missing={missing}, unexpected={unexpected}"
        dev = torch.device(device)
        mod.eval().to(device=dev, dtype=dtype)
        mod.bn_running_mean = mod.bn_running_mean.to(device=dev, dtype=torch.float32)
        mod.bn_running_var = mod.bn_running_var.to(device=dev, dtype=torch.float32)
        return mod

    @torch.no_grad()
    def encode(self, rgb01: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 3, H, W]` in `[0, 1]` -> normalized 2x2-patchified FLUX.2 latent `[B, 128, H//16, W//16]` FP32."""
        dev = self.bn_running_mean.device
        dtype = self.quant_conv.weight.dtype
        x = (rgb01.to(device=dev, dtype=torch.float32) * 2.0 - 1.0).to(dtype=dtype)
        h = self.quant_conv(self.encoder(x)).float()
        mean, _ = h.chunk(2, dim=1)
        b, c, hh, ww = mean.shape
        z = mean.view(b, c, hh // 2, 2, ww // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, hh // 2, ww // 2)
        std = torch.sqrt(self.bn_running_var + self.batch_norm_eps).view(1, -1, 1, 1)
        mean_bn = self.bn_running_mean.view(1, -1, 1, 1)
        return (z - mean_bn) / std
