"""Local 2D ResNet audio-to-score frame encoder (no global RNN).

Design choices
--------------
1. Strictly local temporal receptive field (~1.5 s at time_downsample=2):
   Removing the BiGRU prevents the network from averaging notes across a 15-60 s
   clip and collapsing every frame to the global piece key.
2. Per-frame normalization over (C_per_group, F) only:
   Each time frame t is normalized independently without mixing across time T,
   preventing duration-dependent normalization shift and future-frame leakage.
3. Exact padding invariance across strides:
   Explicit temporal masking zeroes padded frames (t >= length) after every
   convolution/norm, and strided shortcuts use 1x1 strided convs rather than
   ceil-mode pooling so odd/even lengths remain bit-identical across batch padding.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn

Stride2D = Tuple[int, int]


def _make_time_mask(lengths: torch.Tensor, max_t: int, device: torch.device) -> torch.Tensor:
    """Return float mask (B, 1, 1, T) with 1.0 for t < length and 0.0 for padding."""
    t_idx = torch.arange(max_t, device=device).unsqueeze(0)
    return (t_idx < lengths.to(device).unsqueeze(1)).float().view(-1, 1, 1, max_t)


def _downsample_lengths(lengths: torch.Tensor, time_stride: int) -> torch.Tensor:
    """Valid frame count after kernel=3, padding=1, stride=time_stride."""
    if time_stride == 1:
        return lengths
    return (lengths + (time_stride - 1)) // time_stride


class PerFrameGroupNorm(nn.Module):
    """GroupNorm over (C_per_group, F) independently per frame t, zeroing padded frames."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError(f"num_channels={num_channels} must be divisible by num_groups={num_groups}")
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, ch, freq, t_len = x.shape
        grouped = x.view(bsz, self.num_groups, ch // self.num_groups, freq, t_len)
        mean = grouped.mean(dim=(2, 3), keepdim=True)
        var = grouped.var(dim=(2, 3), unbiased=False, keepdim=True)
        normed = (grouped - mean) / torch.sqrt(var + self.eps)
        out = normed.view(bsz, ch, freq, t_len) * self.weight + self.bias
        return out * mask


class ResidualBlock2D(nn.Module):
    """Basic 2-conv 2D residual block with per-frame norm and explicit padding masks."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Stride2D = (1, 1),
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.stride_t = stride[1]
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = PerFrameGroupNorm(norm_groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = PerFrameGroupNorm(norm_groups, out_ch)
        self.relu = nn.ReLU(inplace=True)

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut_conv: nn.Module | None = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, stride=stride, bias=False
            )
            self.shortcut_norm: PerFrameGroupNorm | None = PerFrameGroupNorm(norm_groups, out_ch)
        else:
            self.shortcut_conv = None
            self.shortcut_norm = None

    def forward(self, x: torch.Tensor, mask_in: torch.Tensor, mask_out: torch.Tensor) -> torch.Tensor:
        identity = x
        if self.shortcut_conv is not None and self.shortcut_norm is not None:
            identity = self.shortcut_norm(self.shortcut_conv(x), mask_out)
        else:
            identity = identity * mask_out

        out = self.relu(self.norm1(self.conv1(x), mask_out))
        out = self.norm2(self.conv2(out), mask_out)
        return self.relu(out + identity)


class ResNetAligner(nn.Module):
    """Local 2D ResNet mapping log-CQT `(B, N, F)` to frame chroma probabilities `(B, N', C)`."""

    def __init__(
        self,
        num_classes: int = 12,
        channels: Sequence[int] = (32, 64, 128, 128),
        blocks_per_layer: Sequence[int] = (2, 2, 2, 2),
        time_downsample: int = 2,
        freq_bands_out: int = 4,
        head_dim: int = 128,
        dropout: float = 0.2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if len(channels) != len(blocks_per_layer):
            raise ValueError("channels and blocks_per_layer must have the same length.")
        if time_downsample not in (1, 2):
            raise ValueError(f"time_downsample must be 1 or 2, got {time_downsample}")

        self.config = {
            "num_classes": int(num_classes),
            "channels": [int(c) for c in channels],
            "blocks_per_layer": [int(b) for b in blocks_per_layer],
            "time_downsample": int(time_downsample),
            "freq_bands_out": int(freq_bands_out),
            "head_dim": int(head_dim),
            "dropout": float(dropout),
            "norm_groups": int(norm_groups),
        }

        strides: Tuple[Stride2D, ...] = ((2, time_downsample),) + ((2, 1),) * (len(channels) - 1)
        self.stage_time_strides = [s[1] for s in strides]

        self.stem_conv = nn.Conv2d(1, channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_norm = PerFrameGroupNorm(norm_groups, channels[0])
        self.relu = nn.ReLU(inplace=True)

        self.stages = nn.ModuleList()
        in_ch = channels[0]
        for out_ch, n_blocks, stride in zip(channels, blocks_per_layer, strides):
            blocks = nn.ModuleList()
            for idx in range(n_blocks):
                block_stride = stride if idx == 0 else (1, 1)
                blocks.append(ResidualBlock2D(in_ch, out_ch, stride=block_stride, norm_groups=norm_groups))
                in_ch = out_ch
            self.stages.append(blocks)

        self.freq_pool = nn.AdaptiveAvgPool2d((freq_bands_out, None))
        in_feat = channels[-1] * freq_bands_out
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feat, head_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_dim, num_classes),
        )

    def forward(
        self,
        audio_feats: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning `(probs, out_lengths)` with padded frames zeroed."""
        bsz, n_frames, _ = audio_feats.shape
        if lengths is None:
            lengths = torch.full((bsz,), n_frames, dtype=torch.long, device=audio_feats.device)
        else:
            lengths = lengths.to(dtype=torch.long, device=audio_feats.device)

        x = audio_feats.transpose(1, 2).unsqueeze(1)  # (B, 1, F, N)
        cur_lens = lengths
        cur_mask = _make_time_mask(cur_lens, x.shape[-1], x.device)
        x = self.relu(self.stem_norm(self.stem_conv(x * cur_mask), cur_mask))

        for stage, st in zip(self.stages, self.stage_time_strides):
            next_lens = _downsample_lengths(cur_lens, st)
            for idx, block in enumerate(stage):
                mask_in = cur_mask
                if idx == 0 and st > 1:
                    next_t = (x.shape[-1] + (st - 1)) // st
                    cur_mask = _make_time_mask(next_lens, next_t, x.device)
                    cur_lens = next_lens
                x = block(x, mask_in, cur_mask)

        x = self.freq_pool(x) * cur_mask  # (B, C, freq_bands_out, T')
        bsz, ch, freq_out, t_out = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(bsz, t_out, ch * freq_out)

        probs = torch.sigmoid(self.head(x))
        frame_mask = cur_mask.squeeze(1).squeeze(1).unsqueeze(-1)  # (B, T', 1)
        probs = probs * frame_mask
        return probs, cur_lens.clamp(max=t_out).to(torch.int32)
