"""From-scratch CNN architectures and losses for Mahjong Soul tile & board recognition.

All weights are initialized from scratch (Kaiming normal). No pretrained backbones or
external model zoos are imported or used. PyTorch is imported lazily inside factory
functions so this module can be imported cleanly in environments without `torch`.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, Optional, Tuple

from .constants import (
    CLASSIFIER_CLASSES,
    DEFAULT_TILE_BLOCK_TYPE,
    DEFAULT_TILE_DROPOUT_LIGHTWEIGHT,
    DEFAULT_TILE_DROPOUT_STANDARD,
    DEFAULT_TILE_WIDTH_MULT,
    LOCATOR_BASE_CHANNELS,
    LOCATOR_FPN_CHANNELS,
    TILE_CLASSES,
    TILE_INPUT_SIZE,
    VALID_TILE_BLOCK_TYPES,
)


def _make_divisible(val: float, divisor: int = 8) -> int:
    rounded = max(divisor, int(round(val / divisor)) * divisor)
    return rounded


def _resolve_tile_cnn_config(
    width_mult: float = DEFAULT_TILE_WIDTH_MULT,
    block_type: str = DEFAULT_TILE_BLOCK_TYPE,
) -> Tuple[float, str, Tuple[int, ...]]:
    """Validate TileCNN width_mult/block_type and compute channel tuple."""
    if (
        isinstance(width_mult, bool)
        or not isinstance(width_mult, (int, float))
        or not math.isfinite(float(width_mult))
        or float(width_mult) <= 0.0
    ):
        raise ValueError(
            f"width_mult must be a finite number > 0 (got {width_mult!r})."
        )
    wm = float(width_mult)

    if not isinstance(block_type, str) or not block_type.strip():
        raise ValueError(
            f"block_type must be one of {', '.join(VALID_TILE_BLOCK_TYPES)} (got {block_type!r})."
        )
    bt = block_type.strip().lower()
    if bt not in VALID_TILE_BLOCK_TYPES:
        raise ValueError(
            f"block_type must be one of {', '.join(VALID_TILE_BLOCK_TYPES)} (got {block_type!r})."
        )

    if bt == "dwsep":
        # (c_stem1, c1, c2, c3, c4)
        base_channels: Tuple[int, ...] = (32, 64, 128, 256, 384)
    else:
        # (c_stem1, c_stem2, c1, c2, c3, c4)
        base_channels = (32, 48, 64, 128, 256, 384)
    if wm == 1.0:
        channels = base_channels
    else:
        channels = tuple(_make_divisible(c * wm, 8) for c in base_channels)
    return wm, bt, channels


def resolve_tile_dropout(
    width_mult: float = DEFAULT_TILE_WIDTH_MULT,
    block_type: str = DEFAULT_TILE_BLOCK_TYPE,
    dropout: Optional[float] = None,
) -> float:
    """Resolve TileCNN classifier dropout (0.1 for lightweight/dwsep, 0.3 for legacy standard)."""
    wm, bt, _ = _resolve_tile_cnn_config(width_mult=width_mult, block_type=block_type)
    if dropout is None:
        return (
            DEFAULT_TILE_DROPOUT_LIGHTWEIGHT
            if (bt == "dwsep" or wm <= 0.5)
            else DEFAULT_TILE_DROPOUT_STANDARD
        )
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(float(dropout))
        or float(dropout) < 0.0
        or float(dropout) >= 1.0
    ):
        raise ValueError(
            f"dropout must be a finite number in [0.0, 1.0) (got {dropout!r})."
        )
    return float(dropout)


def describe_tile_cnn_architecture(
    num_classes: int = len(CLASSIFIER_CLASSES),
    width_mult: float = DEFAULT_TILE_WIDTH_MULT,
    block_type: str = DEFAULT_TILE_BLOCK_TYPE,
    input_size: int = TILE_INPUT_SIZE,
) -> Dict[str, Any]:
    """Compute exact pure-Python parameter, layer, MAC, and FLOP metrics for MahjongTileCNN."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1 (got {num_classes!r}).")
    if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size < 1:
        raise ValueError(f"input_size must be an integer >= 1 (got {input_size!r}).")

    wm, bt, channels = _resolve_tile_cnn_config(width_mult=width_mult, block_type=block_type)

    params = 0
    total_macs = 0
    conv_layers = 0
    h = int(input_size)
    w = int(input_size)

    def _add_conv(
        h_in: int,
        w_in: int,
        in_ch: int,
        out_ch: int,
        k: int,
        stride: int,
        groups: int = 1,
    ) -> Tuple[int, int]:
        nonlocal params, total_macs, conv_layers
        pad = k // 2
        h_out = (h_in + 2 * pad - k) // stride + 1
        w_out = (w_in + 2 * pad - k) // stride + 1
        weight_elems = out_ch * (in_ch // groups) * k * k
        params += weight_elems
        total_macs += h_out * w_out * weight_elems
        conv_layers += 1
        return h_out, w_out

    def _add_bn(ch: int) -> None:
        nonlocal params
        params += 2 * ch

    if bt == "dwsep":
        c_stem1, c1, c2, c3, c4 = channels
        # Stem: 1-layer dense 3x3 stride-2 (64x64 -> 32x32)
        h, w = _add_conv(h, w, 3, c_stem1, k=3, stride=2)
        _add_bn(c_stem1)

        # Stages 1..4: MobileNetV2-style Linear-Bottleneck InvertedResidual (expand_ratio=2, depths=(1,1,2,2))
        expand_ratio = 2
        block_specs = (
            (c_stem1, c1, 1),
            (c1, c2, 2),
            (c2, c3, 2),
            (c3, c3, 1),
            (c3, c4, 2),
            (c4, c4, 1),
        )
        for in_ch, out_ch, stride in block_specs:
            h_in, w_in = h, w
            mid_ch = _make_divisible(in_ch * expand_ratio, 8)
            # expand 1x1
            h, w = _add_conv(h_in, w_in, in_ch, mid_ch, k=1, stride=1)
            _add_bn(mid_ch)
            # depthwise 3x3
            h, w = _add_conv(h, w, mid_ch, mid_ch, k=3, stride=stride, groups=mid_ch)
            _add_bn(mid_ch)
            # linear project 1x1
            h, w = _add_conv(h, w, mid_ch, out_ch, k=1, stride=1)
            _add_bn(out_ch)
            if stride != 1 or in_ch != out_ch:
                _add_conv(h_in, w_in, in_ch, out_ch, k=1, stride=stride)
                _add_bn(out_ch)
    else:
        c_stem1, c_stem2, c1, c2, c3, c4 = channels
        # Stem: 64x64 -> 64x64 -> 32x32
        h, w = _add_conv(h, w, 3, c_stem1, k=3, stride=1)
        _add_bn(c_stem1)
        h, w = _add_conv(h, w, c_stem1, c_stem2, k=3, stride=2)
        _add_bn(c_stem2)

        # Stages 1..4
        block_specs = (
            (c_stem2, c1, 1),
            (c1, c1, 1),
            (c1, c2, 2),
            (c2, c2, 1),
            (c2, c3, 2),
            (c3, c3, 1),
            (c3, c4, 2),
            (c4, c4, 1),
        )
        for in_ch, out_ch, stride in block_specs:
            h_in, w_in = h, w
            h, w = _add_conv(h_in, w_in, in_ch, out_ch, k=3, stride=stride)
            _add_bn(out_ch)
            h, w = _add_conv(h, w, out_ch, out_ch, k=3, stride=1)
            _add_bn(out_ch)
            if stride != 1 or in_ch != out_ch:
                _add_conv(h_in, w_in, in_ch, out_ch, k=1, stride=stride)
                _add_bn(out_ch)

    # Classifier FC head (after AvgPool2d(4) -> 1x1)
    params += c4 * num_classes + num_classes
    total_macs += c4 * num_classes
    total_flops = 2 * total_macs
    approx_onnx_fp32_mb = round((params * 4) / (1024 * 1024), 4)

    return {
        "width_mult": wm,
        "block_type": bt,
        "channels": channels,
        "params": params,
        "conv_layers": conv_layers,
        "total_macs": total_macs,
        "total_flops": total_flops,
        "approx_onnx_fp32_mb": approx_onnx_fp32_mb,
    }


def _make_batchnorm2d(num_features: int):
    """Build a single-pass, compile-fusable `nn.BatchNorm2d` safe for `torch_tpu` + BF16.

    In Colab's `torch_tpu` (`PrivateUse1` TPU backend), C++ `F.batch_norm(..., training=True)`
    leaves `running_mean` and `running_var` frozen at their initial 0/1 values while still
    recording their tensor version counters for backward. Moreover, calling `F.batch_norm`
    separately after manual running-stat EMA duplicates both the FP32 cast and the spatial
    mean/variance reductions across all 22-25 BN layers and prevents XLA/compile fusion.

    On `device.type == "tpu"`, we compute BatchNorm in a single FP32 pass using pure
    elementary ops (`mean`, `rsqrt`, affine scale/bias) under `_disable_autocast_ctx`,
    reusing the exact same batch mean/variance for unbiased EMA running-stat updates and
    casting the normalized output back to `input.dtype` (preserving BF16 downstream). All
    other devices (`cpu`, `cuda`, `xla`) and CPU ONNX export delegate directly to
    `nn.BatchNorm2d.forward`.
    """
    import torch
    import torch.nn as nn

    class _TpuSafeBatchNorm2d(nn.BatchNorm2d):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            if input.device.type != "tpu":
                return super().forward(input)

            self._check_input_dim(input)
            orig_dtype = input.dtype
            low_prec = orig_dtype in (torch.bfloat16, torch.float16)
            use_batch_stats = self.training or (
                self.running_mean is None and self.running_var is None
            )

            with _disable_autocast_ctx(torch, input.device.type):
                xf = input.float() if low_prec else input
                if use_batch_stats:
                    b_mean = xf.mean(dim=(0, 2, 3))
                    diff = xf - b_mean.view(1, -1, 1, 1)
                    b_var_biased = (diff * diff).mean(dim=(0, 2, 3))
                    inv_std = torch.rsqrt(b_var_biased + self.eps)
                    out = diff * inv_std.view(1, -1, 1, 1)

                    if (
                        self.training
                        and self.track_running_stats
                        and self.running_mean is not None
                        and self.running_var is not None
                    ):
                        n_elem = int(input.shape[0]) * int(input.shape[2]) * int(input.shape[3])
                        if n_elem > 1:
                            with torch.no_grad():
                                b_var_unbiased = b_var_biased.detach() * (
                                    float(n_elem) / float(n_elem - 1)
                                )
                                if self.momentum is None:
                                    if self.num_batches_tracked is not None:
                                        self.num_batches_tracked.add_(1)
                                        eaf = 1.0 / float(self.num_batches_tracked.item())
                                    else:
                                        eaf = 0.1
                                else:
                                    eaf = float(self.momentum)
                                rm_val = (
                                    b_mean.detach().to(dtype=self.running_mean.dtype)
                                    if b_mean.dtype != self.running_mean.dtype
                                    else b_mean.detach()
                                )
                                rv_val = (
                                    b_var_unbiased.to(dtype=self.running_var.dtype)
                                    if b_var_unbiased.dtype != self.running_var.dtype
                                    else b_var_unbiased
                                )
                                self.running_mean.mul_(1.0 - eaf).add_(rm_val, alpha=eaf)
                                self.running_var.mul_(1.0 - eaf).add_(rv_val, alpha=eaf)
                else:
                    rm = (
                        self.running_mean.float()
                        if self.running_mean.dtype != torch.float32
                        else self.running_mean
                    )
                    rv = (
                        self.running_var.float()
                        if self.running_var.dtype != torch.float32
                        else self.running_var
                    )
                    out = (xf - rm.view(1, -1, 1, 1)) * torch.rsqrt(
                        rv.view(1, -1, 1, 1) + self.eps
                    )

                if self.weight is not None:
                    w = (
                        self.weight.float()
                        if self.weight.dtype != torch.float32
                        else self.weight
                    )
                    out = out * w.view(1, -1, 1, 1)
                if self.bias is not None:
                    b = (
                        self.bias.float()
                        if self.bias.dtype != torch.float32
                        else self.bias
                    )
                    out = out + b.view(1, -1, 1, 1)

            return out.to(dtype=orig_dtype) if low_prec else out

    return _TpuSafeBatchNorm2d(num_features)


def _masked_smooth_l1_sum(torch_mod, pred, target, mask):
    """Static-shape masked Smooth-L1 (`beta=1.0`) sum compatible with `torch_tpu`.

    `torch_tpu` lacks `aten::smooth_l1_loss.out`, so we express Huber/Smooth-L1 (`beta=1.0`)
    via elementary tensor ops (`where`, `abs`, `*`, `-`, `sum`) with identical forward/grad.
    """
    diff = (pred - target) * mask
    abs_diff = diff.abs()
    return torch_mod.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5).sum()


def create_tile_cnn(
    num_classes: int = len(CLASSIFIER_CLASSES),
    width_mult: float = DEFAULT_TILE_WIDTH_MULT,
    dropout: Optional[float] = None,
    block_type: str = DEFAULT_TILE_BLOCK_TYPE,
):
    """Build a from-scratch 64x64 -> 38-class residual tile classifier (`nn.Module`)."""
    import torch
    import torch.nn as nn

    wm, bt, channels = _resolve_tile_cnn_config(width_mult=width_mult, block_type=block_type)
    resolved_dropout = resolve_tile_dropout(
        width_mult=wm, block_type=bt, dropout=dropout
    )

    class _ConvBNReLU(nn.Sequential):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                _make_batchnorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

    class _ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = _make_batchnorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(
                out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = _make_batchnorm2d(out_ch)
            if stride != 1 or in_ch != out_ch:
                self.shortcut: nn.Module = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    _make_batchnorm2d(out_ch),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = self.shortcut(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    class _InvertedResidualBlock(nn.Module):
        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            stride: int = 1,
            expand_ratio: int = 2,
        ) -> None:
            super().__init__()
            mid_ch = _make_divisible(in_ch * expand_ratio, 8)
            self.expand = nn.Sequential(
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, stride=1, padding=0, bias=False),
                _make_batchnorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )
            self.dw = nn.Sequential(
                nn.Conv2d(
                    mid_ch,
                    mid_ch,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=mid_ch,
                    bias=False,
                ),
                _make_batchnorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )
            self.project = nn.Sequential(
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                _make_batchnorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch:
                self.shortcut: nn.Module = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    _make_batchnorm2d(out_ch),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.project(self.dw(self.expand(x))) + self.shortcut(x)

    class _MahjongTileCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.width_mult = wm
            self.block_type = bt
            self.channels = channels
            self.dropout = resolved_dropout

            if bt == "dwsep":
                c_stem1, c1, c2, c3, c4 = channels
                # 64x64 -> 32x32
                self.stem = nn.Sequential(_ConvBNReLU(3, c_stem1, stride=2))
                # 32x32 -> 32x32 -> 16x16 -> 8x8 -> 4x4
                self.stage1 = nn.Sequential(
                    _InvertedResidualBlock(c_stem1, c1, stride=1, expand_ratio=2)
                )
                self.stage2 = nn.Sequential(
                    _InvertedResidualBlock(c1, c2, stride=2, expand_ratio=2)
                )
                self.stage3 = nn.Sequential(
                    _InvertedResidualBlock(c2, c3, stride=2, expand_ratio=2),
                    _InvertedResidualBlock(c3, c3, stride=1, expand_ratio=2),
                )
                self.stage4 = nn.Sequential(
                    _InvertedResidualBlock(c3, c4, stride=2, expand_ratio=2),
                    _InvertedResidualBlock(c4, c4, stride=1, expand_ratio=2),
                )
            else:
                c_stem1, c_stem2, c1, c2, c3, c4 = channels
                # 64x64 -> 64x64 -> 32x32
                self.stem = nn.Sequential(
                    _ConvBNReLU(3, c_stem1, stride=1),
                    _ConvBNReLU(c_stem1, c_stem2, stride=2),
                )
                # 32x32 -> 32x32 -> 16x16 -> 8x8 -> 4x4
                self.stage1 = nn.Sequential(
                    _ResBlock(c_stem2, c1, stride=1), _ResBlock(c1, c1, stride=1)
                )
                self.stage2 = nn.Sequential(
                    _ResBlock(c1, c2, stride=2), _ResBlock(c2, c2, stride=1)
                )
                self.stage3 = nn.Sequential(
                    _ResBlock(c2, c3, stride=2), _ResBlock(c3, c3, stride=1)
                )
                self.stage4 = nn.Sequential(
                    _ResBlock(c3, c4, stride=2), _ResBlock(c4, c4, stride=1)
                )

            # Fixed AvgPool2d(4) for clean ONNX + cv2.dnn compatibility
            self.pool = nn.AvgPool2d(kernel_size=4)
            self.flatten = nn.Flatten(1)
            self.drop = (
                nn.Dropout(p=resolved_dropout)
                if resolved_dropout > 0.0
                else nn.Identity()
            )
            self.fc = nn.Linear(c4, int(num_classes))

            self._init_from_scratch()

        def _init_from_scratch(self) -> None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            x = self.pool(x)
            x = self.flatten(x)
            x = self.drop(x)
            return self.fc(x)

    return _MahjongTileCNN()


def create_detector_cnn(
    num_classes: int = len(TILE_CLASSES),
    base_channels: int = 32,
):
    """Build a from-scratch 640x640 CenterNet-FPN board detector (`nn.Module`)."""
    import torch
    import torch.nn as nn

    class _ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = _make_batchnorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(
                out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = _make_batchnorm2d(out_ch)
            if stride != 1 or in_ch != out_ch:
                self.shortcut: nn.Module = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    _make_batchnorm2d(out_ch),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = self.shortcut(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    class _MahjongDetectorCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            bc = int(base_channels)
            c2_ch = bc * 2  # 64 when bc=32
            c3_ch = bc * 4  # 128
            c4_ch = bc * 6  # 192
            c5_ch = bc * 8  # 256
            fpn_ch = bc * 3  # 96

            # 640 -> 320
            self.stem = nn.Sequential(
                nn.Conv2d(3, bc, kernel_size=3, stride=2, padding=1, bias=False),
                _make_batchnorm2d(bc),
                nn.ReLU(inplace=True),
                nn.Conv2d(bc, bc, kernel_size=3, stride=1, padding=1, bias=False),
                _make_batchnorm2d(bc),
                nn.ReLU(inplace=True),
            )
            # C2 (s=4, 160), C3 (s=8, 80), C4 (s=16, 40), C5 (s=32, 20)
            self.c2 = nn.Sequential(_ResBlock(bc, c2_ch, stride=2), _ResBlock(c2_ch, c2_ch, stride=1))
            self.c3 = nn.Sequential(_ResBlock(c2_ch, c3_ch, stride=2), _ResBlock(c3_ch, c3_ch, stride=1))
            self.c4 = nn.Sequential(_ResBlock(c3_ch, c4_ch, stride=2), _ResBlock(c4_ch, c4_ch, stride=1))
            self.c5 = nn.Sequential(_ResBlock(c4_ch, c5_ch, stride=2), _ResBlock(c5_ch, c5_ch, stride=1))

            self.lat5 = nn.Conv2d(c5_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat4 = nn.Conv2d(c4_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat3 = nn.Conv2d(c3_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat2 = nn.Conv2d(c2_ch, fpn_ch, kernel_size=1, bias=False)

            self.up = nn.Upsample(scale_factor=2, mode="nearest")

            self.smooth4 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            self.smooth3 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            self.smooth2 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )

            self.hm_head = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_ch, 1, kernel_size=1, bias=True),
            )
            self.box_head = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_ch, 4, kernel_size=1, bias=True),
            )
            self.cls_head = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_ch, int(num_classes), kernel_size=1, bias=True),
            )

            self._init_from_scratch()

        def _init_from_scratch(self) -> None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
            # CenterNet prior bias for sparse foreground centers (~0.1)
            nn.init.constant_(self.hm_head[-1].bias, -2.19)

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            s = self.stem(x)
            c2 = self.c2(s)
            c3 = self.c3(c2)
            c4 = self.c4(c3)
            c5 = self.c5(c4)

            p5 = self.lat5(c5)
            p4 = self.smooth4(self.lat4(c4) + self.up(p5))
            p3 = self.smooth3(self.lat3(c3) + self.up(p4))
            p2 = self.smooth2(self.lat2(c2) + self.up(p3))

            hm_logits = self.hm_head(p2)
            box_pred = self.box_head(p2)
            cls_logits = self.cls_head(p2)
            return hm_logits, box_pred, cls_logits

    return _MahjongDetectorCNN()


def create_locator_cnn(
    base_channels: int = LOCATOR_BASE_CHANNELS,
    fpn_channels: int = LOCATOR_FPN_CHANNELS,
):
    """Build a from-scratch 640x640 CenterNet-FPN class-agnostic tile locator (`nn.Module`).

    Predicts only tile center heatmap (`hm_logits`, 1 ch) and box regression (`box_pred`, 4 ch)
    at stride=4 (160x160), with no tile-face classification head.
    """
    import torch
    import torch.nn as nn

    class _ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = _make_batchnorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(
                out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = _make_batchnorm2d(out_ch)
            if stride != 1 or in_ch != out_ch:
                self.shortcut: nn.Module = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    _make_batchnorm2d(out_ch),
                )
            else:
                self.shortcut = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = self.shortcut(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + identity)

    class _MahjongLocatorCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            bc = int(base_channels)
            c2_ch = bc * 2  # 64 when bc=32
            c3_ch = bc * 4  # 128
            c4_ch = bc * 6  # 192
            c5_ch = bc * 8  # 256
            fpn_ch = int(fpn_channels)  # 96 by default

            # 640 -> 320
            self.stem = nn.Sequential(
                nn.Conv2d(3, bc, kernel_size=3, stride=2, padding=1, bias=False),
                _make_batchnorm2d(bc),
                nn.ReLU(inplace=True),
                nn.Conv2d(bc, bc, kernel_size=3, stride=1, padding=1, bias=False),
                _make_batchnorm2d(bc),
                nn.ReLU(inplace=True),
            )
            # C2 (s=4, 160), C3 (s=8, 80), C4 (s=16, 40), C5 (s=32, 20)
            self.c2 = nn.Sequential(_ResBlock(bc, c2_ch, stride=2), _ResBlock(c2_ch, c2_ch, stride=1))
            self.c3 = nn.Sequential(_ResBlock(c2_ch, c3_ch, stride=2), _ResBlock(c3_ch, c3_ch, stride=1))
            self.c4 = nn.Sequential(_ResBlock(c3_ch, c4_ch, stride=2), _ResBlock(c4_ch, c4_ch, stride=1))
            self.c5 = nn.Sequential(_ResBlock(c4_ch, c5_ch, stride=2), _ResBlock(c5_ch, c5_ch, stride=1))

            self.lat5 = nn.Conv2d(c5_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat4 = nn.Conv2d(c4_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat3 = nn.Conv2d(c3_ch, fpn_ch, kernel_size=1, bias=False)
            self.lat2 = nn.Conv2d(c2_ch, fpn_ch, kernel_size=1, bias=False)

            self.up = nn.Upsample(scale_factor=2, mode="nearest")

            self.smooth4 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            self.smooth3 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )
            self.smooth2 = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(fpn_ch),
                nn.ReLU(inplace=True),
            )

            self.hm_head = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_ch, 1, kernel_size=1, bias=True),
            )
            self.box_head = nn.Sequential(
                nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_ch, 4, kernel_size=1, bias=True),
            )

            self._init_from_scratch()

        def _init_from_scratch(self) -> None:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
            # CenterNet prior bias for sparse foreground centers (~0.1)
            nn.init.constant_(self.hm_head[-1].bias, -2.19)

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            s = self.stem(x)
            c2 = self.c2(s)
            c3 = self.c3(c2)
            c4 = self.c4(c3)
            c5 = self.c5(c4)

            p5 = self.lat5(c5)
            p4 = self.smooth4(self.lat4(c4) + self.up(p5))
            p3 = self.smooth3(self.lat3(c3) + self.up(p4))
            p2 = self.smooth2(self.lat2(c2) + self.up(p3))

            hm_logits = self.hm_head(p2)
            box_pred = self.box_head(p2)
            return hm_logits, box_pred

    return _MahjongLocatorCNN()


def _disable_autocast_ctx(torch_mod, device_type: str):
    """Return a context manager disabling autocast when supported by device_type."""
    amp_mod = getattr(torch_mod, "amp", None)
    autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
    if autocast_fn is None:
        if device_type == "cuda":
            cuda_amp = getattr(getattr(torch_mod, "cuda", None), "amp", None)
            cuda_autocast = getattr(cuda_amp, "autocast", None) if cuda_amp is not None else None
            if cuda_autocast is not None:
                return cuda_autocast(enabled=False)
        return contextlib.nullcontext()
    autocast_mode = getattr(amp_mod, "autocast_mode", None)
    is_avail = getattr(autocast_mode, "is_autocast_available", None)
    if callable(is_avail):
        try:
            if not is_avail(device_type):
                return contextlib.nullcontext()
        except Exception:
            return contextlib.nullcontext()
    try:
        return autocast_fn(device_type=device_type, enabled=False)
    except (RuntimeError, ValueError, TypeError):
        return contextlib.nullcontext()


def create_detector_loss(
    alpha: float = 2.0,
    beta: float = 4.0,
    box_weight: float = 2.0,
    cls_weight: float = 1.0,
    label_smoothing: float = 0.05,
):
    """Build the CenterNet focal + masked Smooth-L1 + masked CrossEntropy loss module."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _MahjongDetectorLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.alpha = float(alpha)
            self.beta = float(beta)
            self.box_weight = float(box_weight)
            self.cls_weight = float(cls_weight)
            self.label_smoothing = float(label_smoothing)
            self._last_part_tensors: Dict[str, torch.Tensor] = {}

        @property
        def last_components(self) -> Dict[str, float]:
            return {k: float(v.item()) for k, v in self._last_part_tensors.items()}

        def compute_loss_components(
            self,
            preds: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            targets: Dict[str, torch.Tensor],
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            hm_logits, box_pred, cls_logits = preds
            amp_ctx = _disable_autocast_ctx(torch, hm_logits.device.type)
            with amp_ctx:
                hm_f32 = hm_logits.float()
                box_f32 = box_pred.float()
                cls_f32 = cls_logits.float()
                target_hm = targets["heatmap"].to(device=hm_f32.device, dtype=torch.float32)
                target_box = targets["box_reg"].to(device=box_f32.device, dtype=torch.float32)
                cls_target = targets["cls_target"].to(device=cls_f32.device, dtype=torch.long)
                pos_mask = targets["pos_mask"].to(device=box_f32.device, dtype=torch.float32)

                # 1. CenterNet focal loss computed in float32 with log-sigmoid stability
                pred_hm = torch.sigmoid(hm_f32)
                log_pos = F.logsigmoid(hm_f32)
                log_neg = F.logsigmoid(-hm_f32)
                pos_inds = target_hm.eq(1.0).to(dtype=torch.float32)
                neg_inds = target_hm.lt(1.0).to(dtype=torch.float32)
                neg_weights = torch.pow(1.0 - target_hm, self.beta)

                pos_loss = -log_pos * torch.pow(1.0 - pred_hm, self.alpha) * pos_inds
                neg_loss = (
                    -log_neg
                    * torch.pow(pred_hm, self.alpha)
                    * neg_weights
                    * neg_inds
                )
                num_pos = pos_inds.sum().clamp(min=1.0)
                hm_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos

                # 2. Static-shape Masked Smooth-L1 on box_f32 (avoids XLA host sync & recompiles)
                pos_count = pos_mask.sum()
                mask_4 = pos_mask.expand_as(box_f32)
                box_loss = _masked_smooth_l1_sum(
                    torch, box_f32, target_box, mask_4
                ) / (pos_count.clamp(min=1.0) * 4.0)

                # 3. Static-shape Masked CrossEntropy on cls_f32
                valid_cls_mask = cls_target.ne(-100).to(dtype=torch.float32)
                safe_targets = cls_target.clamp(min=0)
                log_probs = F.log_softmax(cls_f32, dim=1)
                nll = -log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
                if self.label_smoothing > 0.0:
                    smooth_loss = -log_probs.mean(dim=1)
                    per_pixel_cls = (
                        (1.0 - self.label_smoothing) * nll
                        + self.label_smoothing * smooth_loss
                    )
                else:
                    per_pixel_cls = nll
                cls_loss = (per_pixel_cls * valid_cls_mask).sum() / valid_cls_mask.sum().clamp(min=1.0)

                total = hm_loss + self.box_weight * box_loss + self.cls_weight * cls_loss
            parts = {
                "hm_loss": hm_loss,
                "box_loss": box_loss,
                "cls_loss": cls_loss,
            }
            self._last_part_tensors = {k: v.detach() for k, v in parts.items()}
            return total, parts

        def forward(self, *args) -> torch.Tensor:
            if len(args) == 2:
                preds, targets = args
            elif len(args) == 4:
                hm_logits, box_pred, cls_logits, targets = args
                preds = (hm_logits, box_pred, cls_logits)
            else:
                raise TypeError(
                    "MahjongDetectorLoss expected (preds, targets) or "
                    "(hm_logits, box_pred, cls_logits, targets)"
                )
            total, _ = self.compute_loss_components(preds, targets)
            return total

    return _MahjongDetectorLoss()


def create_locator_loss(
    hm_weight: float = 1.0,
    box_weight: float = 2.0,
    alpha: float = 2.0,
    beta: float = 4.0,
):
    """Build the CenterNet focal + static-shape masked Smooth-L1 loss for tile locator."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _MahjongLocatorLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hm_weight = float(hm_weight)
            self.box_weight = float(box_weight)
            self.alpha = float(alpha)
            self.beta = float(beta)
            self._last_part_tensors: Dict[str, torch.Tensor] = {}

        @property
        def last_components(self) -> Dict[str, float]:
            return {k: float(v.item()) for k, v in self._last_part_tensors.items()}

        def compute_loss_components(
            self,
            preds: Tuple[torch.Tensor, torch.Tensor],
            targets: Dict[str, torch.Tensor],
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            hm_logits, box_pred = preds
            amp_ctx = _disable_autocast_ctx(torch, hm_logits.device.type)
            with amp_ctx:
                hm_f32 = hm_logits.float()
                box_f32 = box_pred.float()
                target_hm = targets["heatmap"].to(device=hm_f32.device, dtype=torch.float32)
                target_box = targets["box_reg"].to(device=box_f32.device, dtype=torch.float32)
                pos_mask = targets["pos_mask"].to(device=box_f32.device, dtype=torch.float32)

                # 1. CenterNet focal loss computed in float32 with log-sigmoid stability
                pred_hm = torch.sigmoid(hm_f32)
                log_pos = F.logsigmoid(hm_f32)
                log_neg = F.logsigmoid(-hm_f32)
                pos_inds = target_hm.eq(1.0).to(dtype=torch.float32)
                neg_inds = target_hm.lt(1.0).to(dtype=torch.float32)
                neg_weights = torch.pow(1.0 - target_hm, self.beta)

                pos_loss = -log_pos * torch.pow(1.0 - pred_hm, self.alpha) * pos_inds
                neg_loss = (
                    -log_neg
                    * torch.pow(pred_hm, self.alpha)
                    * neg_weights
                    * neg_inds
                )
                num_pos = pos_inds.sum().clamp(min=1.0)
                hm_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos

                # 2. Static-shape Masked Smooth-L1 on box_f32 (avoids XLA host sync & recompiles)
                pos_count = pos_mask.sum()
                mask_4 = pos_mask.expand_as(box_f32)
                box_loss = _masked_smooth_l1_sum(
                    torch, box_f32, target_box, mask_4
                ) / (pos_count.clamp(min=1.0) * 4.0)

                total = self.hm_weight * hm_loss + self.box_weight * box_loss
            parts = {
                "hm_loss": hm_loss,
                "box_loss": box_loss,
                "total_loss": total,
            }
            self._last_part_tensors = {k: v.detach() for k, v in parts.items()}
            return total, parts

        def forward(self, *args) -> torch.Tensor:
            if len(args) == 2:
                preds, targets = args
            elif len(args) == 3:
                hm_logits, box_pred, targets = args
                preds = (hm_logits, box_pred)
            else:
                raise TypeError(
                    "MahjongLocatorLoss expected (preds, targets) or "
                    "(hm_logits, box_pred, targets)"
                )
            total, _ = self.compute_loss_components(preds, targets)
            return total

    return _MahjongLocatorLoss()


class MahjongTileCNN:
    """Lazy-PyTorch constructor wrapper for the 64x64 38-class Mahjong tile classifier."""

    def __new__(
        cls,
        num_classes: int = len(CLASSIFIER_CLASSES),
        width_mult: float = DEFAULT_TILE_WIDTH_MULT,
        dropout: Optional[float] = None,
        block_type: str = DEFAULT_TILE_BLOCK_TYPE,
    ):
        return create_tile_cnn(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_type=block_type,
        )


class MahjongDetectorCNN:
    """Lazy-PyTorch constructor wrapper for the 640x640 CenterNet-FPN board detector."""

    def __new__(
        cls,
        num_classes: int = len(TILE_CLASSES),
        base_channels: int = 32,
    ):
        return create_detector_cnn(
            num_classes=num_classes,
            base_channels=base_channels,
        )


class MahjongDetectorLoss:
    """Lazy-PyTorch constructor wrapper for the CenterNet multi-head loss."""

    def __new__(
        cls,
        alpha: float = 2.0,
        beta: float = 4.0,
        box_weight: float = 2.0,
        cls_weight: float = 1.0,
        label_smoothing: float = 0.05,
    ):
        return create_detector_loss(
            alpha=alpha,
            beta=beta,
            box_weight=box_weight,
            cls_weight=cls_weight,
            label_smoothing=label_smoothing,
        )


class MahjongLocatorCNN:
    """Lazy-PyTorch constructor wrapper for the 640x640 CenterNet-FPN class-agnostic tile locator."""

    def __new__(
        cls,
        base_channels: int = LOCATOR_BASE_CHANNELS,
        fpn_channels: int = LOCATOR_FPN_CHANNELS,
    ):
        return create_locator_cnn(
            base_channels=base_channels,
            fpn_channels=fpn_channels,
        )


class MahjongLocatorLoss:
    """Lazy-PyTorch constructor wrapper for the class-agnostic CenterNet locator loss."""

    def __new__(
        cls,
        hm_weight: float = 1.0,
        box_weight: float = 2.0,
        alpha: float = 2.0,
        beta: float = 4.0,
    ):
        return create_locator_loss(
            hm_weight=hm_weight,
            box_weight=box_weight,
            alpha=alpha,
            beta=beta,
        )
