"""64x64-adapted Residual Convolutional Network (ResNet) trained from scratch.

Milestone 2 — Person 2 (Residual Classifier), Team T24.

Standard ImageNet ResNets use a 7x7 stride-2 conv + 3x3 stride-2 maxpool stem,
which immediately shrinks a 64x64 image to 16x16 before the first residual block.
Following CIFAR/Tiny-ImageNet ResNet design, we replace the stem with a single
3x3 stride-1 conv (no maxpool) so the 4 stages operate at 64x64, 32x32, 16x16,
and 8x8 spatial resolutions.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Standard 2-layer 3x3 residual block with optional projection shortcut."""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet64(nn.Module):
    """ResNet adapted for 64x64 RGB images, initialized from scratch."""

    def __init__(
        self,
        layers: Tuple[int, int, int, int] = (2, 2, 2, 2),
        channels: Tuple[int, int, int, int] = (64, 128, 256, 512),
        num_classes: int = 10,
        dropout: float = 0.0,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_planes = channels[0]
        self.channels = channels
        self.layers_cfg = layers

        # 64x64 stem: preserves full 64x64 spatial resolution
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_layer(channels[0], layers[0], stride=1, dropout=dropout)
        self.stage2 = self._make_layer(channels[1], layers[1], stride=2, dropout=dropout)
        self.stage3 = self._make_layer(channels[2], layers[2], stride=2, dropout=dropout)
        self.stage4 = self._make_layer(channels[3], layers[3], stride=2, dropout=dropout)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_dropout = nn.Dropout(p=head_dropout) if head_dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(channels[3] * BasicBlock.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self, planes: int, num_blocks: int, stride: int, dropout: float
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        blocks: List[nn.Module] = []
        for s in strides:
            blocks.append(BasicBlock(self.in_planes, planes, stride=s, dropout=dropout))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.head_dropout(x)
        return self.fc(x)


def build_resnet64(
    variant: str = "resnet18_64",
    num_classes: int = 10,
    dropout: float = 0.0,
    head_dropout: float = 0.0,
) -> ResNet64:
    """Factory for 64x64 ResNet variants trained from random initialization."""
    variants: Dict[str, Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = {
        "resnet18_64": ((2, 2, 2, 2), (64, 128, 256, 512)),
        "resnet18_64_compact": ((2, 2, 2, 2), (32, 64, 128, 256)),
        "resnet34_64": ((3, 4, 6, 3), (64, 128, 256, 512)),
    }
    if variant not in variants:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(variants.keys())}.")
    layers, channels = variants[variant]
    return ResNet64(
        layers=layers,
        channels=channels,
        num_classes=num_classes,
        dropout=dropout,
        head_dropout=head_dropout,
    )


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
