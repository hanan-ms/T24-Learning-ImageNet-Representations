import torch.nn as nn

def make_efficient_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, kernel_size=3,
            stride=stride, padding=1, groups=in_channels, bias=False
        ),
        nn.BatchNorm2d(in_channels),
        nn.ReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU()
    )

def build_efficient_classifier():
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        make_efficient_block(32, 64),
        make_efficient_block(64, 128, stride=2),
        make_efficient_block(128, 128),
        make_efficient_block(128, 256, stride=2),
        make_efficient_block(256, 256),
        make_efficient_block(256, 512, stride=2),
        make_efficient_block(512, 512),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(start_dim=1),
        nn.Linear(512, 10)
    )
