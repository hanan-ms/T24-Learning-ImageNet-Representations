"""Unit tests for Milestone 2 Person 2 (Residual Classifier)."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classifiers.dataset import ImageArrayDataset, get_eval_transform, get_train_transform
from src.classifiers.resnet_64 import build_resnet64, count_parameters


def test_resnet64_variants_forward_and_backward():
    x = torch.randn(4, 3, 64, 64)
    for variant in ["resnet18_64", "resnet18_64_compact", "resnet34_64"]:
        model = build_resnet64(variant=variant, num_classes=10, dropout=0.1, head_dropout=0.1)
        out = model(x)
        assert out.shape == (4, 10), f"{variant} output shape mismatch: {out.shape}"
        loss = out.sum()
        loss.backward()
        assert count_parameters(model) > 0


def test_dataset_scaling_and_transforms():
    imgs = np.random.randint(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    labels = np.arange(8) % 10

    ds_train = ImageArrayDataset(imgs, labels, transform=get_train_transform())
    ds_eval = ImageArrayDataset(imgs, labels, transform=get_eval_transform())

    img_t, lbl_t = ds_train[0]
    img_e, lbl_e = ds_eval[0]

    assert img_t.shape == (3, 64, 64) and img_t.dtype == torch.float32
    assert img_e.shape == (3, 64, 64) and img_e.dtype == torch.float32
    assert 0.0 <= img_t.min().item() and img_t.max().item() <= 1.0
    assert 0.0 <= img_e.min().item() and img_e.max().item() <= 1.0
    assert lbl_t.item() == lbl_e.item() == 0
