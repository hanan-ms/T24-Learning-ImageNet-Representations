"""Shared Dataset and Augmentation matching Milestone 1's exact protocol.

Milestone 2 — Team T24.

Protocol verified from Milestone 1 (`Fine-tuning_and_baseline_models.ipynb`):
  - Input scaling: uint8 [0, 255] -> float32 [0, 1] (x / 255.0)
  - TRAIN augmentation: RandomCrop(64, padding=4, padding_mode="reflect")
                        + RandomHorizontalFlip(p=0.5)
  - VAL / TEST: no random augmentation
  - Batch size: 64
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def get_train_transform() -> transforms.Compose:
    """Return the exact Milestone 1 training augmentation pipeline."""
    return transforms.Compose(
        [
            transforms.RandomCrop(64, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Return the exact Milestone 1 evaluation transform (identity on [0, 1] tensors)."""
    return transforms.Compose([])


class ImageArrayDataset(Dataset):
    """In-memory uint8 image array dataset with Milestone 1 [0, 1] scaling."""

    def __init__(
        self,
        images_uint8: np.ndarray,
        labels: np.ndarray,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        if len(images_uint8) != len(labels):
            raise ValueError(
                f"Length mismatch: {len(images_uint8)} images vs {len(labels)} labels."
            )
        self.images = images_uint8
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = torch.from_numpy(self.images[idx].transpose(2, 0, 1).copy()).float() / 255.0
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


def load_t24_splits(data_dir: str):
    """Load TRAIN, VAL, and TEST arrays and labels from the Drive dataset folder."""
    root = Path(data_dir)
    images = np.load(root / "images.npy")
    test_images = np.load(root / "test_images.npy")
    train_indices = np.load(root / "train_indices.npy")
    val_indices = np.load(root / "val_indices.npy")
    metadata = pd.read_csv(root / "metadata.csv")
    test_metadata = pd.read_csv(root / "test_metadata.csv")

    labels = metadata["label"].to_numpy(dtype=np.int64)
    test_labels = test_metadata["label"].to_numpy(dtype=np.int64)

    assert len(images) == len(labels), "images.npy and metadata.csv length mismatch"
    assert len(test_images) == len(test_labels) == 500, "Unexpected test set size"
    assert len(np.intersect1d(train_indices, val_indices)) == 0, "TRAIN/VAL overlap!"

    return (
        images[train_indices],
        labels[train_indices],
        images[val_indices],
        labels[val_indices],
        test_images,
        test_labels,
    )
