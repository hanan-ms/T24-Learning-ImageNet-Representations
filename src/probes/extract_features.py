"""Encode TRAIN, VAL and TEST once with the frozen VAE encoder and save the latent means.

Person 4 (frozen-encoder classification), Team T24.

The encoder is frozen and the images are not augmented, so the features never change.
We encode them once here, and every probe run reads the saved file.

Usage in Colab (from the repository root):
    python src/probes/extract_features.py \
        --data-dir /content/drive/MyDrive/T24_Dataset \
        --checkpoint /content/drive/MyDrive/T24_VAE_Results/VAE_6_Experiments/E3_Latent128/checkpoint.pth \
        --out /content/drive/MyDrive/T24_Probe_Results/features_E3.npz
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

# vae.py lives in the repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from vae import VAE  # noqa: E402


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_tensor(batch_uint8):
    """(N, 64, 64, 3) uint8 in [0, 255] -> (N, 3, 64, 64) float32 in [0, 1].
    This is the same scaling the VAE was trained with (train_vae.py)."""
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float() / 255.0
    return x.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def encode_means(encoder, images, device, batch_size=512):
    """Return the posterior means mu(x) for every image, as a float32 array."""
    out = []
    for start in range(0, len(images), batch_size):
        x = to_tensor(images[start:start + batch_size]).to(device)
        mean, _logvar = encoder(x)  # the log-variance is not used
        out.append(mean.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- data -------------------------------------------------------------
    images = np.load(os.path.join(args.data_dir, "images.npy"))
    labels = pd.read_csv(os.path.join(args.data_dir, "metadata.csv"))["label"].to_numpy()
    train_idx = np.load(os.path.join(args.data_dir, "train_indices.npy"))
    val_idx = np.load(os.path.join(args.data_dir, "val_indices.npy"))
    test_images = np.load(os.path.join(args.data_dir, "test_images.npy"))
    test_labels = pd.read_csv(os.path.join(args.data_dir, "test_metadata.csv"))["label"].to_numpy()

    assert len(images) == len(labels), "images.npy and metadata.csv differ in length"
    assert len(test_images) == len(test_labels) == 500
    assert len(np.intersect1d(train_idx, val_idx)) == 0, "TRAIN and VAL overlap"

    # ---- frozen encoder ---------------------------------------------------
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    latent_dim = ckpt["config"]["latent_dim"]
    vae = VAE(latent_dim=latent_dim)
    vae.load_state_dict(ckpt["model_state"])
    encoder = vae.encoder.to(device)
    encoder.eval()                      # deterministic behaviour
    for param in encoder.parameters():  # frozen: never updated
        param.requires_grad_(False)

    # ---- encode once ------------------------------------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    z_train = encode_means(encoder, images[train_idx], device, args.batch_size)
    z_val = encode_means(encoder, images[val_idx], device, args.batch_size)
    z_test = encode_means(encoder, test_images, device, args.batch_size)

    if device.type == "cuda":
        torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

    assert np.isfinite(z_train).all() and np.isfinite(z_val).all() and np.isfinite(z_test).all()

    # ---- save -------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ckpt_hash = sha256_of(args.checkpoint)
    np.savez_compressed(
        args.out,
        z_train=z_train, y_train=labels[train_idx], train_indices=train_idx,
        z_val=z_val, y_val=labels[val_idx], val_indices=val_idx,
        z_test=z_test, y_test=test_labels,
        checkpoint_sha256=np.array(ckpt_hash),
        latent_dim=np.array(latent_dim),
    )

    info = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": ckpt_hash,
        "vae_config": ckpt["config"],
        "latent_dim": int(latent_dim),
        "shapes": {"train": list(z_train.shape), "val": list(z_val.shape), "test": list(z_test.shape)},
        "encode_seconds_all_splits": encode_seconds,
        "peak_gpu_memory_mib": peak_mib,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "active_units_val": int((z_val.var(axis=0) > 0.01).sum()),
    }
    with open(os.path.splitext(args.out)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
