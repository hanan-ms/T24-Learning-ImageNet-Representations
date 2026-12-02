"""Reproduce or resume E7 Denoising VAE with the original training protocol.

Run from the repository root in Colab after mounting Google Drive:
    python train_denoising_vae.py --output-dir /content/E7_replication

This script does not download data or modify E1–E6. It uses clean targets and
Gaussian noise on the encoder input only. The committed E7 JSON/PNG files
remain the authoritative outputs from the original completed Colab run.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vae import VAE, vae_loss

LATENT_DIM, EPOCHS, BATCH_SIZE = 64, 20, 128
BETA, LR, NOISE_STD, SEED = 1.0, 0.001, 0.10, 42


class Images(Dataset):
    def __init__(self, array, indices):
        self.array, self.indices = array, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image = np.array(
            self.array[self.indices[i]], copy=True, dtype=np.float32
        ) / 255.0
        return torch.from_numpy(image.transpose(2, 0, 1))


def noisy_input(clean, generator=None):
    if generator is None:
        noise = torch.randn_like(clean)
    else:
        noise = torch.randn(clean.shape, generator=generator).to(clean.device)
    return (clean + NOISE_STD * noise).clamp(0.0, 1.0)


@torch.no_grad()
def validate(model, loader, device, count):
    model.eval()
    gen = torch.Generator().manual_seed(SEED + 1000)
    recon_sum, kl_sum = 0.0, 0.0
    mse_sum, noise_mse_sum = 0.0, 0.0
    means = []
    for clean in loader:
        clean = clean.to(device)
        noisy = noisy_input(clean, gen)
        decoded, mu, logvar = model(noisy)
        _, recon, kl = vae_loss(decoded, clean, mu, logvar, beta=1.0)
        n = clean.size(0)
        recon_sum += recon.item() * n
        kl_sum += kl.item() * n
        mse_sum += (model.decoder(mu) - clean).pow(2).sum().item()
        noise_mse_sum += (noisy - clean).pow(2).sum().item()
        means.append(mu.cpu())
    mu_var = torch.cat(means).var(dim=0, unbiased=False)
    reconstruction = recon_sum / count
    kl = kl_sum / count
    return {
        "val_recon": reconstruction,
        "val_kl": kl,
        "negative_elbo_beta1": reconstruction + kl,
        "val_mse": mse_sum / (count * 3 * 64 * 64),
        "noisy_input_mse": noise_mse_sum / (count * 3 * 64 * 64),
        "active_units": int((mu_var > 0.01).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", default="/content/drive/MyDrive/T24_Dataset"
    )
    parser.add_argument(
        "--output-dir", default="/content/E7_replication",
        help="Use a new folder to preserve the completed original E7 run"
    )
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = np.load(data_dir / "images.npy", mmap_mode="r")
    train_ids = np.load(data_dir / "train_indices.npy")
    val_ids = np.load(data_dir / "val_indices.npy")
    assert images.shape[1:] == (64, 64, 3) and images.dtype == np.uint8
    assert len(np.intersect1d(train_ids, val_ids)) == 0

    train = Images(images, train_ids)
    val = Images(images, val_ids)
    shuffle_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True,
        generator=shuffle_generator, num_workers=0
    )
    val_loader = DataLoader(
        val, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    config = {
        "name": "E7_Denoising", "latent_dim": LATENT_DIM,
        "beta": BETA, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LR, "noise_std": NOISE_STD, "seed": SEED
    }
    model = VAE(latent_dim=LATENT_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    checkpoint_path = out_dir / "checkpoint.pth"
    history_path = out_dir / "history.json"
    summary_path = out_dir / "summary.json"
    history, start_epoch, total_time, peak_memory = [], 0, 0.0, 0.0

    if checkpoint_path.is_file():
        c = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if c["config"] != config:
            raise ValueError("Checkpoint has different E7 settings")
        model.load_state_dict(c["model_state"])
        optimizer.load_state_dict(c["optimizer_state"])
        history = c["history"]
        start_epoch = c["epoch"]
        total_time, peak_memory = c["training_time"], c["peak_memory_mib"]
        torch.set_rng_state(c["torch_rng_state"])
        shuffle_generator.set_state(c["loader_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(c["cuda_rng_states"])
        print("Resuming after epoch", start_epoch)
    elif history_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Existing E7 records cannot be overwritten without a checkpoint; "
            "select a new --output-dir"
        )

    for epoch in range(start_epoch, EPOCHS):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.train()
        total_loss = total_recon = total_kl = 0.0

        for clean in train_loader:
            clean = clean.to(device)
            noisy = noisy_input(clean)
            optimizer.zero_grad(set_to_none=True)
            decoded, mu, logvar = model(noisy)
            loss, recon, kl = vae_loss(
                decoded, clean, mu, logvar, beta=BETA
            )
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            n = clean.size(0)
            total_loss += loss.item() * n
            total_recon += recon.item() * n
            total_kl += kl.item() * n

        v = validate(model, val_loader, device, len(val))
        if device.type == "cuda":
            torch.cuda.synchronize()
        duration = time.perf_counter() - t0
        total_time += duration
        used = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if device.type == "cuda" else 0.0
        )
        peak_memory = max(peak_memory, used)
        row = {
            "epoch": epoch + 1, "beta_used": BETA,
            "noise_std": NOISE_STD,
            "train_loss": total_loss / len(train),
            "train_recon": total_recon / len(train),
            "train_kl": total_kl / len(train),
            **v, "epoch_time": duration, "peak_memory_mb": used
        }
        history.append(row)
        torch.save({
            "epoch": epoch + 1, "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history, "training_time": total_time,
            "peak_memory_mib": peak_memory,
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": shuffle_generator.get_state(),
            "cuda_rng_states": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            ),
        }, checkpoint_path)
        history_path.write_text(json.dumps(history, indent=4))
        print(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"VAL MSE: {v['val_mse']:.6f} | "
            f"KL: {v['val_kl']:.2f} | "
            f"ELBO: {v['negative_elbo_beta1']:.2f}"
        )

    if len(history) != EPOCHS:
        raise ValueError("E7 has incomplete epoch history")
    final = history[-1]
    summary = {
        "name": "E7_Denoising", "epoch": final["epoch"],
        "latent_dim": LATENT_DIM, "target_beta": BETA,
        "noise_std": NOISE_STD, "epochs": EPOCHS,
        "validation_pixel_mse_noisy_to_clean": final["val_mse"],
        "validation_noisy_input_mse": final["noisy_input_mse"],
        "validation_reconstruction_per_image": final["val_recon"],
        "validation_kl_per_image": final["val_kl"],
        "validation_negative_elbo_beta1": final["negative_elbo_beta1"],
        "active_units": final["active_units"],
        "training_plus_validation_time_seconds": total_time,
        "peak_allocated_gpu_memory_mib": peak_memory,
    }
    if start_epoch < EPOCHS:
        summary_path.write_text(json.dumps(summary, indent=4))
    print(json.dumps(summary, indent=2))
    print("Output:", out_dir)


if __name__ == "__main__":
    main()
