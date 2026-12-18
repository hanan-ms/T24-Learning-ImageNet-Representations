import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from torch.utils.data import DataLoader, Dataset
import torch_fidelity


CLASS_NAMES = {
    0: "Goldfinch",
    1: "Hognose snake",
    2: "Flatworm",
    3: "Kerry blue terrier",
    4: "Irish terrier",
    5: "Bow tie",
    6: "CD player",
    7: "Loafer",
    8: "Wardrobe",
    9: "Granny Smith",
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FloatImageDataset(Dataset):
    """Returns float32 tensors in [0, 1] with shape (3, 64, 64) matching Milestone 1."""
    def __init__(self, images_uint8: np.ndarray, indices: np.ndarray):
        self.images = images_uint8
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = np.array(self.images[self.indices[i]], dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(img.transpose(2, 0, 1))


class Uint8TensorDataset(Dataset):
    """Dataset wrapper returning uint8 (3, H, W) tensors for torch-fidelity."""
    def __init__(self, images_hwc_uint8: np.ndarray):
        assert images_hwc_uint8.dtype == np.uint8 and images_hwc_uint8.ndim == 4
        self.images = images_hwc_uint8

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx].transpose(2, 0, 1).copy())


@torch.no_grad()
def encode_means(model, images_uint8, indices, device, batch_size=256) -> np.ndarray:
    loader = DataLoader(FloatImageDataset(images_uint8, indices), batch_size=batch_size, shuffle=False)
    mus = []
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        mu, _ = model.encoder(batch)
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)


@torch.no_grad()
def evaluate_val_mse(model, images_uint8, val_indices, device, batch_size=256) -> float:
    loader = DataLoader(FloatImageDataset(images_uint8, val_indices), batch_size=batch_size, shuffle=False)
    sq_err_sum = 0.0
    total_pixels = 0
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        mu, _ = model.encoder(batch)
        recon = model.decoder(mu).clamp(0.0, 1.0)
        sq_err_sum += (recon - batch).pow(2).sum().item()
        total_pixels += batch.numel()
    return sq_err_sum / total_pixels


@torch.no_grad()
def decode_latents_to_uint8(model, latents_np: np.ndarray, device, batch_size=256):
    model.eval()
    n = len(latents_np)
    out = np.empty((n, 64, 64, 3), dtype=np.uint8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        z = torch.from_numpy(latents_np[start:end].astype(np.float32)).to(device)
        imgs = model.decoder(z).clamp(0.0, 1.0)
        imgs_np = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        out[start:end] = imgs_np
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return out, elapsed


def compute_fid_kid(gen_uint8: np.ndarray, real_uint8: np.ndarray, batch_size: int = 128):
    gen_ds = Uint8TensorDataset(gen_uint8)
    real_ds = Uint8TensorDataset(real_uint8)
    metrics = torch_fidelity.calculate_metrics(
        input1=gen_ds,
        input2=real_ds,
        cuda=torch.cuda.is_available(),
        isc=False,
        fid=True,
        kid=True,
        kid_subset_size=1000,
        kid_subsets=100,
        batch_size=batch_size,
        verbose=False,
    )
    return {
        "fid": float(metrics["frechet_inception_distance"]),
        "kid_mean": float(metrics["kernel_inception_distance_mean"]),
        "kid_std": float(metrics["kernel_inception_distance_std"]),
    }


def save_prior_grid(imgs_uint8: np.ndarray, save_path: Path, title: str):
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs_uint8[i])
        ax.axis("off")
    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_class_cond_grid(cond_imgs_by_class: dict, save_path: Path, title: str, cols: int = 8):
    fig, axes = plt.subplots(10, cols, figsize=(cols * 1.4, 14.5))
    for c in range(10):
        for j in range(cols):
            ax = axes[c, j]
            ax.imshow(cond_imgs_by_class[c][j])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{c}: {CLASS_NAMES[c]}", rotation=0, ha="right", va="center", fontsize=9, labelpad=6)
    fig.suptitle(title, fontsize=14, y=0.995)
    plt.tight_layout(rect=[0.12, 0, 1, 0.985])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_copy_check(sample_imgs_uint8: np.ndarray, sample_classes: list, train_imgs_uint8: np.ndarray, train_labels: np.ndarray, device, save_path: Path):
    """Find nearest TRAIN image (by pixel RMSE in [0, 1]) for each generated sample."""
    q = torch.from_numpy(sample_imgs_uint8.astype(np.float32) / 255.0).reshape(len(sample_imgs_uint8), -1).to(device)
    best_dist = torch.full((len(sample_imgs_uint8),), float("inf"), device=device)
    best_idx = torch.zeros((len(sample_imgs_uint8),), dtype=torch.long, device=device)

    chunk = 1024
    for start in range(0, len(train_imgs_uint8), chunk):
        end = min(start + chunk, len(train_imgs_uint8))
        ref = torch.from_numpy(train_imgs_uint8[start:end].astype(np.float32) / 255.0).reshape(end - start, -1).to(device)
        # Squared Euclidean distance divided by num_pixels -> MSE, then sqrt -> RMSE in [0, 1]
        d = torch.cdist(q, ref, p=2.0) / np.sqrt(q.shape[1])
        min_vals, min_pos = d.min(dim=1)
        improved = min_vals < best_dist
        best_dist[improved] = min_vals[improved]
        best_idx[improved] = min_pos[improved] + start

    best_dist_np = best_dist.cpu().numpy()
    best_idx_np = best_idx.cpu().numpy()

    fig, axes = plt.subplots(2, 10, figsize=(16, 4.0))
    for i in range(10):
        axes[0, i].imshow(sample_imgs_uint8[i])
        axes[0, i].set_title(f"Gen: {CLASS_NAMES[sample_classes[i]][:10]}", fontsize=8)
        axes[0, i].axis("off")

        nn_idx = best_idx_np[i]
        axes[1, i].imshow(train_imgs_uint8[nn_idx])
        axes[1, i].set_title(f"NN ({CLASS_NAMES[int(train_labels[nn_idx])][:8]})\nRMSE={best_dist_np[i]:.3f}", fontsize=7.5)
        axes[1, i].axis("off")

    fig.suptitle("Copy Check: VAE (E3) Generated Samples vs Nearest TRAIN Neighbors", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "mean_rmse": float(best_dist_np.mean()),
        "min_rmse": float(best_dist_np.min()),
        "max_rmse": float(best_dist_np.max()),
    }


@torch.no_grad()
def save_val_recons_and_interps(model, images_uint8, val_indices, val_labels, device, eval_spec_path: Path, out_dir: Path):
    """Save fixed VAL indices & interpolation pairs for identical VAE vs VAE-GAN comparison."""
    if eval_spec_path.is_file():
        spec = json.loads(eval_spec_path.read_text())
    else:
        recon_val_pos = []
        for c in range(10):
            pos = int(np.where(val_labels == c)[0][0])
            recon_val_pos.append(pos)
        # 5 cross-class pairs
        interp_pairs = [
            [recon_val_pos[0], recon_val_pos[9]],  # Goldfinch -> Granny Smith
            [recon_val_pos[3], recon_val_pos[4]],  # Kerry blue -> Irish terrier
            [recon_val_pos[5], recon_val_pos[6]],  # Bow tie -> CD player
            [recon_val_pos[7], recon_val_pos[8]],  # Loafer -> Wardrobe
            [recon_val_pos[1], recon_val_pos[2]],  # Hognose snake -> Flatworm
        ]
        spec = {"recon_val_positions": recon_val_pos, "interp_val_pairs": interp_pairs}
        eval_spec_path.write_text(json.dumps(spec, indent=2))

    # 1) VAL Reconstructions
    recon_pos = spec["recon_val_positions"]
    orig_imgs = images_uint8[val_indices[recon_pos]]
    x = torch.from_numpy(orig_imgs.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    mu, _ = model.encoder(x)
    rec = (model.decoder(mu).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    fig, axes = plt.subplots(2, 10, figsize=(16, 3.8))
    for i in range(10):
        axes[0, i].imshow(orig_imgs[i])
        axes[0, i].set_title(CLASS_NAMES[int(val_labels[recon_pos[i]])][:11], fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow(rec[i])
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=10)
    axes[1, 0].set_ylabel("VAE E3", fontsize=10)
    fig.suptitle("VAE (E3) Validation Reconstructions (1 per class)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / "vae_e3_val_reconstructions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2) Latent Interpolations (8 steps per pair)
    pairs = spec["interp_val_pairs"]
    steps = 8
    alphas = np.linspace(0.0, 1.0, steps)
    fig, axes = plt.subplots(len(pairs), steps + 2, figsize=(15, len(pairs) * 1.65))
    for row_i, (p1, p2) in enumerate(pairs):
        img1 = images_uint8[val_indices[p1]]
        img2 = images_uint8[val_indices[p2]]
        x_pair = torch.from_numpy(np.stack([img1, img2]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        mu_pair, _ = model.encoder(x_pair)
        z1, z2 = mu_pair[0:1], mu_pair[1:2]
        zs = torch.cat([(1.0 - a) * z1 + a * z2 for a in alphas], dim=0)
        dec = (model.decoder(zs).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

        axes[row_i, 0].imshow(img1)
        axes[row_i, 0].set_title(f"A: {CLASS_NAMES[int(val_labels[p1])][:9]}" if row_i == 0 else CLASS_NAMES[int(val_labels[p1])][:9], fontsize=7.5)
        axes[row_i, 0].axis("off")
        for s in range(steps):
            axes[row_i, s + 1].imshow(dec[s])
            if row_i == 0:
                axes[row_i, s + 1].set_title(f"α={alphas[s]:.2f}", fontsize=7.5)
            axes[row_i, s + 1].axis("off")
        axes[row_i, steps + 1].imshow(img2)
        axes[row_i, steps + 1].set_title(f"B: {CLASS_NAMES[int(val_labels[p2])][:9]}" if row_i == 0 else CLASS_NAMES[int(val_labels[p2])][:9], fontsize=7.5)
        axes[row_i, steps + 1].axis("off")

    fig.suptitle("VAE (E3) Latent Space Interpolations (Same Pairs Kept for VAE-GAN)", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "vae_e3_interpolations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    parser.add_argument("--ckpt-path", default="/content/drive/MyDrive/T24_Milestone_2/checkpoints/checkpoint_E3.pth")
    parser.add_argument("--repo-dir", default="/content/T24-Learning-ImageNet-Representations")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase1_vae_generation")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--member", default="Malak Sherif Mahmoud")
    parser.add_argument("--commit-hash", default="TBD")
    args = parser.parse_args()

    sys.path.insert(0, args.repo_dir)
    from vae import VAE

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    images = np.load(data_dir / "images.npy")
    train_indices = np.load(data_dir / "train_indices.npy")
    val_indices = np.load(data_dir / "val_indices.npy")
    metadata = pd.read_csv(data_dir / "metadata.csv")
    train_labels = metadata.iloc[train_indices]["label"].to_numpy()
    val_labels = metadata.iloc[val_indices]["label"].to_numpy()
    train_imgs_uint8 = images[train_indices]

    # Load E3 VAE checkpoint
    ckpt_sha256 = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    latent_dim = int(ckpt["config"]["latent_dim"])
    model = VAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    decoder_params = sum(p.numel() for p in model.decoder.parameters())
    print(f"Loaded {ckpt['config']['name']} | latent_dim={latent_dim} | params={total_params:,}")
    print(f"Checkpoint SHA-256: {ckpt_sha256}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 1. VAL pixel MSE
    val_mse = evaluate_val_mse(model, images, val_indices, device)
    print(f"[1/6] VAL Reconstruction Pixel MSE ([0,1]): {val_mse:.6f}")

    # 2. Unconditional Prior Sampling (10,000 samples)
    rng = np.random.default_rng(args.seed)
    z_prior = rng.standard_normal((args.num_samples, latent_dim)).astype(np.float32)
    prior_imgs, prior_gen_time = decode_latents_to_uint8(model, z_prior, device)
    save_prior_grid(prior_imgs[:64], out_dir / "vae_e3_prior_64.png", "VAE (E3) — 64 Unconditional Prior Samples N(0, I)")
    print(f"[2/6] Decoded {args.num_samples} prior samples in {prior_gen_time:.3f}s ({prior_gen_time*1000/args.num_samples:.4f} ms/img)")

    prior_metrics = compute_fid_kid(prior_imgs, train_imgs_uint8)
    print(f"      Prior FID: {prior_metrics['fid']:.4f} | KID: {prior_metrics['kid_mean']:.6f} +/- {prior_metrics['kid_std']:.6f}")

    # 3. Fit per-class Ledoit-Wolf Gaussians on TRAIN posterior means ONLY
    mu_train = encode_means(model, images, train_indices, device)
    samples_per_class = args.num_samples // 10
    assert args.num_samples % 10 == 0

    cond_imgs_list = []
    cond_labels_list = []
    cond_imgs_by_class = {}
    shrinkage_by_class = {}
    total_cond_gen_time = 0.0

    for c in range(10):
        mu_c = mu_train[train_labels == c]
        lw = LedoitWolf().fit(mu_c)
        mean_c = lw.location_
        cov_c = lw.covariance_
        shrinkage_by_class[str(c)] = float(lw.shrinkage_)
        L_c = np.linalg.cholesky(cov_c + 1e-6 * np.eye(latent_dim))
        eps = rng.standard_normal((samples_per_class, latent_dim))
        z_c = (mean_c[None, :] + eps @ L_c.T).astype(np.float32)

        imgs_c, t_c = decode_latents_to_uint8(model, z_c, device)
        total_cond_gen_time += t_c
        cond_imgs_list.append(imgs_c)
        cond_labels_list.append(np.full((samples_per_class,), c, dtype=np.int64))
        cond_imgs_by_class[c] = imgs_c[:8]

    cond_imgs_10k = np.concatenate(cond_imgs_list, axis=0)
    cond_labels_10k = np.concatenate(cond_labels_list, axis=0)

    save_class_cond_grid(
        cond_imgs_by_class,
        out_dir / "vae_e3_class_cond_grid.png",
        "VAE (E3) — Class-Conditional Samples (Per-Class Ledoit-Wolf Gaussian on TRAIN μ)",
        cols=8,
    )
    print(f"[3/6] Decoded {args.num_samples} class-conditional samples in {total_cond_gen_time:.3f}s")

    cond_metrics = compute_fid_kid(cond_imgs_10k, train_imgs_uint8)
    print(f"      Class-Cond FID: {cond_metrics['fid']:.4f} | KID: {cond_metrics['kid_mean']:.6f} +/- {cond_metrics['kid_std']:.6f}")

    # Save 10k class-conditional samples to Drive for Classifier Agreement later
    npz_path = out_dir / "vae_e3_class_cond_10k.npz"
    np.savez_compressed(npz_path, images=cond_imgs_10k, labels=cond_labels_10k)
    print(f"[4/6] Saved 10k class-conditional samples to {npz_path}")

    # 5. Copy check (1 sample per class)
    copy_samples = np.stack([cond_imgs_by_class[c][0] for c in range(10)], axis=0)
    copy_stats = run_copy_check(copy_samples, list(range(10)), train_imgs_uint8, train_labels, device, out_dir / "vae_e3_copy_check.png")
    print(f"[5/6] Copy check RMSE stats: {copy_stats}")

    # 6. Shared VAL reconstructions and interpolations
    save_val_recons_and_interps(
        model, images, val_indices, val_labels, device,
        out_dir / "m2_shared_eval_indices.json",
        out_dir,
    )
    print("[6/6] Saved shared VAL reconstructions and latent interpolations.")

    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device.type == "cuda" else 0.0
    )

    run_record = {
        "run_id": "m2_vae_e3_generation",
        "member": args.member,
        "commit_hash": args.commit_hash,
        "model": "VAE (E3_Latent128)",
        "checkpoint_sha256": ckpt_sha256,
        "config": {
            "latent_dim": latent_dim,
            "beta": float(ckpt["config"]["beta"]),
            "num_generated_images": args.num_samples,
            "class_conditional_method": "per_class_gaussian_ledoit_wolf_on_train_mu",
            "fid_kid_library": "torch-fidelity (InceptionV3 2048-dim, kid_subset_size=1000, kid_subsets=100)",
            "fid_kid_reference_split": "TRAIN (11,529 images)",
            "seed": args.seed,
        },
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "parameters": {
            "total": total_params,
            "encoder": encoder_params,
            "decoder": decoder_params,
        },
        "training_time_seconds_m1": float(ckpt.get("training_time", 0.0)),
        "generation_time_ms_per_image": {
            "prior": prior_gen_time * 1000.0 / args.num_samples,
            "class_conditional": total_cond_gen_time * 1000.0 / args.num_samples,
        },
        "peak_gpu_memory_mb": peak_mem_mb,
        "metrics": {
            "val_recon_mse_per_pixel": val_mse,
            "prior": prior_metrics,
            "class_conditional": cond_metrics,
            "copy_check_rmse": copy_stats,
            "ledoit_wolf_shrinkage_per_class": shrinkage_by_class,
        },
    }

    run_json_path = out_dir / "m2_vae_e3_generation.json"
    run_json_path.write_text(json.dumps(run_record, indent=2))
    print("\n=== DONE! Run Record Summary ===")
    print(json.dumps(run_record["metrics"], indent=2))
    print(f"\nSaved run record to: {run_json_path}")


if __name__ == "__main__":
    main()
