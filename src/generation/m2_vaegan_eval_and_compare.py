"""Milestone 2 — Person 5, Phase 3A: Full VAE-GAN Evaluation, VAE vs VAE-GAN Comparison,
and Export of Class-Conditional Synthetic Pools (100% and 10% TRAIN) for Team T24.
"""

import argparse
import hashlib
import json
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

from vae import VAE
from vaegan import VAEGAN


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
    def __init__(self, images_uint8: np.ndarray, indices: np.ndarray):
        self.images = images_uint8
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = np.array(self.images[self.indices[i]], dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(img.transpose(2, 0, 1))


class Uint8TensorDataset(Dataset):
    def __init__(self, images_hwc_uint8: np.ndarray):
        self.images = images_hwc_uint8

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx].transpose(2, 0, 1).copy())


@torch.no_grad()
def encode_means(encoder, images_uint8, indices, device, batch_size=256) -> np.ndarray:
    loader = DataLoader(FloatImageDataset(images_uint8, indices), batch_size=batch_size, shuffle=False)
    mus = []
    encoder.eval()
    for batch in loader:
        batch = batch.to(device)
        mu, _ = encoder(batch)
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)


@torch.no_grad()
def evaluate_val_mse(encoder, decoder, images_uint8, val_indices, device, batch_size=256) -> float:
    loader = DataLoader(FloatImageDataset(images_uint8, val_indices), batch_size=batch_size, shuffle=False)
    sq_err_sum = 0.0
    total_pixels = 0
    encoder.eval()
    decoder.eval()
    for batch in loader:
        batch = batch.to(device)
        mu, _ = encoder(batch)
        recon = decoder(mu).clamp(0.0, 1.0)
        sq_err_sum += (recon - batch).pow(2).sum().item()
        total_pixels += batch.numel()
    return sq_err_sum / total_pixels


@torch.no_grad()
def decode_latents_to_uint8(decoder, latents_np: np.ndarray, device, batch_size=256):
    decoder.eval()
    n = len(latents_np)
    out = np.empty((n, 64, 64, 3), dtype=np.uint8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        z = torch.from_numpy(latents_np[start:end].astype(np.float32)).to(device)
        imgs = decoder(z).clamp(0.0, 1.0)
        out[start:end] = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def compute_fid_kid(gen_uint8: np.ndarray, real_uint8: np.ndarray, batch_size: int = 128):
    metrics = torch_fidelity.calculate_metrics(
        input1=Uint8TensorDataset(gen_uint8),
        input2=Uint8TensorDataset(real_uint8),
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


def generate_class_conditional(encoder, decoder, images_uint8, fit_indices, fit_labels, samples_per_class: int, latent_dim: int, device, seed: int):
    rng = np.random.default_rng(seed)
    mu_fit = encode_means(encoder, images_uint8, fit_indices, device)
    imgs_list, labels_list = [], []
    shrinkages = {}
    total_time = 0.0

    for c in range(10):
        mu_c = mu_fit[fit_labels == c]
        lw = LedoitWolf().fit(mu_c)
        shrinkages[str(c)] = float(lw.shrinkage_)
        L_c = np.linalg.cholesky(lw.covariance_ + 1e-6 * np.eye(latent_dim))
        eps = rng.standard_normal((samples_per_class, latent_dim))
        z_c = (lw.location_[None, :] + eps @ L_c.T).astype(np.float32)
        imgs_c, t_c = decode_latents_to_uint8(decoder, z_c, device)
        total_time += t_c
        imgs_list.append(imgs_c)
        labels_list.append(np.full((samples_per_class,), c, dtype=np.int64))

    return np.concatenate(imgs_list, axis=0), np.concatenate(labels_list, axis=0), total_time, shrinkages


def save_prior_grid(imgs_uint8: np.ndarray, save_path: Path, title: str):
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs_uint8[i])
        ax.axis("off")
    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_class_cond_grid(imgs_all: np.ndarray, labels_all: np.ndarray, save_path: Path, title: str, cols: int = 8):
    fig, axes = plt.subplots(10, cols, figsize=(cols * 1.4, 14.5))
    for c in range(10):
        imgs_c = imgs_all[labels_all == c][:cols]
        for j in range(cols):
            ax = axes[c, j]
            ax.imshow(imgs_c[j])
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
    q = torch.from_numpy(sample_imgs_uint8.astype(np.float32) / 255.0).reshape(len(sample_imgs_uint8), -1).to(device)
    best_dist = torch.full((len(sample_imgs_uint8),), float("inf"), device=device)
    best_idx = torch.zeros((len(sample_imgs_uint8),), dtype=torch.long, device=device)

    for start in range(0, len(train_imgs_uint8), 1024):
        end = min(start + 1024, len(train_imgs_uint8))
        ref = torch.from_numpy(train_imgs_uint8[start:end].astype(np.float32) / 255.0).reshape(end - start, -1).to(device)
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

    fig.suptitle("Copy Check: VAE-GAN Generated Samples vs Nearest TRAIN Neighbors", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {
        "mean_rmse": float(best_dist_np.mean()),
        "min_rmse": float(best_dist_np.min()),
        "max_rmse": float(best_dist_np.max()),
    }


@torch.no_grad()
def save_side_by_side_recons_and_interps(vae_model, vaegan_model, images_uint8, val_indices, val_labels, spec: dict, device, out_dir: Path):
    # 1. Reconstructions: Original vs VAE (E3) vs VAE-GAN
    recon_pos = spec["recon_val_positions"]
    orig_imgs = images_uint8[val_indices[recon_pos]]
    x = torch.from_numpy(orig_imgs.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)

    mu_v, _ = vae_model.encoder(x)
    rec_v = (vae_model.decoder(mu_v).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    mu_g, _ = vaegan_model.encoder(x)
    rec_g = (vaegan_model.decoder(mu_g).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    fig, axes = plt.subplots(3, 10, figsize=(16, 5.4))
    row_labels = ["Original VAL", "VAE (E3)", "VAE-GAN"]
    for i in range(10):
        axes[0, i].imshow(orig_imgs[i])
        axes[0, i].set_title(CLASS_NAMES[int(val_labels[recon_pos[i]])][:11], fontsize=8.5)
        axes[1, i].imshow(rec_v[i])
        axes[2, i].imshow(rec_g[i])
        for r in range(3):
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])
            for sp in axes[r, i].spines.values():
                sp.set_visible(False)
            if i == 0:
                axes[r, i].set_ylabel(row_labels[r], fontsize=10, fontweight="bold", labelpad=8)

    fig.suptitle("Validation Reconstructions: Original vs VAE (E3) vs VAE-GAN", fontsize=14, y=0.99)
    plt.tight_layout(rect=[0.04, 0, 1, 0.96])
    fig.savefig(out_dir / "comparison_val_reconstructions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Interpolations: VAE (E3) vs VAE-GAN on identical pairs (top row VAE, bottom row VAE-GAN per pair)
    pairs = spec["interp_val_pairs"]
    steps = 8
    alphas = np.linspace(0.0, 1.0, steps)
    fig, axes = plt.subplots(len(pairs) * 2, steps + 2, figsize=(15.5, len(pairs) * 3.1))

    for p_idx, (p1, p2) in enumerate(pairs):
        img1 = images_uint8[val_indices[p1]]
        img2 = images_uint8[val_indices[p2]]
        x_pair = torch.from_numpy(np.stack([img1, img2]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)

        for m_idx, (m_name, m_obj) in enumerate([("VAE E3", vae_model), ("VAE-GAN", vaegan_model)]):
            row_i = p_idx * 2 + m_idx
            mu_pair, _ = m_obj.encoder(x_pair)
            zs = torch.cat([(1.0 - a) * mu_pair[0:1] + a * mu_pair[1:2] for a in alphas], dim=0)
            dec = (m_obj.decoder(zs).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

            axes[row_i, 0].imshow(img1)
            axes[row_i, 0].set_ylabel(m_name, fontsize=8.5, fontweight="bold")
            if m_idx == 0:
                axes[row_i, 0].set_title(CLASS_NAMES[int(val_labels[p1])][:10], fontsize=8)
            for s in range(steps):
                axes[row_i, s + 1].imshow(dec[s])
                if row_i == 0:
                    axes[row_i, s + 1].set_title(f"α={alphas[s]:.2f}", fontsize=8)
            axes[row_i, steps + 1].imshow(img2)
            if m_idx == 0:
                axes[row_i, steps + 1].set_title(CLASS_NAMES[int(val_labels[p2])][:10], fontsize=8)

            for c_i in range(steps + 2):
                axes[row_i, c_i].set_xticks([])
                axes[row_i, c_i].set_yticks([])
                for sp in axes[row_i, c_i].spines.values():
                    sp.set_visible(False)

    fig.suptitle("Latent Space Interpolations: VAE (E3) vs VAE-GAN (Identical VAL Pairs)", fontsize=14, y=0.995)
    plt.tight_layout(rect=[0.04, 0, 1, 0.98])
    fig.savefig(out_dir / "comparison_interpolations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_failure_vs_stable_figure(naive_ckpt_path: Path, stable_model: VAEGAN, device, save_path: Path, seed: int = 42):
    if not naive_ckpt_path.is_file():
        return
    c_naive = torch.load(naive_ckpt_path, map_location="cpu", weights_only=False)
    naive_model = VAEGAN(latent_dim=128, use_spectral_norm=False).to(device)
    naive_model.load_state_dict(c_naive["model_state"])
    naive_model.eval()

    rng = np.random.default_rng(seed)
    z = torch.from_numpy(rng.standard_normal((16, 128)).astype(np.float32)).to(device)
    naive_imgs = (naive_model.decoder(z).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    stable_imgs = (stable_model.decoder(z).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    fig, axes = plt.subplots(4, 8, figsize=(13, 6.8))
    for i in range(16):
        r, c = divmod(i, 8)
        axes[r, c].imshow(naive_imgs[i])
        axes[r, c].axis("off")
        axes[r + 2, c].imshow(stable_imgs[i])
        axes[r + 2, c].axis("off")

    fig.text(0.5, 0.955, "Failure Case: Unstabilized VAE-GAN (v1_naive — Early D Dominance & Collapse)", ha="center", fontsize=12, fontweight="bold", color="#b91c1c")
    fig.text(0.5, 0.485, "Stabilized VAE-GAN (v2_stable — Spectral Norm + TTUR + Feature Matching)", ha="center", fontsize=12, fontweight="bold", color="#047857")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_candidate(ckpt_path: Path, label: str, images, train_indices, train_labels, val_indices, train_imgs_uint8, device, seed: int):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    latent_dim = int(ckpt["config"]["latent_dim"])
    use_sn = bool(ckpt["config"].get("use_spectral_norm", True))
    model = VAEGAN(latent_dim=latent_dim, use_spectral_norm=use_sn).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_mse = evaluate_val_mse(model.encoder, model.decoder, images, val_indices, device)

    rng = np.random.default_rng(seed)
    z_prior = rng.standard_normal((10000, latent_dim)).astype(np.float32)
    prior_imgs, prior_t = decode_latents_to_uint8(model.decoder, z_prior, device)
    prior_metrics = compute_fid_kid(prior_imgs, train_imgs_uint8)

    cond_imgs, cond_labels, cond_t, shrinkages = generate_class_conditional(
        model.encoder, model.decoder, images, train_indices, train_labels,
        samples_per_class=1000, latent_dim=latent_dim, device=device, seed=seed,
    )
    cond_metrics = compute_fid_kid(cond_imgs, train_imgs_uint8)

    print(
        f"[{label} | Ep {ckpt['epoch']}] VAL MSE={val_mse:.6f} | "
        f"Prior FID={prior_metrics['fid']:.2f}, KID={prior_metrics['kid_mean']:.5f} | "
        f"Cond FID={cond_metrics['fid']:.2f}, KID={cond_metrics['kid_mean']:.5f}"
    )

    return {
        "label": label,
        "epoch": int(ckpt["epoch"]),
        "ckpt_path": ckpt_path,
        "ckpt_sha256": sha256_file(ckpt_path),
        "training_time": float(ckpt.get("training_time", 0.0)),
        "peak_memory_mb": float(ckpt.get("peak_memory_mb", 0.0)),
        "model": model,
        "val_mse": val_mse,
        "prior_imgs": prior_imgs,
        "prior_gen_ms": prior_t * 1000.0 / 10000.0,
        "prior_metrics": prior_metrics,
        "cond_imgs": cond_imgs,
        "cond_labels": cond_labels,
        "cond_gen_ms": cond_t * 1000.0 / 10000.0,
        "cond_metrics": cond_metrics,
        "shrinkages_100pct": shrinkages,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    parser.add_argument("--ckpt-dir", default="/content/drive/MyDrive/T24_Milestone_2/checkpoints")
    parser.add_argument("--phase1-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase1_vae_generation")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase3_vaegan_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--member", default="Malak Sherif Mahmoud")
    parser.add_argument("--commit-hash", default="TBD")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    phase1_dir = Path(args.phase1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(data_dir / "images.npy")
    train_indices = np.load(data_dir / "train_indices.npy")
    train_10pct_indices = np.load(data_dir / "train_10pct_indices.npy")
    val_indices = np.load(data_dir / "val_indices.npy")
    metadata = pd.read_csv(data_dir / "metadata.csv")
    train_labels = metadata.iloc[train_indices]["label"].to_numpy()
    train_10pct_labels = metadata.iloc[train_10pct_indices]["label"].to_numpy()
    val_labels = metadata.iloc[val_indices]["label"].to_numpy()
    train_imgs_uint8 = images[train_indices]

    print("=== Step 1: Evaluating VAE-GAN v2_stable candidates on 10,000 samples ===")
    cand_best = evaluate_candidate(
        ckpt_dir / "checkpoint_m2_vaegan_v2_stable_best_fid.pth", "v2_stable_ep20",
        images, train_indices, train_labels, val_indices, train_imgs_uint8, device, args.seed,
    )
    cand_final = evaluate_candidate(
        ckpt_dir / "checkpoint_m2_vaegan_v2_stable.pth", "v2_stable_ep50",
        images, train_indices, train_labels, val_indices, train_imgs_uint8, device, args.seed,
    )

    # Select candidate with lower class-conditional FID (the generator used for Step 5 & comparison)
    chosen = cand_best if cand_best["cond_metrics"]["fid"] <= cand_final["cond_metrics"]["fid"] else cand_final
    print(f"\n>>> Selected VAE-GAN checkpoint: {chosen['label']} (Epoch {chosen['epoch']}, Cond FID={chosen['cond_metrics']['fid']:.2f})")

    # Save VAE-GAN plots
    print("\n=== Step 2: Generating VAE-GAN & Side-by-Side Comparison Figures ===")
    save_prior_grid(
        chosen["prior_imgs"][:64],
        out_dir / "vaegan_prior_64.png",
        f"VAE-GAN ({chosen['label']}) — 64 Unconditional Prior Samples N(0, I)",
    )
    save_class_cond_grid(
        chosen["cond_imgs"], chosen["cond_labels"],
        out_dir / "vaegan_class_cond_grid.png",
        f"VAE-GAN ({chosen['label']}) — Class-Conditional Samples (Ledoit-Wolf Gaussian on TRAIN μ)",
        cols=8,
    )

    copy_samples = np.stack([chosen["cond_imgs"][chosen["cond_labels"] == c][0] for c in range(10)], axis=0)
    copy_stats = run_copy_check(
        copy_samples, list(range(10)), train_imgs_uint8, train_labels, device,
        out_dir / "vaegan_copy_check.png",
    )

    # Load Milestone 1 VAE E3 for side-by-side comparison on identical VAL images/pairs
    vae_ckpt = torch.load(ckpt_dir / "checkpoint_E3.pth", map_location="cpu", weights_only=False)
    vae_model = VAE(latent_dim=128).to(device)
    vae_model.load_state_dict(vae_ckpt["model_state"])
    vae_model.eval()

    spec = json.loads((phase1_dir / "m2_shared_eval_indices.json").read_text())
    save_side_by_side_recons_and_interps(
        vae_model, chosen["model"], images, val_indices, val_labels, spec, device, out_dir,
    )
    save_failure_vs_stable_figure(
        ckpt_dir / "checkpoint_m2_vaegan_v1_naive.pth",
        chosen["model"], device, out_dir / "vaegan_failure_vs_stable.png", seed=args.seed,
    )

    # Step 3: Export synthetic pools to Drive for Persons 1, 2, 3 and Classifier Agreement
    print("\n=== Step 3: Exporting Synthetic Pools (100% & 10% TRAIN — Zero Label Leakage) ===")
    # A) 10k class-conditional (1,000/class) for Classifier Agreement
    np.savez_compressed(
        out_dir / "vaegan_class_cond_10k.npz",
        images=chosen["cond_imgs"], labels=chosen["cond_labels"],
    )

    # B) 12k class-conditional (1,200/class, fitted on 100% TRAIN) for Persons 2 & 3 (100% labels up to ratio 1.0)
    synth_100_imgs, synth_100_labels, _, _ = generate_class_conditional(
        chosen["model"].encoder, chosen["model"].decoder, images, train_indices, train_labels,
        samples_per_class=1200, latent_dim=128, device=device, seed=args.seed + 100,
    )
    np.savez_compressed(
        out_dir / "vaegan_synth_100pct_12k.npz",
        images=synth_100_imgs, labels=synth_100_labels,
    )

    # C) 1,200 class-conditional (120/class, fitted STRICTLY on 10% TRAIN subset!) for Persons 1 & 3 (10% labels)
    synth_10_imgs, synth_10_labels, _, shrinkages_10pct = generate_class_conditional(
        chosen["model"].encoder, chosen["model"].decoder, images, train_10pct_indices, train_10pct_labels,
        samples_per_class=120, latent_dim=128, device=device, seed=args.seed + 200,
    )
    np.savez_compressed(
        out_dir / "vaegan_synth_10pct_1200.npz",
        images=synth_10_imgs, labels=synth_10_labels,
    )
    print("Saved synthetic pools:")
    print(f"  - vaegan_class_cond_10k.npz   : {chosen['cond_imgs'].shape}")
    print(f"  - vaegan_synth_100pct_12k.npz : {synth_100_imgs.shape} (fitted on 100% TRAIN)")
    print(f"  - vaegan_synth_10pct_1200.npz : {synth_10_imgs.shape} (fitted ONLY on 10% TRAIN)")

    # Step 4: Write Table 2.3 CSV (partial — Classifier Agreement filled once Person 4 finishes) & Run Record JSON
    p1_rec = json.loads((phase1_dir / "m2_vae_e3_generation.json").read_text())

    table_rows = [
        {
            "model": "VAE (E3_Latent128)",
            "sampling": "Prior N(0,I)",
            "fid_10k": round(p1_rec["metrics"]["prior"]["fid"], 4),
            "kid_mean_10k": round(p1_rec["metrics"]["prior"]["kid_mean"], 6),
            "kid_std_10k": round(p1_rec["metrics"]["prior"]["kid_std"], 6),
            "classifier_agreement_pct": "N/A",
            "val_recon_mse": round(p1_rec["metrics"]["val_recon_mse_per_pixel"], 6),
            "training_time_s": round(p1_rec["training_time_seconds_m1"], 2),
        },
        {
            "model": "VAE (E3_Latent128)",
            "sampling": "Class-Conditional (Ledoit-Wolf)",
            "fid_10k": round(p1_rec["metrics"]["class_conditional"]["fid"], 4),
            "kid_mean_10k": round(p1_rec["metrics"]["class_conditional"]["kid_mean"], 6),
            "kid_std_10k": round(p1_rec["metrics"]["class_conditional"]["kid_std"], 6),
            "classifier_agreement_pct": "PENDING_PERSON_4",
            "val_recon_mse": round(p1_rec["metrics"]["val_recon_mse_per_pixel"], 6),
            "training_time_s": round(p1_rec["training_time_seconds_m1"], 2),
        },
        {
            "model": f"VAE-GAN ({chosen['label']})",
            "sampling": "Prior N(0,I)",
            "fid_10k": round(chosen["prior_metrics"]["fid"], 4),
            "kid_mean_10k": round(chosen["prior_metrics"]["kid_mean"], 6),
            "kid_std_10k": round(chosen["prior_metrics"]["kid_std"], 6),
            "classifier_agreement_pct": "N/A",
            "val_recon_mse": round(chosen["val_mse"], 6),
            "training_time_s": round(chosen["training_time"], 2),
        },
        {
            "model": f"VAE-GAN ({chosen['label']})",
            "sampling": "Class-Conditional (Ledoit-Wolf)",
            "fid_10k": round(chosen["cond_metrics"]["fid"], 4),
            "kid_mean_10k": round(chosen["cond_metrics"]["kid_mean"], 6),
            "kid_std_10k": round(chosen["cond_metrics"]["kid_std"], 6),
            "classifier_agreement_pct": "PENDING_PERSON_4",
            "val_recon_mse": round(chosen["val_mse"], 6),
            "training_time_s": round(chosen["training_time"], 2),
        },
    ]
    df_t23 = pd.DataFrame(table_rows)
    df_t23.to_csv(out_dir / "table_2_3_generation.csv", index=False)

    def _strip_cand(c):
        return {
            "label": c["label"],
            "epoch": c["epoch"],
            "checkpoint": c["ckpt_path"].name,
            "sha256": c["ckpt_sha256"],
            "val_recon_mse_per_pixel": c["val_mse"],
            "prior": c["prior_metrics"],
            "class_conditional": c["cond_metrics"],
            "generation_time_ms_per_image": {
                "prior": c["prior_gen_ms"],
                "class_conditional": c["cond_gen_ms"],
            },
            "training_time_seconds": c["training_time"],
        }

    eval_record = {
        "run_id": "m2_vaegan_evaluation",
        "member": args.member,
        "commit_hash": args.commit_hash,
        "selected_checkpoint": chosen["ckpt_path"].name,
        "selected_epoch": chosen["epoch"],
        "selected_sha256": chosen["ckpt_sha256"],
        "fid_kid_library": "torch-fidelity (InceptionV3 2048-dim, 10,000 generated vs 11,529 TRAIN)",
        "candidates_evaluated": [_strip_cand(cand_best), _strip_cand(cand_final)],
        "copy_check_rmse": copy_stats,
        "ledoit_wolf_shrinkage_100pct": chosen["shrinkages_100pct"],
        "ledoit_wolf_shrinkage_10pct": shrinkages_10pct,
    }
    (out_dir / "m2_vaegan_evaluation.json").write_text(json.dumps(eval_record, indent=2))

    print("\n=== TABLE 2.3 PREVIEW ===")
    print(df_t23.to_string(index=False))
    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
