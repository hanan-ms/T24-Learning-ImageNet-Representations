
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torch_fidelity

from vaegan import VAEGAN
from vae import vae_loss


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


class ImageSplitDataset(Dataset):
    """In-memory uint8 array -> float32 (3, 64, 64) in [0, 1]."""

    def __init__(self, images_uint8: np.ndarray, indices: np.ndarray):
        self.data = images_uint8[indices]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img = self.data[i].astype(np.float32) / 255.0
        return torch.from_numpy(img.transpose(2, 0, 1))


class Uint8TensorDataset(Dataset):
    def __init__(self, images_hwc_uint8: np.ndarray):
        self.images = images_hwc_uint8

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx].transpose(2, 0, 1).copy())


@torch.no_grad()
def evaluate_val_and_fid(
    model: VAEGAN,
    val_loader: DataLoader,
    train_imgs_uint8: np.ndarray,
    device: torch.device,
    compute_fid: bool,
    fid_num_samples: int = 2048,
    seed: int = 42,
):
    model.vae.eval()
    sq_err_sum = 0.0
    total_pixels = 0
    val_recon_sum = 0.0
    val_kl_sum = 0.0
    means = []

    for batch in val_loader:
        batch = batch.to(device)
        recon, mu, logvar = model.vae(batch)
        _, recon_sse, kl = vae_loss(recon, batch, mu, logvar, beta=1.0)
        n = batch.size(0)
        val_recon_sum += recon_sse.item() * n
        val_kl_sum += kl.item() * n
        det_recon = model.decoder(mu).clamp(0.0, 1.0)
        sq_err_sum += (det_recon - batch).pow(2).sum().item()
        total_pixels += batch.numel()
        means.append(mu.cpu())

    mu_var = torch.cat(means, dim=0).var(dim=0, unbiased=False)
    active_units = int((mu_var > 0.01).sum().item())
    val_mse = sq_err_sum / total_pixels
    val_recon = val_recon_sum / len(val_loader.dataset)
    val_kl = val_kl_sum / len(val_loader.dataset)

    fid_val = None
    if compute_fid:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((fid_num_samples, model.latent_dim)).astype(np.float32)
        gen = np.empty((fid_num_samples, 64, 64, 3), dtype=np.uint8)
        for start in range(0, fid_num_samples, 256):
            end = min(start + 256, fid_num_samples)
            zb = torch.from_numpy(z[start:end]).to(device)
            imgs = model.decoder(zb).clamp(0.0, 1.0)
            gen[start:end] = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

        metrics = torch_fidelity.calculate_metrics(
            input1=Uint8TensorDataset(gen),
            input2=Uint8TensorDataset(train_imgs_uint8),
            cuda=(device.type == "cuda"),
            isc=False,
            fid=True,
            kid=False,
            batch_size=128,
            verbose=False,
        )
        fid_val = float(metrics["frechet_inception_distance"])

    return {
        "val_mse": val_mse,
        "val_recon": val_recon,
        "val_kl": val_kl,
        "active_units": active_units,
        "fid_2048": fid_val,
    }


@torch.no_grad()
def save_sample_grid(model: VAEGAN, device: torch.device, save_path: Path, title: str, seed: int = 42):
    model.vae.eval()
    rng = np.random.default_rng(seed)
    z = torch.from_numpy(rng.standard_normal((64, model.latent_dim)).astype(np.float32)).to(device)
    imgs = model.decoder(z).clamp(0.0, 1.0)
    imgs_np = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    fig, axes = plt.subplots(8, 8, figsize=(9.5, 9.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs_np[i])
        ax.axis("off")
    fig.suptitle(title, fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history: list, save_path: Path, run_name: str):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Adversarial & Discriminator Loss
    ax = axes[0, 0]
    ax.plot(epochs, [r["d_loss"] for r in history], label="Discriminator Loss", linewidth=2, color="#1d4ed8")
    ax.plot(epochs, [r["g_adv_loss"] for r in history], label="Generator Adv Loss", linewidth=2, color="#dc2626")
    ax.set(title="Adversarial Losses (G vs D)", xlabel="Epoch", ylabel="BCE Loss")
    ax.grid(alpha=0.25)
    ax.legend()

    # 2. Discriminator P(real) vs P(fake)
    ax = axes[0, 1]
    ax.plot(epochs, [r["d_real_prob"] for r in history], label="D(real)", linewidth=2, color="#059669")
    ax.plot(epochs, [r["d_recon_prob"] for r in history], label="D(recon)", linewidth=2, color="#d97706")
    ax.plot(epochs, [r["d_prior_prob"] for r in history], label="D(prior)", linewidth=2, color="#dc2626", linestyle="--")
    ax.axhline(0.5, color="#64748b", linestyle=":", linewidth=1.2, label="Ideal balance (0.5)")
    ax.set(title="Discriminator Probabilities", xlabel="Epoch", ylabel="Mean P(real)", ylim=(0.0, 1.05))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # 3. Reconstruction & KL Loss
    ax = axes[1, 0]
    ax.plot(epochs, [r["train_recon"] for r in history], label="Train Recon SSE", linewidth=2, color="#2563eb")
    ax.plot(epochs, [r["val_recon"] for r in history], label="VAL Recon SSE", linewidth=2, color="#7c3aed")
    ax.plot(epochs, [r["val_kl"] for r in history], label="VAL KL", linewidth=2, color="#0d9488", linestyle="--")
    ax.set(title="Reconstruction SSE & KL Divergence", xlabel="Epoch", ylabel="Loss per image")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # 4. FID during training (2,048 prior samples)
    ax = axes[1, 1]
    fid_pts = [(r["epoch"], r["fid_2048"]) for r in history if r["fid_2048"] is not None]
    if fid_pts:
        fx, fy = zip(*fid_pts)
        ax.plot(fx, fy, marker="o", linewidth=2.2, color="#b91c1c", label="Prior FID (2,048 imgs)")
        for x_pt, y_pt in fid_pts:
            ax.annotate(f"{y_pt:.1f}", (x_pt, y_pt), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set(title="FID During Training (2,048 Prior Samples vs TRAIN)", xlabel="Epoch", ylabel="FID (lower is better)")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.suptitle(f"VAE-GAN Training Curves — {run_name}", fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


PRESETS = {
    "naive": {
        "run_name": "m2_vaegan_v1_naive",
        "epochs": 15,
        "warmup_epochs": 0,
        "use_spectral_norm": False,
        "lr_g": 1e-3,
        "lr_d": 1e-3,
        "beta1": 0.9,
        "beta2": 0.999,
        "real_label": 1.0,
        "beta_kl": 1.0,
        "lambda_recon": 1.0,
        "lambda_fm": 0.0,
        "lambda_adv": 50.0,
        "grad_clip": 0.0,
        "fid_every": 5,
    },
    "stable": {
        "run_name": "m2_vaegan_v2_stable",
        "epochs": 50,
        "warmup_epochs": 5,
        "use_spectral_norm": True,
        "lr_g": 3e-4,
        "lr_d": 1e-4,
        "beta1": 0.5,
        "beta2": 0.999,
        "real_label": 0.9,
        "beta_kl": 1.0,
        "lambda_recon": 1.0,
        "lambda_fm": 250.0,
        "lambda_adv": 15.0,
        "grad_clip": 5.0,
        "fid_every": 5,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["naive", "stable"], required=True)
    parser.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    parser.add_argument("--ckpt-dir", default="/content/drive/MyDrive/T24_Milestone_2/checkpoints")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase2_vaegan")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--member", default="Malak Sherif Mahmoud")
    parser.add_argument("--commit-hash", default="TBD")
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])
    cfg.update({
        "preset": args.preset,
        "latent_dim": args.latent_dim,
        "batch_size": args.batch_size,
        "seed": args.seed,
    })

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting {cfg['run_name']} on {device} ===")
    print(json.dumps(cfg, indent=2))

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir) / cfg["run_name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load entire dataset into RAM (fast on Colab)
    images = np.load(data_dir / "images.npy")
    train_indices = np.load(data_dir / "train_indices.npy")
    val_indices = np.load(data_dir / "val_indices.npy")
    train_imgs_uint8 = images[train_indices]

    train_ds = ImageSplitDataset(images, train_indices)
    val_ds = ImageSplitDataset(images, val_indices)
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=shuffle_gen, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = VAEGAN(latent_dim=args.latent_dim, use_spectral_norm=cfg["use_spectral_norm"]).to(device)
    opt_g = torch.optim.Adam(model.vae.parameters(), lr=cfg["lr_g"], betas=(cfg["beta1"], cfg["beta2"]))
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=cfg["lr_d"], betas=(cfg["beta1"], cfg["beta2"]))
    bce = nn.BCEWithLogitsLoss()

    ckpt_path = ckpt_dir / f"checkpoint_{cfg['run_name']}.pth"
    best_ckpt_path = ckpt_dir / f"checkpoint_{cfg['run_name']}_best_fid.pth"

    start_epoch = 0
    global_step = 0
    total_time = 0.0
    peak_mem_mb = 0.0
    history = []
    best_fid = float("inf")
    best_fid_epoch = None
    failure_note = None

    if ckpt_path.is_file():
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model_state"])
        opt_g.load_state_dict(c["opt_g_state"])
        opt_d.load_state_dict(c["opt_d_state"])
        start_epoch = c["epoch"]
        global_step = c["global_step"]
        total_time = c["training_time"]
        peak_mem_mb = c["peak_memory_mb"]
        history = c["history"]
        best_fid = c.get("best_fid", float("inf"))
        best_fid_epoch = c.get("best_fid_epoch", None)
        torch.set_rng_state(c["torch_rng_state"])
        shuffle_gen.set_state(c["loader_rng_state"])
        if device.type == "cuda" and c.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(c["cuda_rng_states"])
        print(f"Resuming {cfg['run_name']} from epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["epochs"]):
        ep_num = epoch + 1
        use_adv = ep_num > cfg["warmup_epochs"]

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model.vae.train()
        d_loss_sum = g_adv_sum = fm_sum = recon_sum = kl_sum = 0.0
        d_real_p_sum = d_rec_p_sum = d_pri_p_sum = 0.0
        n_total = 0

        for real in train_loader:
            real = real.to(device)
            bsz = real.size(0)
            n_total += bsz
            global_step += 1

            # --- Turn 1: Update Discriminator ---
            if use_adv:
                model.discriminator.train()
                for p in model.discriminator.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)

                with torch.no_grad():
                    recon_det, mu_det, _ = model.vae(real)
                    z_prior_det = torch.randn_like(mu_det)
                    prior_det = model.decoder(z_prior_det)

                all_imgs = torch.cat([real, recon_det, prior_det], dim=0)
                all_logits, _ = model.discriminator(all_imgs)
                logit_r, logit_rec, logit_pri = all_logits.split(bsz, dim=0)

                real_targets = torch.full((bsz,), cfg["real_label"], device=device)
                fake_targets = torch.zeros((bsz,), device=device)

                loss_d_real = bce(logit_r, real_targets)
                loss_d_fake = 0.5 * (bce(logit_rec, fake_targets) + bce(logit_pri, fake_targets))
                loss_d = loss_d_real + loss_d_fake

                if not torch.isfinite(loss_d).item():
                    failure_note = f"Non-finite D loss at epoch {ep_num}, step {global_step}"
                    raise ValueError(failure_note)

                loss_d.backward()
                if cfg["grad_clip"] > 0:
                    nn.utils.clip_grad_norm_(model.discriminator.parameters(), cfg["grad_clip"])
                opt_d.step()

                d_loss_sum += loss_d.item() * bsz
                with torch.no_grad():
                    d_real_p_sum += torch.sigmoid(logit_r).mean().item() * bsz
                    d_rec_p_sum += torch.sigmoid(logit_rec).mean().item() * bsz
                    d_pri_p_sum += torch.sigmoid(logit_pri).mean().item() * bsz
            else:
                d_real_p_sum += 0.5 * bsz
                d_rec_p_sum += 0.5 * bsz
                d_pri_p_sum += 0.5 * bsz

            # --- Turn 2: Update Encoder + Decoder ---
            opt_g.zero_grad(set_to_none=True)
            recon, mu, logvar = model.vae(real)
            _, recon_sse, kl = vae_loss(recon, real, mu, logvar, beta=cfg["beta_kl"])

            if use_adv:
                # Freeze D weights & spectral-norm u vectors during Turn 2 (no BN/Dropout in D)
                model.discriminator.eval()
                for p in model.discriminator.parameters():
                    p.requires_grad_(False)

                z_prior = torch.randn_like(mu)
                prior_fake = model.decoder(z_prior)

                with torch.no_grad():
                    _, feat_real = model.discriminator(real)

                fake_both = torch.cat([recon, prior_fake], dim=0)
                logits_fake, feats_fake = model.discriminator(fake_both)
                logit_rec_g, logit_pri_g = logits_fake.split(bsz, dim=0)
                feat_rec, _ = feats_fake.split(bsz, dim=0)

                ones = torch.ones((bsz,), device=device)
                loss_adv = 0.5 * (bce(logit_rec_g, ones) + bce(logit_pri_g, ones))
                loss_fm = F.mse_loss(feat_rec, feat_real, reduction="mean")

                loss_g = (
                    cfg["lambda_recon"] * recon_sse
                    + cfg["beta_kl"] * kl
                    + cfg["lambda_fm"] * loss_fm
                    + cfg["lambda_adv"] * loss_adv
                )
                g_adv_sum += loss_adv.item() * bsz
                fm_sum += loss_fm.item() * bsz
            else:
                loss_g = cfg["lambda_recon"] * recon_sse + cfg["beta_kl"] * kl

            if not torch.isfinite(loss_g).item():
                failure_note = f"Non-finite G loss at epoch {ep_num}, step {global_step}"
                raise ValueError(failure_note)

            loss_g.backward()
            if cfg["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.vae.parameters(), cfg["grad_clip"])
            opt_g.step()

            recon_sum += recon_sse.item() * bsz
            kl_sum += kl.item() * bsz

        if device.type == "cuda":
            torch.cuda.synchronize()
            used_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_mem_mb = max(peak_mem_mb, used_mem)
        else:
            used_mem = 0.0

        ep_train_time = time.perf_counter() - t0
        total_time += ep_train_time

        do_fid = (ep_num == 1) or (ep_num % cfg["fid_every"] == 0) or (ep_num == cfg["epochs"])
        val_stats = evaluate_val_and_fid(
            model, val_loader, train_imgs_uint8, device,
            compute_fid=do_fid, fid_num_samples=2048, seed=args.seed,
        )

        row = {
            "epoch": ep_num,
            "use_adv": use_adv,
            "d_loss": d_loss_sum / n_total,
            "g_adv_loss": g_adv_sum / n_total,
            "fm_loss": fm_sum / n_total,
            "train_recon": recon_sum / n_total,
            "train_kl": kl_sum / n_total,
            "d_real_prob": d_real_p_sum / n_total,
            "d_recon_prob": d_rec_p_sum / n_total,
            "d_prior_prob": d_pri_p_sum / n_total,
            "val_mse": val_stats["val_mse"],
            "val_recon": val_stats["val_recon"],
            "val_kl": val_stats["val_kl"],
            "active_units": val_stats["active_units"],
            "fid_2048": val_stats["fid_2048"],
            "epoch_train_time_s": ep_train_time,
            "peak_memory_mb": used_mem,
        }
        history.append(row)

        if val_stats["fid_2048"] is not None and val_stats["fid_2048"] < best_fid:
            best_fid = val_stats["fid_2048"]
            best_fid_epoch = ep_num
            torch.save({
                "epoch": ep_num,
                "config": cfg,
                "model_state": model.state_dict(),
                "best_fid_2048": best_fid,
                "training_time": total_time,
                "peak_memory_mb": peak_mem_mb,
            }, best_ckpt_path)

        # Save resumable latest checkpoint every epoch
        torch.save({
            "epoch": ep_num,
            "global_step": global_step,
            "config": cfg,
            "model_state": model.state_dict(),
            "opt_g_state": opt_g.state_dict(),
            "opt_d_state": opt_d.state_dict(),
            "history": history,
            "training_time": total_time,
            "peak_memory_mb": peak_mem_mb,
            "best_fid": best_fid,
            "best_fid_epoch": best_fid_epoch,
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": shuffle_gen.get_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }, ckpt_path)

        fid_str = f" | FID(2k): {val_stats['fid_2048']:.2f}" if val_stats["fid_2048"] is not None else ""
        print(
            f"Ep {ep_num:02d}/{cfg['epochs']} | "
            f"D: {row['d_loss']:.3f} [r={row['d_real_prob']:.2f}, f={row['d_prior_prob']:.2f}] | "
            f"G_adv: {row['g_adv_loss']:.3f} | "
            f"VAL MSE: {row['val_mse']:.5f} | "
            f"Act: {row['active_units']}/{args.latent_dim}{fid_str} | {ep_train_time:.1f}s"
        )

    # Save curves and sample grid
    save_training_curves(history, out_dir / f"{cfg['run_name']}_curves.png", cfg["run_name"])
    save_sample_grid(
        model, device, out_dir / f"{cfg['run_name']}_prior_64.png",
        f"{cfg['run_name']} — 64 Prior Samples (Epoch {cfg['epochs']})",
        seed=args.seed,
    )

    latest_sha = sha256_file(ckpt_path)
    best_sha = sha256_file(best_ckpt_path) if best_ckpt_path.is_file() else None

    vae_params = sum(p.numel() for p in model.vae.parameters())
    disc_params = sum(p.numel() for p in model.discriminator.parameters())
    final = history[-1]

    run_record = {
        "run_id": cfg["run_name"],
        "member": args.member,
        "commit_hash": args.commit_hash,
        "status": "failed_or_unstable" if args.preset == "naive" else "completed_stable",
        "config": cfg,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "parameters": {
            "vae_total": vae_params,
            "encoder": sum(p.numel() for p in model.encoder.parameters()),
            "decoder": sum(p.numel() for p in model.decoder.parameters()),
            "discriminator": disc_params,
            "vaegan_total": vae_params + disc_params,
        },
        "training_time_seconds": total_time,
        "peak_gpu_memory_mb": peak_mem_mb,
        "checkpoints": {
            "final": {"filename": ckpt_path.name, "sha256": latest_sha},
            "best_fid": {"filename": best_ckpt_path.name, "epoch": best_fid_epoch, "fid_2048": best_fid, "sha256": best_sha},
        },
        "final_metrics": final,
        "history": history,
    }

    json_path = out_dir / f"{cfg['run_name']}.json"
    json_path.write_text(json.dumps(run_record, indent=2))
    print(f"\n=== FINISHED {cfg['run_name']} ===")
    print(f"Total training time: {total_time:.1f}s | Peak GPU mem: {peak_mem_mb:.1f} MB")
    print(f"Best FID (2,048 imgs): {best_fid:.2f} at epoch {best_fid_epoch}")
    print(f"Final checkpoint SHA-256: {latest_sha}")
    if best_sha:
        print(f"Best-FID checkpoint SHA-256: {best_sha}")
    print(f"Saved run record & plots to: {out_dir}")


if __name__ == "__main__":
    main()
