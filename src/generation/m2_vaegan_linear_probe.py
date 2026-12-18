"""Milestone 2 — Person 5, Phase 3B: Linear Probe on Frozen VAE-GAN Encoder (Table 2.4).

Follows Person 4's (Basant) exact Milestone 1 protocol (src/probes/extract_features.py
and src/probes/train_probe.py) unchanged for a strictly fair representation comparison:
- Frozen encoder posterior means mu(x) on un-augmented images
- Standardization statistics fitted on TRAIN only
- nn.Linear(128, 10), Adam(lr=0.003, weight_decay=0.0), batch_size=256
- max_steps=3000, eval_every=50, patience=10 on VAL macro-F1, seed=0
- TEST evaluated once on the best-on-VAL weights
- Saves checkpoint compatible with src/probes/evaluate_probe.py
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


# Milestone 1 VAE E3 Linear Probe results (Basant, linear_final_ckpt.json)
M1_VAE_LINEAR_PROBE = {
    "val_accuracy": 0.46916471506635443,
    "val_macro_f1": 0.4640780480514913,
    "test_accuracy": 0.398,
    "test_macro_f1": 0.3945035975280172,
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).float() / 255.0
    return x.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def encode_means(encoder: nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        x = to_tensor(images[start:start + batch_size]).to(device)
        mean, _logvar = encoder(x)
        out.append(mean.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    preds = [model(x[i:i + batch_size]).argmax(dim=1) for i in range(0, len(x), batch_size)]
    return torch.cat(preds).cpu().numpy()


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def save_comparison_plot(m1_scores: dict, vaegan_scores: dict, vaegan_label: str, save_path: Path):
    labels = ["VAL Accuracy", "VAL Macro-F1", "TEST Accuracy", "TEST Macro-F1"]
    vae_vals = [
        m1_scores["val_accuracy"],
        m1_scores["val_macro_f1"],
        m1_scores["test_accuracy"],
        m1_scores["test_macro_f1"],
    ]
    gan_vals = [
        vaegan_scores["val_accuracy"],
        vaegan_scores["val_macro_f1"],
        vaegan_scores["test_accuracy"],
        vaegan_scores["test_macro_f1"],
    ]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    b1 = ax.bar(x - width / 2, vae_vals, width, label="VAE (E3) Encoder", color="#2563eb")
    b2 = ax.bar(x + width / 2, gan_vals, width, label=f"VAE-GAN ({vaegan_label}) Encoder", color="#059669")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    ax.set_ylabel("Score")
    ax.set_title("Table 2.4: Linear Probe Comparison (Frozen VAE vs VAE-GAN Encoder)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(vae_vals), max(gan_vals)) + 0.12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    p.add_argument("--ckpt-dir", default="/content/drive/MyDrive/T24_Milestone_2/checkpoints")
    p.add_argument("--phase3-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase3_vaegan_eval")
    p.add_argument("--vaegan-ckpt", default=None, help="Optional explicit path; auto-read from Phase 3A if omitted")
    p.add_argument("--repo-dir", default="/content")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--member", default="Malak")
    p.add_argument("--commit-hash", default="TBD")
    args = p.parse_args()

    sys.path.insert(0, args.repo_dir)
    sys.path.insert(0, os.path.join(args.repo_dir, "src", "generation"))
    from vaegan import VAEGAN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.phase3_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve selected VAE-GAN checkpoint automatically from Phase 3A
    if args.vaegan_ckpt is not None:
        vaegan_ckpt_path = Path(args.vaegan_ckpt)
        vaegan_label = vaegan_ckpt_path.stem
    else:
        eval_json = out_dir / "m2_vaegan_evaluation.json"
        if not eval_json.is_file():
            raise FileNotFoundError(
                f"{eval_json} not found. Run m2_vaegan_eval_and_compare.py first or pass --vaegan-ckpt."
            )
        eval_info = json.loads(eval_json.read_text())
        vaegan_ckpt_path = ckpt_dir / eval_info["selected_checkpoint"]
        vaegan_label = f"ep{eval_info['selected_epoch']}"

    print(f"=== Step 1: Extracting frozen features from {vaegan_ckpt_path.name} on {device} ===")

    # Load dataset splits
    images = np.load(data_dir / "images.npy")
    labels = pd.read_csv(data_dir / "metadata.csv")["label"].to_numpy()
    train_idx = np.load(data_dir / "train_indices.npy")
    val_idx = np.load(data_dir / "val_indices.npy")
    test_images = np.load(data_dir / "test_images.npy")
    test_labels = pd.read_csv(data_dir / "test_metadata.csv")["label"].to_numpy()
    assert len(images) == len(labels) and len(test_images) == len(test_labels) == 500
    assert len(np.intersect1d(train_idx, val_idx)) == 0

    # Load frozen VAE-GAN encoder
    ckpt = torch.load(vaegan_ckpt_path, map_location="cpu", weights_only=False)
    latent_dim = int(ckpt["config"]["latent_dim"])
    use_sn = bool(ckpt["config"].get("use_spectral_norm", True))
    vaegan = VAEGAN(latent_dim=latent_dim, use_spectral_norm=use_sn)
    vaegan.load_state_dict(ckpt["model_state"])
    encoder = vaegan.encoder.to(device)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_enc = time.perf_counter()

    z_train = encode_means(encoder, images[train_idx], device)
    z_val = encode_means(encoder, images[val_idx], device)
    z_test = encode_means(encoder, test_images, device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - t_enc
    enc_peak_mib = torch.cuda.max_memory_allocated() / (2 ** 20) if device.type == "cuda" else None
    assert np.isfinite(z_train).all() and np.isfinite(z_val).all() and np.isfinite(z_test).all()

    vaegan_ckpt_sha = sha256_of(vaegan_ckpt_path)
    feats_path = out_dir / "features_vaegan.npz"
    np.savez_compressed(
        feats_path,
        z_train=z_train, y_train=labels[train_idx], train_indices=train_idx,
        z_val=z_val, y_val=labels[val_idx], val_indices=val_idx,
        z_test=z_test, y_test=test_labels,
        checkpoint_sha256=np.array(vaegan_ckpt_sha),
        latent_dim=np.array(latent_dim),
    )

    feats_info = {
        "checkpoint": str(vaegan_ckpt_path),
        "checkpoint_sha256": vaegan_ckpt_sha,
        "vaegan_config": ckpt["config"],
        "latent_dim": latent_dim,
        "shapes": {"train": list(z_train.shape), "val": list(z_val.shape), "test": list(z_test.shape)},
        "encode_seconds_all_splits": encode_seconds,
        "peak_gpu_memory_mib": enc_peak_mib,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "active_units_val": int((z_val.var(axis=0) > 0.01).sum()),
    }
    (out_dir / "features_vaegan_info.json").write_text(json.dumps(feats_info, indent=2))
    print(f"Encoded all splits in {encode_seconds:.2f}s | Active units (VAL): {feats_info['active_units_val']}/{latent_dim}")

    # === Step 2: Train Linear Probe (exact Milestone 1 protocol) ===
    print("\n=== Step 2: Training Linear Probe (identical Milestone 1 protocol) ===")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    y_train = labels[train_idx]
    y_val = labels[val_idx]
    y_test = test_labels

    # Standardise using TRAIN statistics ONLY
    mean = z_train.mean(axis=0)
    std = z_train.std(axis=0) + 1e-8
    z_train_s, z_val_s, z_test_s = [(z - mean) / std for z in (z_train, z_val, z_test)]

    to_t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    x_fit, t_fit = to_t(z_train_s), to_t(y_train, torch.long)
    x_val, x_test = to_t(z_val_s), to_t(z_test_s)

    model = nn.Linear(latent_dim, 10).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    n = len(x_fit)
    order, pos = torch.randperm(n, generator=gen), 0

    best = {"macro_f1": -1.0, "step": 0, "state": None}
    curve, checks_without_gain, step = [], 0, 0
    t0 = time.perf_counter()

    while step < args.max_steps:
        if pos >= n:
            order, pos = torch.randperm(n, generator=gen), 0
        idx = order[pos:pos + args.batch_size].to(device)
        pos += args.batch_size

        model.train()
        loss = loss_fn(model(x_fit[idx]), t_fit[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1

        if step % args.eval_every == 0 or step == args.max_steps:
            val = scores(y_val, predict(model, x_val))
            curve.append({"step": step, "train_loss": float(loss.item()), **{f"val_{k}": v for k, v in val.items()}})
            if val["macro_f1"] > best["macro_f1"]:
                best = {"macro_f1": val["macro_f1"], "step": step, "state": copy.deepcopy(model.state_dict())}
                checks_without_gain = 0
            else:
                checks_without_gain += 1
                if checks_without_gain >= args.patience:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (2 ** 20) if device.type == "cuda" else None

    # Restore best-on-VAL weights and evaluate once on TEST
    model.load_state_dict(best["state"])
    val_scores = scores(y_val, predict(model, x_val))
    test_pred = predict(model, x_test)
    test_scores = scores(y_test, test_pred)

    metrics = {
        "val_accuracy": val_scores["accuracy"],
        "val_macro_f1": val_scores["macro_f1"],
        "test_accuracy": test_scores["accuracy"],
        "test_macro_f1": test_scores["macro_f1"],
    }

    # Save checkpoint in Basant's exact schema (compatible with src/probes/evaluate_probe.py)
    probe_ckpt_path = ckpt_dir / "vaegan_linear_probe_ckpt.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "probe": "linear",
        "hidden": 256,
        "dropout": 0.0,
        "in_dim": int(latent_dim),
        "feature_mean": torch.from_numpy(mean.astype(np.float32)),
        "feature_std": torch.from_numpy(std.astype(np.float32)),
        "vae_checkpoint_sha256": vaegan_ckpt_sha,
        "run_name": "m2_vaegan_linear_probe",
    }, probe_ckpt_path)
    weights_sha = sha256_of(probe_ckpt_path)

    # Inference timing
    t1 = time.perf_counter()
    for _ in range(20):
        predict(model, x_val)
    if device.type == "cuda":
        torch.cuda.synchronize()
    probe_ms = (time.perf_counter() - t1) / (20 * len(x_val)) * 1000.0
    n_imgs_all = len(z_train) + len(z_val) + len(z_test)
    encoder_ms = encode_seconds / n_imgs_all * 1000.0

    # Save run record JSON (matching Basant's schema)
    record = {
        "run_name": "m2_vaegan_linear_probe",
        "member": args.member,
        "commit": args.commit_hash,
        "model": f"linear probe on frozen VAE-GAN ({vaegan_label}) encoder (latent mean, 128-d)",
        "config": {
            "features": str(feats_path),
            "vaegan_checkpoint": vaegan_ckpt_path.name,
            "vaegan_checkpoint_sha256": vaegan_ckpt_sha,
            "probe": "linear",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "eval_every": args.eval_every,
            "patience": args.patience,
            "seed": args.seed,
            "eval_test": True,
        },
        "labelled_train_images": int(n),
        "seed": args.seed,
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "steps_run": step,
        "best_step": best["step"],
        "training_time_seconds": train_seconds,
        "peak_gpu_memory_mib": peak_mib,
        "inference_ms_per_image_probe": probe_ms,
        "inference_ms_per_image_encoder": encoder_ms,
        "metrics": metrics,
        "predictions": {"test_true": y_test.tolist(), "test_pred": test_pred.tolist()},
        "weights_path": str(probe_ckpt_path),
        "weights_sha256": weights_sha,
        "curve": curve,
    }
    (out_dir / "m2_vaegan_linear_probe.json").write_text(json.dumps(record, indent=2))

    # Build Table 2.4 CSV
    df_t24 = pd.DataFrame([
        {
            "encoder": "VAE (E3_Latent128) — M1",
            "val_accuracy": round(M1_VAE_LINEAR_PROBE["val_accuracy"], 4),
            "val_macro_f1": round(M1_VAE_LINEAR_PROBE["val_macro_f1"], 4),
            "test_accuracy": round(M1_VAE_LINEAR_PROBE["test_accuracy"], 4),
            "test_macro_f1": round(M1_VAE_LINEAR_PROBE["test_macro_f1"], 4),
        },
        {
            "encoder": f"VAE-GAN ({vaegan_label}) — M2",
            "val_accuracy": round(metrics["val_accuracy"], 4),
            "val_macro_f1": round(metrics["val_macro_f1"], 4),
            "test_accuracy": round(metrics["test_accuracy"], 4),
            "test_macro_f1": round(metrics["test_macro_f1"], 4),
        },
    ])
    df_t24.to_csv(out_dir / "table_2_4_representation.csv", index=False)

    save_comparison_plot(M1_VAE_LINEAR_PROBE, metrics, vaegan_label, out_dir / "comparison_linear_probe.png")

    print("\n=== TABLE 2.4: REPRESENTATION COMPARISON ===")
    print(df_t24.to_string(index=False))
    print(f"\nBest step: {best['step']}/{step} | Probe train time: {train_seconds:.2f}s")
    print("\nReady-to-paste line for results/checkpoints.csv:")
    print(
        f"vaegan_linear_probe_ckpt.pt,Linear probe on VAE-GAN ({vaegan_label}) encoder,"
        f"m2_vaegan_linear_probe,Google Drive: T24_Milestone_2/checkpoints/vaegan_linear_probe_ckpt.pt,"
        f"{weights_sha},{metrics['val_macro_f1']:.4f},{metrics['test_macro_f1']:.4f},{args.member}"
    )


if __name__ == "__main__":
    main()
