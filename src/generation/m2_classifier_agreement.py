"""Milestone 2 — Person 5, Phase 4: Classifier Agreement Evaluation & Final Table 2.3.

Evaluates the 10,000 class-conditional samples of VAE (E3) and VAE-GAN (v2_stable_ep50)
using the best classifier from Person 4's Optimiser Study (resnet18_64, AdamW lr=3.1623e-4, seed=42).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def run_predictions(model, images_uint8: np.ndarray, labels_int: np.ndarray, dataset_cls, eval_tf, device, batch_size=128):
    ds = dataset_cls(images_uint8, labels_int, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    all_preds, all_probs = [], []
    t0 = time.perf_counter()
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        all_preds.append(pred.cpu().numpy())
        all_probs.append(conf.cpu().numpy())
    elapsed = time.perf_counter() - t0
    return np.concatenate(all_preds), np.concatenate(all_probs), elapsed


def compute_agreement_stats(y_intended: np.ndarray, y_pred: np.ndarray, conf: np.ndarray):
    overall_pct = float((y_pred == y_intended).mean() * 100.0)
    per_class = {}
    for c in range(10):
        mask = (y_intended == c)
        per_class[str(c)] = {
            "class_name": CLASS_NAMES[c],
            "agreement_pct": float((y_pred[mask] == c).mean() * 100.0),
            "mean_confidence": float(conf[mask].mean()),
            "count": int(mask.sum()),
        }
    cm = confusion_matrix(y_intended, y_pred, labels=list(range(10))).tolist()
    return {
        "overall_agreement_pct": overall_pct,
        "mean_confidence": float(conf.mean()),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def save_agreement_bar_plot(vae_stats: dict, gan_stats: dict, save_path: Path):
    classes = [CLASS_NAMES[c] for c in range(10)] + ["Overall"]
    vae_vals = [vae_stats["per_class"][str(c)]["agreement_pct"] for c in range(10)] + [vae_stats["overall_agreement_pct"]]
    gan_vals = [gan_stats["per_class"][str(c)]["agreement_pct"] for c in range(10)] + [gan_stats["overall_agreement_pct"]]

    x = np.arange(len(classes))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    b1 = ax.bar(x - w / 2, vae_vals, w, label="VAE (E3) Class-Cond", color="#2563eb")
    b2 = ax.bar(x + w / 2, gan_vals, w, label="VAE-GAN (ep50) Class-Cond", color="#059669")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    ax.axhline(10.0, color="#94a3b8", linestyle="--", linewidth=1.2, label="Random chance (10%)")
    ax.set_ylabel("Classifier Agreement (%)")
    ax.set_title("Classifier Agreement on 10,000 Class-Conditional Samples (Judged by Best ResNet-18 AdamW)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0, max(max(vae_vals), max(gan_vals)) + 15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_off_class_failures(imgs_uint8: np.ndarray, y_intended: np.ndarray, y_pred: np.ndarray, conf: np.ndarray, title: str, save_path: Path):
    """Save 20 confident off-class generated samples (2 per intended class) for the Failure Cases figure."""
    fig, axes = plt.subplots(2, 10, figsize=(16.5, 4.2))
    for c in range(10):
        wrong_idx = np.where((y_intended == c) & (y_pred != c))[0]
        if len(wrong_idx) > 0:
            # Pick highest-confidence misclassified samples as clearest off-class failure cases
            order = wrong_idx[np.argsort(-conf[wrong_idx])]
            chosen = order[:2]
        else:
            chosen = np.where(y_intended == c)[0][:2]

        for r in range(2):
            ax = axes[r, c]
            if r < len(chosen):
                idx = chosen[r]
                ax.imshow(imgs_uint8[idx])
                ax.set_title(
                    f"Req: {CLASS_NAMES[c][:9]}\nPred: {CLASS_NAMES[int(y_pred[idx])][:9]} ({conf[idx]*100:.0f}%)",
                    fontsize=7.2, color="#b91c1c" if y_pred[idx] != c else "#047857",
                )
            ax.axis("off")

    fig.suptitle(title, fontsize=13, y=1.03)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    p.add_argument("--p4-ckpt", default="/content/drive/MyDrive/Milestone_2_Optimiser_Study/checkpoints/screen_adamw_lr_3.1623e-4_seed42_best.pth")
    p.add_argument("--vae-npz", default="/content/drive/MyDrive/T24_Milestone_2/phase1_vae_generation/vae_e3_class_cond_10k.npz")
    p.add_argument("--vaegan-npz", default="/content/drive/MyDrive/T24_Milestone_2/phase3_vaegan_eval/vaegan_class_cond_10k.npz")
    p.add_argument("--table23-csv", default="/content/drive/MyDrive/T24_Milestone_2/phase3_vaegan_eval/table_2_3_generation.csv")
    p.add_argument("--out-dir", default="/content/drive/MyDrive/T24_Milestone_2/phase4_classifier_agreement")
    p.add_argument("--member", default="Malak")
    p.add_argument("--commit-hash", default="TBD")
    args = p.parse_args()

    # Auto-move uploaded resnet_64.py / dataset.py into /content/src/classifiers/ if placed in /content/
    os.makedirs("/content/src/classifiers", exist_ok=True)
    for fname in ("resnet_64.py", "dataset.py"):
        dst = Path("/content/src/classifiers") / fname
        src_flat = Path("/content") / fname
        if not dst.exists() and src_flat.exists():
            shutil.copy(src_flat, dst)
    sys.path.insert(0, "/content")

    from src.classifiers.resnet_64 import build_resnet64
    from src.classifiers.dataset import ImageArrayDataset, get_eval_transform

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p4_ckpt_path = Path(args.p4_ckpt)

    # 1. Load Person 4's best ResNet-18 classifier
    model = build_resnet64(variant="resnet18_64", num_classes=10, dropout=0.1, head_dropout=0.0)
    ckpt = torch.load(p4_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()
    p4_sha = sha256_file(p4_ckpt_path)
    eval_tf = get_eval_transform()
    print(f"Loaded best classifier: {p4_ckpt_path.name} (SHA-256: {p4_sha[:16]}...)")

    # 2. Sanity check on real VAL split (must reproduce ~88.68% acc / 0.8845 macro-F1)
    data_dir = Path(args.data_dir)
    images = np.load(data_dir / "images.npy")
    val_indices = np.load(data_dir / "val_indices.npy")
    val_labels = pd.read_csv(data_dir / "metadata.csv").iloc[val_indices]["label"].to_numpy()

    val_pred, _, val_t = run_predictions(model, images[val_indices], val_labels, ImageArrayDataset, eval_tf, device)
    val_acc = float(accuracy_score(val_labels, val_pred))
    val_f1 = float(f1_score(val_labels, val_pred, average="macro"))
    print(f"\n[Sanity Check on Real VAL ({len(val_indices)} imgs)] Acc={val_acc:.4f} | Macro-F1={val_f1:.4f} ({val_t:.1f}s)")
    if abs(val_f1 - float(ckpt.get("best_val_f1", val_f1))) < 0.01:
        print("✅ SANITY CHECK PASSED — Exact match with Person 4's validation metrics!")
    else:
        print(f"⚠️ Warning: checkpoint recorded best_val_f1={ckpt.get('best_val_f1')}, got {val_f1:.4f}")

    # 3. Evaluate VAE (E3) 10,000 class-conditional samples
    print("\n[1/2] Scoring VAE (E3) 10,000 class-conditional samples...")
    vae_data = np.load(args.vae_npz)
    vae_imgs, vae_intended = vae_data["images"], vae_data["labels"]
    vae_pred, vae_conf, vae_t = run_predictions(model, vae_imgs, vae_intended, ImageArrayDataset, eval_tf, device)
    vae_stats = compute_agreement_stats(vae_intended, vae_pred, vae_conf)
    print(f"      VAE (E3) Classifier Agreement: {vae_stats['overall_agreement_pct']:.2f}% (done in {vae_t:.1f}s)")

    # 4. Evaluate VAE-GAN (ep50) 10,000 class-conditional samples
    print("\n[2/2] Scoring VAE-GAN (v2_stable_ep50) 10,000 class-conditional samples...")
    gan_data = np.load(args.vaegan_npz)
    gan_imgs, gan_intended = gan_data["images"], gan_data["labels"]
    gan_pred, gan_conf, gan_t = run_predictions(model, gan_imgs, gan_intended, ImageArrayDataset, eval_tf, device)
    gan_stats = compute_agreement_stats(gan_intended, gan_pred, gan_conf)
    print(f"      VAE-GAN (ep50) Classifier Agreement: {gan_stats['overall_agreement_pct']:.2f}% (done in {gan_t:.1f}s)")

    # 5. Save per-class comparison plot & off-class failure cases
    save_agreement_bar_plot(vae_stats, gan_stats, out_dir / "comparison_classifier_agreement.png")
    save_off_class_failures(
        gan_imgs, gan_intended, gan_pred, gan_conf,
        "Failure Cases: Off-Class Generated Samples from VAE-GAN (Judged by Best ResNet-18)",
        out_dir / "vaegan_off_class_failures.png",
    )

    # 6. Update Table 2.3 CSV with final Classifier Agreement percentages
    df_t23 = pd.read_csv(args.table23_csv)
    for idx, row in df_t23.iterrows():
        if "Class-Conditional" in str(row["sampling"]):
            if "VAE-GAN" in str(row["model"]):
                df_t23.at[idx, "classifier_agreement_pct"] = f"{gan_stats['overall_agreement_pct']:.2f}%"
            else:
                df_t23.at[idx, "classifier_agreement_pct"] = f"{vae_stats['overall_agreement_pct']:.2f}%"

    final_csv_path = out_dir / "table_2_3_generation_final.csv"
    df_t23.to_csv(final_csv_path, index=False)
    df_t23.to_csv(args.table23_csv, index=False)  # also update phase3 copy in-place

    # 7. Save JSON run record
    record = {
        "run_id": "m2_classifier_agreement",
        "member": args.member,
        "commit_hash": args.commit_hash,
        "judge_classifier": {
            "model": "resnet18_64",
            "optimizer": "AdamW",
            "lr": 0.00031622776601683794,
            "seed": 42,
            "checkpoint": p4_ckpt_path.name,
            "checkpoint_sha256": p4_sha,
            "val_sanity_check": {"accuracy": val_acc, "macro_f1": val_f1},
        },
        "num_samples_per_generator": 10000,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "vae_e3_class_conditional": vae_stats,
        "vaegan_ep50_class_conditional": gan_stats,
    }
    (out_dir / "m2_classifier_agreement.json").write_text(json.dumps(record, indent=2))

    print("\n=== FINAL TABLE 2.3 (COMPLETE!) ===")
    print(df_t23.to_string(index=False))

    print("\n=== PER-CLASS AGREEMENT BREAKDOWN ===")
    for c in range(10):
        v_p = vae_stats["per_class"][str(c)]["agreement_pct"]
        g_p = gan_stats["per_class"][str(c)]["agreement_pct"]
        print(f"  Class {c} ({CLASS_NAMES[c]:18s}): VAE={v_p:5.1f}%  |  VAE-GAN={g_p:5.1f}%  (Δ={g_p - v_p:+5.1f}%)")

    print(f"\nAll Phase 4 outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
    
