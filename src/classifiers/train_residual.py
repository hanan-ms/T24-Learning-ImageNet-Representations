"""Checkpoint-resumable training & evaluation for 64x64 ResNet (Milestone 2, Person 2).

Follows Milestone 1 & 2 rules:
  - Fixed augmentation (RandomCrop(64, pad=4, reflect) + RandomHorizontalFlip(0.5))
  - Fixed batch size (64), max_steps (5430), eval_every (181), patience (5) on VAL Macro-F1
  - Saves resumable state every eval_every steps so Colab T4 disconnects never lose progress
  - Accumulates total training time across resumed sessions in results/runs/<run_name>.json
  - Evaluates TEST only when --eval-test is explicitly passed
"""

import argparse
import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classifiers.dataset import (
    ImageArrayDataset,
    get_eval_transform,
    get_train_transform,
    load_t24_splits,
)
from src.classifiers.resnet_64 import build_resnet64, count_parameters


def seed_everything(seed: int) -> None:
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


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    measure_inference: bool = False,
) -> Tuple[float, float, float, Optional[float], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_labels, all_preds = [], []

    if measure_inference and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(y.cpu().numpy())

    if measure_inference and device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    avg_loss = total_loss / len(loader.dataset)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    ms_per_img = (elapsed * 1000.0 / len(y_true)) if measure_inference else None
    return avg_loss, acc, macro_f1, ms_per_img, y_true, y_pred


def build_optimizer(
    model: nn.Module, name: str, lr: float, weight_decay: float, momentum: float = 0.9
) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def save_run_record(path: Path, record: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Train/Evaluate 64x64 ResNet from scratch (Person 2)")
    p.add_argument("--data-dir", required=True, help="Path to T24_Dataset on Drive/local")
    p.add_argument("--variant", default="resnet18_64", choices=["resnet18_64", "resnet18_64_compact", "resnet34_64"])
    p.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--head-dropout", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=5430)
    p.add_argument("--eval-every", type=int, default=181)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", required=True)
    p.add_argument("--member", default="Person 2 (Residual Classifier)")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--ckpt-dir", required=True, help="Directory on Drive for checkpoints")
    p.add_argument("--resume", action="store_true", help="Resume from latest_ckpt if present")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate best_ckpt")
    p.add_argument("--eval-test", action="store_true", help="Evaluate best checkpoint once on TEST")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_train, y_train, x_val, y_val, x_test, y_test = load_t24_splits(args.data_dir)
    train_ds = ImageArrayDataset(x_train, y_train, transform=get_train_transform())
    val_ds = ImageArrayDataset(x_val, y_val, transform=get_eval_transform())
    test_ds = ImageArrayDataset(x_test, y_test, transform=get_eval_transform())

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    model = build_resnet64(
        variant=args.variant,
        num_classes=10,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
    ).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = ckpt_dir / f"{args.run_name}_latest.pth"
    best_ckpt_path = ckpt_dir / f"{args.run_name}_best.pth"
    run_json_path = Path(args.runs_dir) / f"{args.run_name}.json"

    start_step = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_step = 0
    checks_without_gain = 0
    accumulated_time = 0.0
    stopped_early = False
    history = {"step": [], "train_loss": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}

    if args.eval_only:
        if not run_json_path.exists() or not best_ckpt_path.exists():
            raise FileNotFoundError(f"--eval-only requires existing {run_json_path} and {best_ckpt_path}")
        prev = json.loads(run_json_path.read_text())
        best_step = int(prev["best_step"])
        stopped_early = bool(prev["stopped_early"])
        accumulated_time = float(prev["training_time_seconds"])
        peak_gpu_mib = float(prev["peak_gpu_memory_mib"])
        history = prev["history"]
    else:
        if args.resume and latest_ckpt_path.exists():
            ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = int(ckpt["step"])
            best_val_f1 = float(ckpt["best_val_f1"])
            best_val_acc = float(ckpt["best_val_acc"])
            best_step = int(ckpt["best_step"])
            checks_without_gain = int(ckpt["checks_without_gain"])
            accumulated_time = float(ckpt["accumulated_time"])
            history = ckpt["history"]
            print(f"Resumed {args.run_name} from step {start_step} (best VAL F1={best_val_f1:.4f})")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        session_t0 = time.perf_counter()
        train_iter = iter(train_loader)
        running_train_loss = 0.0
        running_train_count = 0

        for step in range(start_step + 1, args.max_steps + 1):
            model.train()
            try:
                xb, yb = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                xb, yb = next(train_iter)

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * xb.size(0)
            running_train_count += xb.size(0)

            if step % args.eval_every == 0 or step == args.max_steps:
                avg_train_loss = running_train_loss / max(1, running_train_count)
                running_train_loss = 0.0
                running_train_count = 0

                val_loss, val_acc, val_f1, _, _, _ = evaluate_loader(model, val_loader, criterion, device)
                history["step"].append(step)
                history["train_loss"].append(avg_train_loss)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_acc)
                history["val_macro_f1"].append(val_f1)

                print(
                    f"[{args.run_name}] Step {step}/{args.max_steps} | "
                    f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}"
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_step = step
                    checks_without_gain = 0
                    torch.save(
                        {
                            "step": step,
                            "model_state": copy.deepcopy(model.state_dict()),
                            "best_val_f1": best_val_f1,
                            "best_val_acc": best_val_acc,
                            "config": vars(args),
                        },
                        best_ckpt_path,
                    )
                else:
                    checks_without_gain += 1

                total_elapsed = accumulated_time + (time.perf_counter() - session_t0)
                torch.save(
                    {
                        "step": step,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "best_val_f1": best_val_f1,
                        "best_val_acc": best_val_acc,
                        "best_step": best_step,
                        "checks_without_gain": checks_without_gain,
                        "accumulated_time": total_elapsed,
                        "history": history,
                    },
                    latest_ckpt_path,
                )

                if checks_without_gain >= args.patience:
                    print(f"[{args.run_name}] Early stopping triggered at step {step}!")
                    stopped_early = True
                    break

        accumulated_time = accumulated_time + (time.perf_counter() - session_t0)
        peak_gpu_mib = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
        )

    total_training_time = accumulated_time

    # Load best checkpoint for final VAL inference timing (and optional TEST)
    best_state = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model_state"])
    _, final_val_acc, final_val_f1, val_ms_per_img, _, _ = evaluate_loader(
        model, val_loader, criterion, device, measure_inference=True
    )

    record = {
        "run_id": args.run_name,
        "member": args.member,
        "commit_hash": git_commit_hash(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": vars(args),
        "parameters": n_params,
        "best_step": best_step,
        "stopped_early": stopped_early,
        "training_time_seconds": total_training_time,
        "peak_gpu_memory_mib": peak_gpu_mib,
        "inference_ms_per_image": val_ms_per_img,
        "val_metrics": {
            "accuracy": final_val_acc,
            "macro_f1": final_val_f1,
        },
        "best_checkpoint": best_ckpt_path.name,
        "best_checkpoint_sha256": sha256_file(best_ckpt_path),
        "history": history,
    }

    if args.eval_test:
        test_loss, test_acc, test_f1, test_ms_per_img, y_true, y_pred = evaluate_loader(
            model, test_loader, criterion, device, measure_inference=True
        )
        record["test_metrics"] = {
            "loss": test_loss,
            "accuracy": test_acc,
            "macro_f1": test_f1,
            "inference_ms_per_image": test_ms_per_img,
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        print(f"[{args.run_name}] TEST Acc: {test_acc:.4f} | TEST Macro-F1: {test_f1:.4f}")

    save_run_record(run_json_path, record)
    print(f"Run record saved to {run_json_path}")
    print(f"Best checkpoint SHA-256: {record['best_checkpoint_sha256']}")


if __name__ == "__main__":
    main()
