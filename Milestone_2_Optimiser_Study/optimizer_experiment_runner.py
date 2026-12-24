# Optimizer Experiment Runner
# Member 4 - Optimizer Study
# Uses the shared ResNet-18 initialization.

import os
import json
import time
import copy
import random
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.classifiers.resnet_64 import build_resnet64, count_parameters
from src.classifiers.train_residual import evaluate_loader
from src.classifiers.dataset import (
    ImageArrayDataset,
    get_train_transform,
    get_eval_transform
)
from torch.utils.data import DataLoader


# =========================
# PATHS AND CONFIGURATION
# =========================

WORKSPACE = Path("/content/drive/MyDrive/CI DATASET/Milestone_2_Optimiser_Study")

CHECKPOINTS_DIR = WORKSPACE / "checkpoints"
RUNS_DIR = WORKSPACE / "results" / "runs"
TABLES_DIR = WORKSPACE / "results" / "tables"

INITIAL_WEIGHTS_PATH = CHECKPOINTS_DIR / "common_initial_resnet18.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 64
MAX_STEPS = 5430
EVAL_EVERY = 181
PATIENCE = 5

NUM_CLASSES = 10
VARIANT = "resnet18_64"
DROPOUT = 0.1
HEAD_DROPOUT = 0.0
LABEL_SMOOTHING = 0.1

SEED = 42

for folder in [CHECKPOINTS_DIR, RUNS_DIR, TABLES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# =========================
# REPRODUCIBILITY
# =========================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# HASHING
# =========================

def sha256_file(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# =========================
# OPTIMIZER FACTORY
# =========================

def build_optimizer(model, name, lr, weight_decay=0.001,
                    momentum=0.9, beta2=0.999):

    name = name.lower()

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay
        )

    elif name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(0.9, beta2),
            weight_decay=weight_decay
        )

    elif name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, beta2),
            weight_decay=weight_decay
        )

    elif name == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )

    elif name == "nadam":
        return torch.optim.NAdam(
            model.parameters(),
            lr=lr,
            betas=(0.9, beta2),
            weight_decay=weight_decay
        )

    else:
        raise ValueError(f"Unsupported optimizer: {name}")


print("Runner configuration loaded.")
print("Device:", DEVICE)
print("Initial weights:", INITIAL_WEIGHTS_PATH)
print("Initial weights exist:", INITIAL_WEIGHTS_PATH.exists())


# =========================
# DATA LOADERS
# =========================

def create_data_loaders(data_dir):

    from src.classifiers.dataset import load_t24_splits

    x_train, y_train, x_val, y_val, _, _ = load_t24_splits(str(data_dir))

    train_dataset = ImageArrayDataset(
        x_train,
        y_train,
        transform=get_train_transform()
    )

    val_dataset = ImageArrayDataset(
        x_val,
        y_val,
        transform=get_eval_transform()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=(DEVICE.type == "cuda")
    )

    return train_loader, val_loader


# =========================
# MODEL CREATION
# =========================

def create_model():

    model = build_resnet64(
        variant=VARIANT,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        head_dropout=HEAD_DROPOUT
    )

    initial_state = torch.load(
        INITIAL_WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(initial_state)

    return model.to(DEVICE)


# =========================
# LOSS FUNCTION
# =========================

def create_criterion():

    return nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )





def run_experiment(
    optimizer_name,
    lr,
    run_name,
    seed=42,
    weight_decay=0.001,
    momentum=0.9,
    beta2=0.999
):

    seed_everything(seed)

    model = create_model()
    criterion = create_criterion()

    optimizer = build_optimizer(
        model, optimizer_name, lr,
        weight_decay, momentum, beta2
    )

    best_path = CHECKPOINTS_DIR / f"{run_name}_best.pth"
    latest_path = CHECKPOINTS_DIR / f"{run_name}_latest.pth"
    json_path = RUNS_DIR / f"{run_name}.json"

    history = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": []
    }

    start_step = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_step = 0
    checks_without_gain = 0
    accumulated_time = 0.0
    stopped_early = False

    # Restore a previous run if its latest checkpoint exists.
    recovery = load_recovery_checkpoint(
        model, optimizer, latest_path
    )

    if recovery is not None:
        start_step = recovery["step"]
        best_val_f1 = recovery["best_val_f1"]
        best_val_acc = recovery["best_val_acc"]
        best_step = recovery["best_step"]
        checks_without_gain = recovery["checks_without_gain"]
        accumulated_time = recovery["accumulated_time"]
        history = recovery["history"]

    elif best_path.exists():
        raise RuntimeError(
            f"Best checkpoint exists for {run_name}, "
            "but recovery checkpoint is missing. "
            "Check the files before restarting."
        )

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Create training and validation data loaders
    data_dir = Path("/content/drive/MyDrive/CI DATASET/T24_Dataset")
    train_loader, val_loader = create_data_loaders(data_dir)

    session_t0 = time.perf_counter()

    train_iter = iter(train_loader)
    running_loss = 0.0
    running_count = 0

    try:

        for step in range(start_step + 1, MAX_STEPS + 1):

            model.train()

            try:
                xb, yb = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                xb, yb = next(train_iter)

            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            running_count += xb.size(0)

            if step % EVAL_EVERY == 0 or step == MAX_STEPS:

                avg_train_loss = running_loss / max(1, running_count)
                running_loss = 0.0
                running_count = 0

                val_loss, val_acc, val_f1, _, _, _ = evaluate_loader(
                    model, val_loader, criterion, DEVICE
                )

                history["step"].append(step)
                history["train_loss"].append(avg_train_loss)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_acc)
                history["val_macro_f1"].append(val_f1)

                print(
                    f"[{run_name}] Step {step}/{MAX_STEPS} | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Val Macro-F1: {val_f1:.4f}"
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_step = step
                    checks_without_gain = 0

                    torch.save({
                        "step": step,
                        "model_state": copy.deepcopy(model.state_dict()),
                        "best_val_f1": best_val_f1,
                        "best_val_acc": best_val_acc
                    }, best_path)

                else:
                    checks_without_gain += 1

                current_time = (
                    accumulated_time +
                    time.perf_counter() - session_t0
                )

                torch.save({
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                    "best_step": best_step,
                    "checks_without_gain": checks_without_gain,
                    "accumulated_time": current_time,
                    "history": history
                }, latest_path)

                if checks_without_gain >= PATIENCE:
                    stopped_early = True
                    print(f"[{run_name}] Early stopping at step {step}")
                    break

        training_time = (
            accumulated_time +
            time.perf_counter() - session_t0
        )

        best_state = torch.load(
            best_path,
            map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(best_state["model_state"])

        _, final_acc, final_f1, inference_ms, _, _ = evaluate_loader(
            model, val_loader, criterion, DEVICE,
            measure_inference=True
        )

        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if DEVICE.type == "cuda" else 0.0
        )

        record = {
            "run_id": run_name,
            "status": "completed",
            "optimizer": optimizer_name,
            "learning_rate": lr,
            "seed": seed,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "beta2": beta2,
            "parameters": count_parameters(model),
            "best_step": best_step,
            "stopped_early": stopped_early,
            "training_time_seconds": training_time,
            "peak_gpu_memory_mib": peak_memory,
            "inference_ms_per_image": inference_ms,
            "val_metrics": {
                "accuracy": final_acc,
                "macro_f1": final_f1
            },
            "best_checkpoint": best_path.name,
            "best_checkpoint_sha256": sha256_file(best_path),
            "history": history
        }

        with open(json_path, "w") as f:
            json.dump(record, f, indent=4)

        print(f"\nCompleted: {run_name}")
        print(f"Best VAL Macro-F1: {best_val_f1:.4f}")
        print(f"Training time: {training_time:.1f} seconds")

        return record

    except Exception as error:

        record = {
            "run_id": run_name,
            "status": "failed",
            "optimizer": optimizer_name,
            "learning_rate": lr,
            "seed": seed,
            "error": str(error),
            "last_history": history
        }

        with open(json_path, "w") as f:
            json.dump(record, f, indent=4)

        raise




def load_recovery_checkpoint(model, optimizer, latest_path):
    latest_path = Path(latest_path)

    if not latest_path.exists():
        print("No recovery checkpoint found.")
        return None

    checkpoint = torch.load(
        latest_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    print("Recovery checkpoint loaded.")
    print("Saved step:", checkpoint["step"])

    return checkpoint
