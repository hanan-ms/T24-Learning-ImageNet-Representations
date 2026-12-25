"""Colab baseline runner. Requires the project model/Dataset builders and arrays.

Settings are provisional, based on the recorded M1 image-classifier protocol.
No TEST data is read or scored. Each call starts from fresh random weights.
"""
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms


def run_efficient_baseline(build_model, dataset_class, images, labels,
                           train_idx, val_idx, output_dir, seed=42,
                           learning_rate=1e-3, batch_size=64,
                           max_steps=5430, patience=5, flip_probability=0.5,
                           crop_padding=0, provenance=None):
    """Train/validate once per saved TRAIN pass; persist curves and checkpoints."""
    assert torch.cuda.is_available(), "A CUDA GPU is required for this runner."
    assert 0 <= flip_probability <= 1
    assert max_steps > 0 and patience > 0 and batch_size > 0
    assert isinstance(crop_padding, int) and 0 <= crop_padding < 64
    device = torch.device("cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Load a Drive memmap into RAM once; avoid random Drive reads per image.
    if isinstance(images, np.memmap):
        print("Loading images into RAM (~150 MiB)...", flush=True)
        images = np.array(images)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(dataset_class(images, labels, train_idx),
        batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=0, pin_memory=True)
    val_loader = DataLoader(dataset_class(images, labels, val_idx),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_crop = (transforms.RandomCrop(64, padding=crop_padding,
                                       padding_mode="reflect")
                  if crop_padding > 0 else None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"efficient_adamw_seed{seed}_{stamp}"
    root = Path(output_dir)
    run_dir = root / "results" / "runs"
    checkpoint_dir = root / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / f"{run_id}.json"
    best_path = checkpoint_dir / f"{run_id}_best.pt"
    last_path = checkpoint_dir / f"{run_id}_last.pt"
    record = {"run_id": run_id, "status": "running", "protocol_provisional": True,
        "architecture": "MobileNet-inspired separable CNN with BatchNorm",
        "seed": seed, "optimizer": "AdamW", "learning_rate": learning_rate,
        "weight_decay": 1e-4, "batch_size": batch_size, "max_steps": max_steps,
        "early_stopping_patience": patience, "selection": "VAL Macro-F1",
        "validation_interval_steps": len(train_loader),
        "augmentation": {
            "horizontal_flip_probability": flip_probability,
            "random_crop": ({"size": 64, "padding": crop_padding,
                             "padding_mode": "reflect"}
                            if crop_padding > 0 else None)},
        "protocol_revision_reason": (
            "Align TRAIN augmentation with the supplied M1 report: crop+flip; "
            "correction based on protocol documentation, not TEST scores."
            if crop_padding > 0 else "Flip-only provisional baseline"),
        "train_images": len(train_idx), "val_images": len(val_idx),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gpu": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__),
        "test_evaluated": False, "history": [],
        "provenance": dict(provenance or {})}
    record["member"] = record["provenance"].get("member")
    record["commit_hash"] = record["provenance"].get("commit_hash")
    record["protocol_provisional"] = not bool(
        record["provenance"].get("shared_protocol_confirmed", False))

    def save_record():
        json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    prediction_path = root / "results" / "predictions.md"
    with prediction_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n## {run_id}\nPre-run hypothesis: training loss "
                     "will decline; validation performance is uncertain and may "
                     "overfit. Settings are provisional pending the shared protocol.\n")
    save_record()
    best_f1, stale, step, epoch = -1.0, 0, 0, 0
    train_seconds = 0.0
    active_train_start = None
    wall_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"Run: {run_id}\nGPU: {record['gpu']}\nResults: {json_path}", flush=True)
    try:
        while step < max_steps:
            epoch += 1
            model.train()
            targets, predictions = [], []
            loss_sum, count = 0.0, 0
            torch.cuda.synchronize()
            active_train_start = time.perf_counter()
            for batch_x, batch_y in train_loader:
                if train_crop is not None:
                    batch_x = torch.stack([train_crop(image) for image in batch_x])
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                flip = torch.rand(len(batch_x), device=device) < flip_probability
                batch_x[flip] = batch_x[flip].flip(dims=[3])
                optimizer.zero_grad(set_to_none=True)
                scores = model(batch_x)
                loss = criterion(scores, batch_y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")
                loss.backward()
                optimizer.step()
                count += len(batch_y)
                loss_sum += loss.item() * len(batch_y)
                targets.extend(batch_y.detach().cpu().tolist())
                predictions.extend(scores.detach().argmax(1).cpu().tolist())
                step += 1
                if step % 50 == 0:
                    print(f"Epoch {epoch} | step {step}/{max_steps}", flush=True)
                if step >= max_steps:
                    break
            torch.cuda.synchronize()
            epoch_train_seconds = time.perf_counter() - active_train_start
            train_seconds += epoch_train_seconds
            active_train_start = None
            train_metrics = {"loss": loss_sum / count,
                "accuracy": float(accuracy_score(targets, predictions)),
                "macro_f1": float(f1_score(targets, predictions, labels=list(range(10)),
                                           average="macro", zero_division=0))}
            model.eval()
            targets, predictions = [], []
            loss_sum, count = 0.0, 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(device, non_blocking=True)
                    batch_y = batch_y.to(device, non_blocking=True)
                    scores = model(batch_x)
                    loss_sum += criterion(scores, batch_y).item() * len(batch_y)
                    count += len(batch_y)
                    targets.extend(batch_y.cpu().tolist())
                    predictions.extend(scores.argmax(1).cpu().tolist())
            val_metrics = {"loss": loss_sum / count,
                "accuracy": float(accuracy_score(targets, predictions)),
                "macro_f1": float(f1_score(targets, predictions, labels=list(range(10)),
                                           average="macro", zero_division=0))}
            record["history"].append({"epoch": epoch, "step": step,
                "train_seconds": epoch_train_seconds,
                "train": train_metrics, "val": val_metrics})
            state = {"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch, "step": step, "config": {k: v for k, v in record.items()
                                                          if k != "history"}}
            torch.save(state, last_path)
            if val_metrics["macro_f1"] > best_f1:
                best_f1, stale = val_metrics["macro_f1"], 0
                record.update(best_val=val_metrics, best_epoch=epoch, best_step=step)
                torch.save(state, best_path)
            else:
                stale += 1
            record.update(steps_completed=step, training_seconds=train_seconds,
                wall_seconds=time.perf_counter() - wall_start,
                peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2**20)
            save_record()
            print(f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
                  f"VAL acc={val_metrics['accuracy']:.4f}, "
                  f"VAL F1={val_metrics['macro_f1']:.4f}, "
                  f"train time={epoch_train_seconds:.1f}s", flush=True)
            if epoch == 1:
                estimate = (time.perf_counter() - wall_start) * max_steps / step / 60
                print(f"Rough full-budget time: {estimate:.1f} min; "
                      "early stopping and later timing may differ.", flush=True)
            if stale >= patience:
                record["stop_reason"] = "early_stopping"
                break
        record.setdefault("stop_reason", "maximum_steps")
        record["status"] = "completed"
    except KeyboardInterrupt:
        record["status"] = "interrupted"
        print("Interrupted; complete-epoch checkpoints and history are saved.", flush=True)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if active_train_start is not None:
            train_seconds += time.perf_counter() - active_train_start
        record.update(steps_completed=step, training_seconds=train_seconds,
            wall_seconds=time.perf_counter() - wall_start,
            peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2**20)
        if best_path.exists():
            record["best_checkpoint"] = str(best_path)
            record["best_checkpoint_sha256"] = hashlib.sha256(best_path.read_bytes()).hexdigest()
        save_record()
    if record["history"]:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for axis, metric in zip(axes, ["loss", "accuracy", "macro_f1"]):
            for split in ["train", "val"]:
                axis.plot([h["step"] for h in record["history"]],
                          [h[split][metric] for h in record["history"]], label=split)
            axis.set(xlabel="Training steps", ylabel=metric)
            axis.legend()
        fig.tight_layout()
        fig.savefig(root / "results" / f"{run_id}_curves.png", dpi=150)
        plt.show()
    print("Status:", record["status"], "| Best VAL:", record.get("best_val"), flush=True)
    print("Saved:", json_path, flush=True)
    return model, record
