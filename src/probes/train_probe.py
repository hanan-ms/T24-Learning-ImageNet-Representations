"""Train one probe (linear or one-hidden-layer MLP) on the frozen-encoder latent vectors.

Person 4 (frozen-encoder classification), Team T24.

One call = one run = one JSON run record. The notebooks call this script once per
hyperparameter trial, once per seed, and once for the final TEST evaluation.

Rules this script follows (project brief + TA instructions):
  * standardisation statistics are computed on TRAIN only;
  * every choice (best step, best trial) is made on VAL macro-F1;
  * TEST is evaluated only when --eval-test is passed (the final run, once);
  * training length is a fixed maximum number of STEPS, not epochs, with early stopping on VAL.

Example:
    python src/probes/train_probe.py --features /content/features_E3.npz \
        --probe linear --lr 0.01 --weight-decay 0 --seed 0 \
        --run-name linear_trial3 --out-dir /content/drive/MyDrive/T24_Probe_Results/runs
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------------------------------- models

def build_probe(kind, in_dim, n_classes=10, hidden=256, dropout=0.0):
    if kind == "linear":
        # one layer: 128 inputs -> 10 class scores
        return nn.Linear(in_dim, n_classes)
    if kind == "mlp":
        # one hidden layer with ReLU (and optional dropout) -> 10 class scores
        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
    raise ValueError(f"unknown probe kind: {kind}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- helpers

@torch.no_grad()
def predict(model, x, batch_size=4096):
    model.eval()
    preds = [model(x[i:i + batch_size]).argmax(dim=1) for i in range(0, len(x), batch_size)]
    return torch.cat(preds).cpu().numpy()


def scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="features_E3.npz from extract_features.py")
    p.add_argument("--probe", choices=["linear", "mlp"], required=True)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--hidden", type=int, default=256, help="MLP only")
    p.add_argument("--dropout", type=float, default=0.0, help="MLP only")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=50, help="steps between VAL checks")
    p.add_argument("--patience", type=int, default=10, help="VAL checks without improvement before stopping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label-subset", default=None,
                   help="optional .npy of image indices (e.g. train_10pct_indices.npy); "
                        "train only on these TRAIN rows")
    p.add_argument("--eval-test", action="store_true", help="final run only: also score TEST once")
    p.add_argument("--run-name", required=True)
    p.add_argument("--out-dir", required=True, help="folder for the JSON run record")
    p.add_argument("--member", default="Basant")
    p.add_argument("--save-weights", default=None,
                   help="optional .pt path: save the best-on-VAL probe with its standardisation statistics")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- load the saved latent vectors ------------------------------------
    f = np.load(args.features)
    z_train, y_train = f["z_train"], f["y_train"]
    z_val, y_val = f["z_val"], f["y_val"]
    z_test, y_test = f["z_test"], f["y_test"]

    # ---- standardise with TRAIN statistics only ---------------------------
    # (all TRAIN vectors are used; this needs no labels, so it is the same at 10 % and 100 %)
    mean = z_train.mean(axis=0)
    std = z_train.std(axis=0) + 1e-8
    z_train, z_val, z_test = [(z - mean) / std for z in (z_train, z_val, z_test)]

    # ---- optional 10 % label subset ---------------------------------------
    if args.label_subset:
        subset = np.load(args.label_subset)                      # indices into images.npy
        keep = np.isin(f["train_indices"], subset)               # which TRAIN rows have a label
        assert keep.sum() == len(subset), "subset contains images that are not in TRAIN"
        z_fit, y_fit = z_train[keep], y_train[keep]
    else:
        z_fit, y_fit = z_train, y_train

    to_t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    x_fit, t_fit = to_t(z_fit), to_t(y_fit, torch.long)
    x_val, x_test = to_t(z_val), to_t(z_test)

    # ---- model, loss, optimiser -------------------------------------------
    model = build_probe(args.probe, z_fit.shape[1], hidden=args.hidden, dropout=args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- training: fixed step budget + early stopping on VAL macro-F1 ------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    n = len(x_fit)
    order, pos = torch.randperm(n, generator=gen), 0

    best = {"macro_f1": -1.0, "step": 0, "state": None}
    curve, checks_without_gain, step = [], 0, 0
    t0 = time.perf_counter()

    while step < args.max_steps:
        if pos >= n:                                   # new epoch: reshuffle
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
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

    # ---- restore the best-on-VAL weights and score ------------------------
    model.load_state_dict(best["state"])

    weights_sha = None
    if args.save_weights:
        # everything evaluate_probe.py needs to rebuild this exact classifier
        os.makedirs(os.path.dirname(os.path.abspath(args.save_weights)), exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "probe": args.probe, "hidden": args.hidden, "dropout": args.dropout,
            "in_dim": int(z_fit.shape[1]),
            "feature_mean": torch.from_numpy(mean.astype(np.float32)),
            "feature_std": torch.from_numpy(std.astype(np.float32)),
            "vae_checkpoint_sha256": str(f["checkpoint_sha256"]),
            "run_name": args.run_name,
        }, args.save_weights)
        weights_sha = sha256_of(args.save_weights)
    metrics = {f"val_{k}": v for k, v in scores(y_val, predict(model, x_val)).items()}

    predictions = None
    if args.eval_test:
        test_pred = predict(model, x_test)
        metrics.update({f"test_{k}": v for k, v in scores(y_test, test_pred).items()})
        # kept so the confusion matrix and per-class scores can be rebuilt from the run record
        predictions = {"test_true": y_test.tolist(), "test_pred": test_pred.tolist()}

    # ---- inference time per image (probe only; encoder time added from step 1) --
    t1 = time.perf_counter()
    for _ in range(20):
        predict(model, x_val)
    if device.type == "cuda":
        torch.cuda.synchronize()
    probe_ms = (time.perf_counter() - t1) / (20 * len(x_val)) * 1000

    encoder_ms = None
    info_path = os.path.splitext(args.features)[0] + "_info.json"
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        n_imgs = sum(s[0] for s in info["shapes"].values())
        encoder_ms = info["encode_seconds_all_splits"] / n_imgs * 1000

    # ---- run record --------------------------------------------------------
    record = {
        "run_name": args.run_name,
        "member": args.member,
        "commit": git_commit(),
        "model": f"{args.probe} probe on frozen E3 encoder (latent mean, 128-d)",
        "config": {k: v for k, v in vars(args).items() if k not in ("out_dir",)},
        "labelled_train_images": int(n),
        "seed": args.seed,
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "trainable_parameters": count_params(model),
        "steps_run": step,
        "best_step": best["step"],
        "training_time_seconds": train_seconds,
        "peak_gpu_memory_mib": peak_mib,
        "inference_ms_per_image_probe": probe_ms,
        "inference_ms_per_image_encoder": encoder_ms,
        "metrics": metrics,
        "predictions": predictions,
        "weights_path": args.save_weights,
        "weights_sha256": weights_sha,
        "curve": curve,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.run_name}.json"), "w") as fh:
        json.dump(record, fh, indent=2)

    shown = {k: round(v, 4) for k, v in metrics.items()}
    print(f"{args.run_name}: {shown} | best step {best['step']}/{step} | "
          f"{record['trainable_parameters']} params | {train_seconds:.1f}s")


if __name__ == "__main__":
    main()
