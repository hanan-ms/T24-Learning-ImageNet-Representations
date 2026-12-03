"""Evaluate a saved probe checkpoint on VAL or TEST.

Person 4 (frozen-encoder classification), Team T24.

The brief asks for one script that evaluates any checkpoint listed in results/checkpoints.csv,
so that every number in the tables can be reproduced in the oral assessment.

Usage:
    python src/probes/evaluate_probe.py \
        --checkpoint /content/drive/MyDrive/T24_Probe_Results/checkpoints/linear_final_ckpt.pt \
        --features /content/features_E3.npz --split test \
        --checkpoints-csv results/checkpoints.csv
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_probe import build_probe  # noqa: E402


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help=".pt file written by train_probe.py --save-weights")
    p.add_argument("--features", required=True, help="features_E3.npz from extract_features.py")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--checkpoints-csv", default=None,
                   help="optional results/checkpoints.csv: check the file's SHA-256 against the listed one")
    p.add_argument("--json-out", default=None, help="optional path to write the scores as JSON")
    args = p.parse_args()

    digest = sha256_of(args.checkpoint)
    if args.checkpoints_csv:
        listed = {row["file"]: row["sha256"] for row in csv.DictReader(open(args.checkpoints_csv))}
        name = os.path.basename(args.checkpoint)
        assert name in listed, f"{name} is not listed in {args.checkpoints_csv}"
        assert listed[name] == digest, f"SHA-256 mismatch for {name}: the file is not the listed checkpoint"

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    feats = np.load(args.features)
    assert str(feats["checkpoint_sha256"]) == ckpt["vae_checkpoint_sha256"], \
        "these features were made by a different VAE checkpoint than the probe was trained on"

    z, y = feats[f"z_{args.split}"], feats[f"y_{args.split}"]
    z = (z - ckpt["feature_mean"].numpy()) / ckpt["feature_std"].numpy()   # TRAIN statistics

    model = build_probe(ckpt["probe"], ckpt["in_dim"], hidden=ckpt["hidden"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(z, dtype=torch.float32)).argmax(dim=1).numpy()

    result = {
        "checkpoint": os.path.basename(args.checkpoint),
        "sha256": digest,
        "split": args.split,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }
    print(json.dumps(result, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
