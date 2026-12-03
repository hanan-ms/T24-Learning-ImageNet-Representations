"""Draw the shared, class-stratified 10 % label subset of TRAIN once, with a fixed seed.

The linear probe (Person 4), the fine-tuned encoder and the supervised baseline (Person 5)
must all use this same file, and Milestone 2 uses it again. Run it once, commit the
index file's SHA-256 (not the .npy itself, which .gitignore excludes), and never redraw it.

Usage:
    python src/probes/make_label_subset.py --data-dir /content/drive/MyDrive/T24_Dataset
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/drive/MyDrive/T24_Dataset")
    p.add_argument("--fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    labels = pd.read_csv(os.path.join(args.data_dir, "metadata.csv"))["label"].to_numpy()
    train_idx = np.load(os.path.join(args.data_dir, "train_indices.npy"))
    y_train = labels[train_idx]

    rng = np.random.default_rng(args.seed)
    chosen = []
    for c in np.unique(y_train):
        members = train_idx[y_train == c]                 # sorted, so the draw is reproducible
        k = int(round(args.fraction * len(members)))
        chosen.append(rng.choice(np.sort(members), size=k, replace=False))
    subset = np.sort(np.concatenate(chosen)).astype(np.int64)  # indices into images.npy

    assert np.isin(subset, train_idx).all(), "subset must come from TRAIN only"

    name = f"train_{int(args.fraction * 100)}pct_indices.npy"
    out = os.path.join(args.data_dir, name)
    np.save(out, subset)

    summary = {
        "file": name,
        "seed": args.seed,
        "fraction": args.fraction,
        "total": int(len(subset)),
        "per_class": {int(c): int(n) for c, n in zip(*np.unique(labels[subset], return_counts=True))},
        "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
