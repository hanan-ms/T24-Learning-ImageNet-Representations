"""Tests for the frozen-encoder probes (Person 4, Team T24).

Run from the repository root:
    python -m pytest tests/test_probes.py -q

They use small synthetic data, so they need neither the dataset nor a GPU (about 30 s on CPU).
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROBES = os.path.join(ROOT, "src", "probes")
sys.path.insert(0, PROBES)
sys.path.insert(0, ROOT)

from train_probe import build_probe, count_params  # noqa: E402

TRAIN = os.path.join(PROBES, "train_probe.py")
EVALUATE = os.path.join(PROBES, "evaluate_probe.py")


# --------------------------------------------------------------------------- fixtures

@pytest.fixture
def tiny_features(tmp_path):
    """10 well-separated classes in 128-d, laid out like features_E3.npz."""
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, size=(10, 128))

    def make(n_per_class):
        y = np.repeat(np.arange(10), n_per_class)
        z = centres[y] + rng.normal(0, 1, size=(len(y), 128))
        return z.astype(np.float32), y.astype(np.int64)

    z_train, y_train = make(20)
    z_val, y_val = make(10)
    z_test, y_test = make(5)
    path = tmp_path / "features.npz"
    np.savez(path, z_train=z_train, y_train=y_train, train_indices=np.arange(len(y_train)),
             z_val=z_val, y_val=y_val, val_indices=np.arange(len(y_val)) + 1000,
             z_test=z_test, y_test=y_test,
             checkpoint_sha256=np.array("test-vae"), latent_dim=np.array(128))
    return path


def train(features, out_dir, *extra):
    cmd = [sys.executable, TRAIN, "--features", str(features), "--probe", "linear",
           "--lr", "0.01", "--max-steps", "300", "--batch-size", "64",
           "--run-name", "t", "--out-dir", str(out_dir), *extra]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return json.load(open(out_dir / "t.json"))


# --------------------------------------------------------------------------- tests

def test_parameter_counts_match_the_report():
    assert count_params(build_probe("linear", 128)) == 128 * 10 + 10 == 1290
    assert count_params(build_probe("mlp", 128, hidden=256)) == 128 * 256 + 256 + 256 * 10 + 10 == 35594


def test_probe_learns_and_does_not_touch_test(tiny_features, tmp_path):
    record = train(tiny_features, tmp_path)
    assert record["metrics"]["val_accuracy"] > 0.9          # separable data must be learned
    assert not any(k.startswith("test_") for k in record["metrics"])   # TEST only with --eval-test
    assert record["labelled_train_images"] == 200
    assert record["best_step"] <= record["steps_run"] <= 300


def test_label_subset_keeps_only_listed_train_rows(tiny_features, tmp_path):
    subset = tmp_path / "subset.npy"
    np.save(subset, np.arange(0, 200, 10))                  # 20 of the 200 TRAIN rows
    record = train(tiny_features, tmp_path, "--label-subset", str(subset))
    assert record["labelled_train_images"] == 20


def test_saved_weights_reproduce_the_recorded_test_score(tiny_features, tmp_path):
    weights = tmp_path / "probe.pt"
    record = train(tiny_features, tmp_path, "--eval-test", "--save-weights", str(weights))
    out = tmp_path / "eval.json"
    subprocess.run([sys.executable, EVALUATE, "--checkpoint", str(weights), "--features", str(tiny_features),
                    "--split", "test", "--json-out", str(out)], check=True, cwd=ROOT)
    result = json.load(open(out))
    assert result["sha256"] == record["weights_sha256"]
    assert result["macro_f1"] == pytest.approx(record["metrics"]["test_macro_f1"], abs=1e-12)


def test_frozen_encoder_is_deterministic_and_unchanged():
    from vae import VAE
    from extract_features import encode_means

    encoder = VAE(latent_dim=128).encoder.eval()
    for prm in encoder.parameters():
        prm.requires_grad_(False)
    before = [prm.clone() for prm in encoder.parameters()]

    images = np.random.default_rng(0).integers(0, 256, size=(6, 64, 64, 3), dtype=np.uint8)
    a = encode_means(encoder, images, torch.device("cpu"), batch_size=4)
    b = encode_means(encoder, images, torch.device("cpu"), batch_size=4)

    assert a.shape == (6, 128)
    assert np.array_equal(a, b)                             # the mean, not a random sample
    assert all(torch.equal(x, y) for x, y in zip(before, encoder.parameters()))
