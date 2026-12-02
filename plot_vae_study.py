"""Regenerate the six required VAE curves and optional separate E7 figures.

E1–E6 remain unchanged; E7 is supplementary and requires its original
history.json from the completed Colab run. Generated E7 figures go into
results/plots/E7_Denoising/, preserving the original six-run plots.

Original six-run curves are regenerated from results/*/history.json.

Run from repository root:
    python plot_vae_study.py

Requires matplotlib. One chart per image; writes PNG and SVG plots in
results/plots/. Inputs are committed experiment histories, not new training.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
RUNS = [
    "E1_Baseline",
    "E2_Latent32",
    "E3_Latent128",
    "E4_Beta0_5",
    "E5_Beta2",
    "E6_Warmup",
]

PLOT_CONFIG = [
    ("val_recon", "Validation Reconstruction Error", "SSE per image",
     "validation_reconstruction"),
    ("val_kl", "Validation KL Divergence", "KL per image",
     "validation_kl"),
    ("negative_elbo_beta1", "Validation Negative ELBO (beta=1)",
     "Reconstruction + KL per image", "validation_negative_elbo"),
    ("val_mse", "Validation Pixel MSE from decoder(mean)", "MSE",
     "validation_mse"),
]


def load_histories():
    histories = {}
    for name in RUNS:
        path = RESULTS / name / "history.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        records = json.loads(path.read_text())
        if not records or any("epoch" not in r for r in records):
            raise ValueError(f"Invalid history data in {path}")
        histories[name] = records
    return histories


def save_plot(histories, key, title, ylabel, filename, start_epoch=1):
    fig, ax = plt.subplots(figsize=(10.5, 6))
    for name in RUNS:
        history = [r for r in histories[name] if r["epoch"] >= start_epoch]
        epochs = [r["epoch"] for r in history]
        values = [r[key] for r in history]
        ax.plot(epochs, values, label=name, linewidth=2)

    ax.set(
        title=title,
        xlabel="Epoch",
        ylabel=ylabel,
        xlim=(start_epoch, 20)
    )
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()

    for ext in ("png", "svg"):
        fig.savefig(PLOTS / f"{filename}.{ext}", dpi=160)
    plt.close(fig)



def save_train_val_panels(histories, train_key, val_key, title, ylabel, filename):
    """Render all six experiments as a 3 x 2 small-multiple comparison."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for i, name in enumerate(RUNS):
        ax = axes.flat[i]
        records = histories[name]
        epochs = [r["epoch"] for r in records]
        ax.plot(
            epochs, [r[train_key] for r in records],
            label="Training", linewidth=2
        )
        ax.plot(
            epochs, [r[val_key] for r in records],
            label="Validation", linewidth=2
        )
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    for ext in ("png", "svg"):
        fig.savefig(PLOTS / f"{filename}.{ext}", dpi=160)
    plt.close(fig)


def plot_supplementary_e7():
    """Generate separate E7 figures if Malak has uploaded original history."""
    comparison_path = RESULTS / "denoising_comparison.json"
    e7_dir = PLOTS / "E7_Denoising"
    e7_dir.mkdir(parents=True, exist_ok=True)

    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        measurements = comparison["results"]
        names = [
            "Noisy input",
            "E1 baseline\n(noisy → clean)",
            "E7 denoising\n(noisy → clean)",
        ]
        values = [
            measurements["noisy_input_mse"],
            measurements["E1_Baseline"]["noisy_to_clean_mse"],
            measurements["E7_Denoising"]["noisy_to_clean_mse"],
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(names, values)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.6f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
            )
        ax.set(
            title="E1 vs E7: identical noisy validation inputs (σ = 0.10)",
            ylabel="Pixel MSE against clean target (lower is better)",
            ylim=(0, max(values) * 1.2),
        )
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(e7_dir / f"fair_noisy_input_comparison.{ext}", dpi=160)
        plt.close(fig)

    history_path = RESULTS / "E7_Denoising" / "history.json"
    if not history_path.is_file():
        print("E7 original history.json not uploaded yet: skipping E7 epoch curves.")
        return

    records = json.loads(history_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 20:
        raise ValueError("E7 history.json must contain all 20 epochs")
    records = sorted(records, key=lambda record: record["epoch"])
    if [record["epoch"] for record in records] != list(range(1, 21)):
        raise ValueError("E7 history.json has missing or duplicate epochs")

    for training_key, validation_key, title, ylabel, name in (
        ("train_recon", "val_recon", "E7 reconstruction: noisy input, clean target",
         "Reconstruction SSE per image", "E7_reconstruction"),
        ("train_kl", "val_kl", "E7 KL divergence",
         "KL per image", "E7_kl"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        epochs = [r["epoch"] for r in records]
        ax.plot(epochs, [r[training_key] for r in records],
                label="Training", linewidth=2)
        ax.plot(epochs, [r[validation_key] for r in records],
                label="Validation", linewidth=2)
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(1, 20))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(e7_dir / f"{name}.{ext}", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([r["epoch"] for r in records],
            [r["val_mse"] for r in records], linewidth=2)
    ax.set(title="E7 validation MSE: noisy-to-clean", xlabel="Epoch",
           ylabel="Pixel MSE", xlim=(1, 20))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(e7_dir / f"E7_validation_mse.{ext}", dpi=160)
    plt.close(fig)
    print(f"Saved supplementary E7 figures to {e7_dir}")


def main():
    histories = load_histories()
    PLOTS.mkdir(parents=True, exist_ok=True)
    for key, title, ylabel, filename in PLOT_CONFIG:
        save_plot(histories, key, title, ylabel, filename)
    save_plot(
        histories,
        "negative_elbo_beta1",
        "Validation Negative ELBO (beta=1), Epochs 10–20",
        "Reconstruction + KL per image",
        "validation_negative_elbo_epochs10to20",
        start_epoch=10,
    )
    save_train_val_panels(
        histories,
        "train_recon", "val_recon",
        "Training vs Validation Reconstruction (six experiments)",
        "Per-image reconstruction SSE",
        "train_vs_validation_reconstruction"
    )
    save_train_val_panels(
        histories,
        "train_kl", "val_kl",
        "Training vs Validation KL (six experiments)",
        "KL divergence per image",
        "train_vs_validation_kl"
    )
    plot_supplementary_e7()
    print(f"Saved original six-run VAE curves in {PLOTS}")


if __name__ == "__main__":
    main()
