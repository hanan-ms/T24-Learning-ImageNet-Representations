"""Regenerate the six required VAE curves and all seven-run VAE graphs.

E1–E6 remain unchanged; E7 is supplementary and its real history is
committed to results/E7_Denoising/history.json. Shared seven-experiment
figures go to results/plots/seven_experiments/, while original six-run
charts and E7's own raw example figures are preserved.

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



def save_seven_figure(fig, stem):
    """Keep seven-run figures separate from the original six-run output."""
    destination = PLOTS / "seven_experiments"
    destination.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(destination / f"{stem}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_seven_experiment_study(six_histories):
    """Show E1–E7 together while explicitly distinguishing noisy-input E7."""
    e7_file = RESULTS / "E7_Denoising" / "history.json"
    if not e7_file.is_file():
        raise FileNotFoundError(
            "E7 original history.json must be uploaded to results/E7_Denoising/"
        )

    e7_history = json.loads(e7_file.read_text(encoding="utf-8"))
    if len(e7_history) != 20 or [
        record["epoch"] for record in e7_history
    ] != list(range(1, 21)):
        raise ValueError("E7 must have genuine records for epochs 1–20")

    all_runs = {**six_histories, "E7_Denoising": e7_history}
    colors = {
        "E1_Baseline": "#2563eb",
        "E2_Latent32": "#e87921",
        "E3_Latent128": "#059669",
        "E4_Beta0_5": "#7c3aed",
        "E5_Beta2": "#b45309",
        "E6_Warmup": "#64748b",
        "E7_Denoising": "#dc2626",
    }
    note = (
        "E1–E6: clean input / clean target. "
        "E7: noisy input (Gaussian σ=0.10) / clean target. "
        "Curves are not directly comparable."
    )

    common_metrics = [
        ("val_mse", "Validation pixel MSE (seven experiments)",
         "Pixel MSE", "validation_pixel_mse"),
        ("val_recon", "Validation reconstruction SSE (seven experiments)",
         "SSE per image", "validation_reconstruction"),
        ("val_kl", "Validation KL (seven experiments)",
         "KL per image", "validation_kl"),
        ("negative_elbo_beta1",
         "Validation negative ELBO (β=1; seven experiments)",
         "Reconstruction SSE + KL per image", "validation_negative_elbo"),
    ]
    for metric, title, ylabel, stem in common_metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        for name, history in all_runs.items():
            is_denoising = name == "E7_Denoising"
            ax.plot(
                [record["epoch"] for record in history],
                [record[metric] for record in history],
                color=colors[name],
                label=name + (" (noisy input)" if is_denoising else ""),
                linewidth=2.8 if is_denoising else 2.0,
                linestyle="--" if is_denoising else "-",
            )
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(1, 20))
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, fontsize=9)
        fig.text(0.5, 0.012, note, ha="center", fontsize=9, color="#475569")
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        save_seven_figure(fig, stem)

    for train_key, val_key, title, ylabel, stem in (
        ("train_recon", "val_recon",
         "Train and validation reconstruction — seven experiments",
         "Reconstruction SSE per image", "train_validation_reconstruction"),
        ("train_kl", "val_kl",
         "Train and validation KL — seven experiments",
         "KL per image", "train_validation_kl"),
    ):
        fig, axes = plt.subplots(4, 2, figsize=(15, 14))
        for ax, (name, history) in zip(axes.flat, all_runs.items()):
            is_denoising = name == "E7_Denoising"
            epochs = [record["epoch"] for record in history]
            ax.plot(epochs, [record[train_key] for record in history],
                    label="Train", color="#2563eb", linewidth=2)
            ax.plot(epochs, [record[val_key] for record in history],
                    label="Validation", color="#d97706", linewidth=2)
            ax.set(
                title=name + (" (noisy input)" if is_denoising else ""),
                xlabel="Epoch", ylabel=ylabel, xlim=(1, 20),
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if is_denoising:
                ax.set_facecolor("#fff1f2")
        axes.flat[-1].axis("off")
        axes.flat[-1].text(
            0.08, 0.7,
            "E1–E6: clean input\nE7: noisy input (σ=0.10)\n"
            "All reconstruction targets are clean.\n"
            "Compare E7 separately for noise robustness.",
            transform=axes.flat[-1].transAxes,
            fontsize=12,
            va="top",
        )
        fig.suptitle(title, fontsize=17)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        save_seven_figure(fig, stem)

    for metric, title, ylabel, stem in (
        ("val_mse", "E7 noisy-to-clean validation MSE",
         "Pixel MSE", "E7_validation_mse"),
        ("val_recon", "E7 validation reconstruction SSE",
         "SSE per image", "E7_validation_reconstruction"),
        ("val_kl", "E7 validation KL divergence",
         "KL per image", "E7_validation_kl"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(
            [record["epoch"] for record in e7_history],
            [record[metric] for record in e7_history],
            color="#dc2626",
            linewidth=2.5,
        )
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xlim=(1, 20))
        ax.grid(alpha=0.25)
        fig.tight_layout()
        save_seven_figure(fig, stem)

    comparison_path = RESULTS / "denoising_comparison.json"
    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        measurement = comparison["results"]
        values = [
            measurement["noisy_input_mse"],
            measurement["E1_Baseline"]["noisy_to_clean_mse"],
            measurement["E7_Denoising"]["noisy_to_clean_mse"],
        ]
        labels = [
            "Noisy input\n(no model)",
            "E1 Baseline\n(noisy to clean)",
            "E7 Denoising\n(noisy to clean)",
        ]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        bars = ax.bar(labels, values, color=["#94a3b8", "#2563eb", "#dc2626"])
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.6f}",
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
            )
        ax.set(
            title="E1 versus E7: identical noisy validation inputs (σ=0.10)",
            ylabel="Pixel MSE against original clean image",
            ylim=(0, max(values) * 1.2),
        )
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        save_seven_figure(fig, "denoising_same_noise_comparison")

    print("Saved all seven-run charts in", PLOTS / "seven_experiments")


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
    plot_seven_experiment_study(histories)
    print(f"Saved original six-run VAE curves in {PLOTS}")


if __name__ == "__main__":
    main()
