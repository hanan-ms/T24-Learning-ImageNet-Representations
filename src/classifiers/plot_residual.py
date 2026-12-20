"""Generate the 64x64 ResNet architecture diagram and plot trial curves.

Milestone 2 — Person 2 (Residual Classifier), Team T24.
"""

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ARCHITECTURE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="980" height="320" viewBox="0 0 980 320">
  <style>
    .title { font: bold 16px sans-serif; fill: #1e293b; }
    .box { fill: #f8fafc; stroke: #334155; stroke-width: 1.8; rx: 8; }
    .stem { fill: #e0f2fe; stroke: #0284c7; stroke-width: 1.8; rx: 8; }
    .stage { fill: #eef2ff; stroke: #4f46e5; stroke-width: 1.8; rx: 8; }
    .head { fill: #ecfdf5; stroke: #059669; stroke-width: 1.8; rx: 8; }
    .lbl { font: bold 12px sans-serif; fill: #0f172a; text-anchor: middle; }
    .sub { font: 11px sans-serif; fill: #475569; text-anchor: middle; }
    .arrow { stroke: #334155; stroke-width: 1.8; fill: none; marker-end: url(#m); }
    .skip { stroke: #6366f1; stroke-width: 1.4; stroke-dasharray: 4,3; fill: none; }
  </style>
  <defs>
    <marker id="m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>

  <text x="490" y="28" class="title" text-anchor="middle">ResNet18-64 (Trained from Scratch) — Architecture Diagram</text>

  <!-- Input -->
  <rect x="20" y="95" width="95" height="90" class="box"/>
  <text x="67" y="132" class="lbl">Input Image</text>
  <text x="67" y="150" class="sub">3 x 64 x 64</text>
  <text x="67" y="166" class="sub">[0, 1] RGB</text>
  <line x1="115" y1="140" x2="140" y2="140" class="arrow"/>

  <!-- Stem -->
  <rect x="140" y="95" width="110" height="90" class="stem"/>
  <text x="195" y="128" class="lbl">Stem (No Pool)</text>
  <text x="195" y="146" class="sub">Conv 3x3, s=1</text>
  <text x="195" y="162" class="sub">BN + ReLU</text>
  <text x="195" y="178" class="sub">64 x 64 x 64</text>
  <line x1="250" y1="140" x2="275" y2="140" class="arrow"/>

  <!-- Stage 1 -->
  <rect x="275" y="95" width="115" height="90" class="stage"/>
  <text x="332" y="126" class="lbl">Stage 1</text>
  <text x="332" y="144" class="sub">2x BasicBlock</text>
  <text x="332" y="160" class="sub">64 ch, s=1</text>
  <text x="332" y="176" class="sub">64 x 64 x 64</text>
  <path d="M 295 95 Q 332 68 370 95" class="skip"/>
  <line x1="390" y1="140" x2="415" y2="140" class="arrow"/>

  <!-- Stage 2 -->
  <rect x="415" y="95" width="115" height="90" class="stage"/>
  <text x="472" y="126" class="lbl">Stage 2</text>
  <text x="472" y="144" class="sub">2x BasicBlock</text>
  <text x="472" y="160" class="sub">128 ch, s=2</text>
  <text x="472" y="176" class="sub">128 x 32 x 32</text>
  <path d="M 435 95 Q 472 68 510 95" class="skip"/>
  <line x1="530" y1="140" x2="555" y2="140" class="arrow"/>

  <!-- Stage 3 -->
  <rect x="555" y="95" width="115" height="90" class="stage"/>
  <text x="612" y="126" class="lbl">Stage 3</text>
  <text x="612" y="144" class="sub">2x BasicBlock</text>
  <text x="612" y="160" class="sub">256 ch, s=2</text>
  <text x="612" y="176" class="sub">256 x 16 x 16</text>
  <path d="M 575 95 Q 612 68 650 95" class="skip"/>
  <line x1="670" y1="140" x2="695" y2="140" class="arrow"/>

  <!-- Stage 4 -->
  <rect x="695" y="95" width="115" height="90" class="stage"/>
  <text x="752" y="126" class="lbl">Stage 4</text>
  <text x="752" y="144" class="sub">2x BasicBlock</text>
  <text x="752" y="160" class="sub">512 ch, s=2</text>
  <text x="752" y="176" class="sub">512 x 8 x 8</text>
  <path d="M 715 95 Q 752 68 790 95" class="skip"/>
  <line x1="810" y1="140" x2="835" y2="140" class="arrow"/>

  <!-- Head -->
  <rect x="835" y="95" width="125" height="90" class="head"/>
  <text x="897" y="126" class="lbl">Classifier Head</text>
  <text x="897" y="144" class="sub">GlobalAvgPool 1x1</text>
  <text x="897" y="160" class="sub">Linear 512 -&gt; 10</text>
  <text x="897" y="176" class="sub">Logits (10)</text>

  <!-- Footer -->
  <text x="490" y="240" class="sub">Dashed arcs denote residual skip connections (identity or 1x1 stride-2 projection). Total trainable parameters (ResNet18-64): 11,173,962.</text>
  <text x="490" y="262" class="sub">Compact variant (32-64-128-256 channels): 2,797,610 parameters. All weights Kaiming-initialized from scratch (no pretrained weights).</text>
</svg>
"""


def save_architecture_diagram(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ARCHITECTURE_SVG, encoding="utf-8")
    print(f"Saved architecture diagram to {out_path}")


def plot_trials(runs_dir: Path, out_dir: Path, pattern: str = "m2_residual_trial*.json") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: List[Path] = sorted(runs_dir.glob(pattern))
    if not files:
        print(f"No trial JSON files matching {pattern} in {runs_dir}")
        return

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for fp in files:
        rec = json.loads(fp.read_text())
        hist = rec["history"]
        label = (
            f"{rec['run_id']} ({rec['config']['variant']}, "
            f"{rec['config']['optimizer']}, lr={rec['config']['lr']})"
        )
        axes[0].plot(hist["step"], hist["val_macro_f1"], marker="o", markersize=3, label=label)
        axes[1].plot(hist["step"], hist["val_loss"], marker="o", markersize=3, label=label)
        rows.append(
            {
                "run_id": rec["run_id"],
                "variant": rec["config"]["variant"],
                "optimizer": rec["config"]["optimizer"],
                "lr": rec["config"]["lr"],
                "weight_decay": rec["config"]["weight_decay"],
                "dropout": rec["config"]["dropout"],
                "label_smoothing": rec["config"]["label_smoothing"],
                "best_step": rec["best_step"],
                "val_accuracy": rec["val_metrics"]["accuracy"],
                "val_macro_f1": rec["val_metrics"]["macro_f1"],
                "parameters": rec["parameters"],
                "training_time_s": rec["training_time_seconds"],
                "inference_ms_per_image": rec["inference_ms_per_image"],
                "peak_gpu_memory_mib": rec["peak_gpu_memory_mib"],
            }
        )

    axes[0].set_title("Validation Macro-F1 across Hyperparameter Trials")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("VAL Macro-F1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Loss across Hyperparameter Trials")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("VAL Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "residual_trials_curves.png", dpi=160)
    plt.close(fig)

    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    df.to_csv(out_dir / "residual_trials_summary.csv", index=False)
    print(df.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--out-dir", default="results/plots/m2_residual")
    p.add_argument("--arch-out", default="docs/resnet64_architecture.svg")
    args = p.parse_args()

    save_architecture_diagram(Path(args.arch_out))
    plot_trials(Path(args.runs_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
