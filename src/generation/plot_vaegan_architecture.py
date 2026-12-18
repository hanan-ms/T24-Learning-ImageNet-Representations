"""Generate publication-quality VAE-GAN & Discriminator architecture diagram (SVG + PNG).

Covers all Milestone 2 report requirements:
- Complete block diagram (Encoder, Reparameterization, Decoder, Discriminator)
- Exact tensor input/output shapes at every stage
- Exact parameter counts (Encoder, Decoder, Discriminator, Total, Linear Probe)
- Training status (all trained from scratch, no pretrained weights, D discarded post-training)
- Alternating loss terms and conv3 Feature Matching path
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, facecolor, edgecolor, lw=1.6, linestyle="-", radius=0.12, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6, ls="-", zorder=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=lw, ls=ls),
        zorder=zorder,
    )


def build_diagram(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16.5, 9.8))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---- Header ----
    ax.text(
        8.25, 9.42,
        "VAE-GAN Architecture — Team T24 (Milestone 2)",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#0f172a",
    )
    ax.text(
        8.25, 9.02,
        "Total: 5,721,988 parameters  |  All components trained from scratch  |  No pretrained networks in model or loss",
        ha="center", va="center", fontsize=10.5, color="#475569",
    )

    # =========================================================================
    # ROW 1: ENCODER -> LATENT -> DECODER (VAE Generator: 2,957,251 params)
    # =========================================================================
    # Input image x
    draw_box(ax, 0.25, 6.75, 1.45, 1.30, "#f8fafc", "#475569", lw=1.6)
    ax.text(0.975, 7.62, "Input Image x", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.text(0.975, 7.26, "3 × 64 × 64", ha="center", va="center", fontsize=9.5, color="#1e293b", family="monospace")
    ax.text(0.975, 6.95, "RGB in [0, 1]", ha="center", va="center", fontsize=8.5, color="#64748b")

    # Encoder
    draw_box(ax, 2.05, 6.20, 4.15, 2.40, "#eff6ff", "#2563eb", lw=1.9)
    ax.text(4.125, 8.37, "Encoder  (1,738,976 params)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1d4ed8")
    ax.text(4.125, 8.08, "Trained from scratch  •  Kept after training", ha="center", va="center", fontsize=8.2, color="#3b82f6")
    enc_lines = [
        "Conv1: 3→32  (4×4, s=2, p=1) + ReLU   → 32×32×32",
        "Conv2: 32→64 (4×4, s=2, p=1) + ReLU   → 64×16×16",
        "Conv3: 64→128 (4×4, s=2, p=1) + ReLU  → 128×8×8",
        "Conv4: 128→256 (4×4, s=2, p=1) + ReLU → 256×4×4",
        "Flatten (4,096) → FC μ (128) & FC log σ² (128)",
    ]
    for i, line in enumerate(enc_lines):
        ax.text(2.22, 7.72 - i * 0.31, line, ha="left", va="center", fontsize=8.1, color="#1e293b", family="monospace")

    # Latent Space + Reparameterization
    draw_box(ax, 6.55, 6.55, 2.15, 1.70, "#f5f3ff", "#7c3aed", lw=1.8)
    ax.text(7.625, 7.98, "Latent Space (d=128)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#6d28d9")
    ax.text(7.625, 7.58, "z = μ + exp(0.5·log σ²)·ε", ha="center", va="center", fontsize=8.4, color="#1e293b", family="monospace")
    ax.text(7.625, 7.22, "ε ~ N(0, I₁₂₈)", ha="center", va="center", fontsize=8.8, color="#4c1d95")
    ax.text(7.625, 6.82, "KL(q(z|x) || N(0,I))  [β=1]", ha="center", va="center", fontsize=8.2, color="#6d28d9", fontweight="bold")

    # Prior sampling box
    draw_box(ax, 6.65, 5.25, 1.95, 0.78, "#faf5ff", "#9333ea", lw=1.4, linestyle="--")
    ax.text(7.625, 5.76, "Prior Sampling", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#7e22ce")
    ax.text(7.625, 5.46, "z_p ~ N(0, I₁₂₈)", ha="center", va="center", fontsize=8.6, color="#3b0764", family="monospace")

    # Decoder
    draw_box(ax, 9.05, 6.20, 4.45, 2.40, "#ecfdf5", "#059669", lw=1.9)
    ax.text(11.275, 8.37, "Decoder  (1,218,275 params)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#047857")
    ax.text(11.275, 8.08, "Trained from scratch  •  Kept after training", ha="center", va="center", fontsize=8.2, color="#10b981")
    dec_lines = [
        "FC (128 → 4,096) → Reshape 256×4×4",
        "ConvT1: 256→128 (4×4, s=2, p=1) + ReLU → 128×8×8",
        "ConvT2: 128→64  (4×4, s=2, p=1) + ReLU → 64×16×16",
        "ConvT3: 64→32   (4×4, s=2, p=1) + ReLU → 32×32×32",
        "ConvT4: 32→3    (4×4, s=2, p=1) + Sigmoid → 3×64×64",
    ]
    for i, line in enumerate(dec_lines):
        ax.text(9.22, 7.72 - i * 0.31, line, ha="left", va="center", fontsize=8.0, color="#1e293b", family="monospace")

    # Output images
    draw_box(ax, 13.85, 6.55, 2.40, 1.70, "#f8fafc", "#475569", lw=1.6)
    ax.text(15.05, 7.98, "Decoded Images", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax.text(15.05, 7.58, "Recon:  x̂ = Dec(z)", ha="center", va="center", fontsize=8.8, color="#047857", family="monospace")
    ax.text(15.05, 7.24, "Prior:  x_p = Dec(z_p)", ha="center", va="center", fontsize=8.8, color="#7e22ce", family="monospace")
    ax.text(15.05, 6.84, "3 × 64 × 64  in [0, 1]", ha="center", va="center", fontsize=8.5, color="#64748b")

    # Row 1 arrows
    draw_arrow(ax, 1.72, 7.40, 2.03, 7.40)
    draw_arrow(ax, 6.22, 7.40, 6.53, 7.40)
    draw_arrow(ax, 8.72, 7.40, 9.03, 7.40)
    draw_arrow(ax, 13.52, 7.40, 13.83, 7.40)
    # Prior -> Decoder arrow
    ax.annotate(
        "", xy=(9.03, 6.55), xytext=(8.62, 5.64),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color="#9333ea", lw=1.5, ls="--", connectionstyle="arc3,rad=0.18"),
        zorder=4,
    )

    # =========================================================================
    # ROUTING BUS: Real x and Fake (x̂, x_p) -> Discriminator
    # =========================================================================
    # Real x straight down to Discriminator Inputs
    draw_arrow(ax, 0.975, 6.73, 0.975, 4.44, color="#2563eb", lw=1.6)
    ax.text(1.08, 5.65, "Real x\n(TRAIN)", ha="left", va="center", fontsize=8.4, color="#1d4ed8", fontweight="bold")

    # Decoded (x̂, x_p) routed cleanly along y = 4.92 to Discriminator Inputs
    ax.plot([15.05, 15.05, 1.65], [6.53, 4.92, 4.92], color="#059669", lw=1.6, zorder=3)
    draw_arrow(ax, 1.65, 4.92, 1.65, 4.44, color="#059669", lw=1.6)
    ax.text(11.3, 5.06, "Fake inputs: Recon x̂ & Prior x_p  →  judged by Discriminator", ha="center", va="center", fontsize=8.6, color="#047857", fontweight="bold")

    # =========================================================================
    # ROW 2: DISCRIMINATOR (2,764,737 params — Trained from Scratch)
    # =========================================================================
    # Discriminator input box
    draw_box(ax, 0.25, 2.75, 2.15, 1.67, "#fff7ed", "#ea580c", lw=1.6)
    ax.text(1.325, 4.14, "D Input (3×64×64)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#c2410c")
    ax.text(1.325, 3.74, "Real x  |  Recon x̂  |  Prior x_p", ha="center", va="center", fontsize=7.9, color="#1e293b")
    ax.text(1.325, 3.34, "Rescaled: 2x − 1", ha="center", va="center", fontsize=8.6, color="#9a3412", family="monospace")
    ax.text(1.325, 3.00, "Range [-1, 1]", ha="center", va="center", fontsize=8.2, color="#64748b")

    # Main Discriminator Container
    draw_box(ax, 2.70, 2.50, 10.60, 2.15, "#fef2f2", "#dc2626", lw=1.9)
    ax.text(
        8.00, 4.43,
        "Convolutional Discriminator  (2,764,737 params  |  Trained from Scratch  |  Spectral Norm  |  Discarded After Training)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#b91c1c",
    )

    d_blocks = [
        ("SN-Conv1", "3 → 64\n4×4, s=2, p=1\nLeakyReLU(0.2)", "64×32×32", "#ffffff", "#dc2626"),
        ("SN-Conv2", "64 → 128\n4×4, s=2, p=1\nLeakyReLU(0.2)", "128×16×16", "#ffffff", "#dc2626"),
        ("SN-Conv3 ★", "128 → 256\n4×4, s=2, p=1\nLeakyReLU(0.2)", "256×8×8", "#fef3c7", "#d97706"),
        ("SN-Conv4", "256 → 512\n4×4, s=2, p=1\nLeakyReLU(0.2)", "512×4×4", "#ffffff", "#dc2626"),
        ("Flatten + Head", "Flatten 8,192\nSN-Linear\n8,192 → 1", "1 Logit", "#ffffff", "#dc2626"),
    ]
    bx = 2.90
    bw = 1.82
    gap = 0.27
    for idx, (title, body, shape, fc, ec) in enumerate(d_blocks):
        draw_box(ax, bx, 2.72, bw, 1.46, fc, ec, lw=1.5 if idx != 2 else 2.0, radius=0.09, zorder=3)
        ax.text(bx + bw / 2, 3.98, title, ha="center", va="center", fontsize=8.9, fontweight="bold", color="#991b1b" if idx != 2 else "#b45309", zorder=4)
        ax.text(bx + bw / 2, 3.40, body, ha="center", va="center", fontsize=7.6, color="#1e293b", family="monospace", zorder=4)
        ax.text(bx + bw / 2, 2.89, shape, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#475569", family="monospace", zorder=4)
        if idx < len(d_blocks) - 1:
            draw_arrow(ax, bx + bw + 0.02, 3.45, bx + bw + gap - 0.02, 3.45, color="#b91c1c", lw=1.4)
        bx += bw + gap

    # Discriminator output box
    draw_box(ax, 13.65, 2.75, 2.60, 1.67, "#ffe4e6", "#be123c", lw=1.6)
    ax.text(14.95, 4.14, "Adversarial Output", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#9f1239")
    ax.text(14.95, 3.74, "P(real) = σ(logit)", ha="center", va="center", fontsize=8.8, color="#1e293b", family="monospace")
    ax.text(14.95, 3.36, "BCEWithLogitsLoss", ha="center", va="center", fontsize=8.4, color="#881337")
    ax.text(14.95, 3.00, "Real label smoothing = 0.9", ha="center", va="center", fontsize=8.0, color="#64748b")

    # Arrows into & out of Discriminator
    draw_arrow(ax, 2.42, 3.58, 2.68, 3.58, color="#c2410c", lw=1.6)
    draw_arrow(ax, 13.32, 3.58, 13.63, 3.58, color="#be123c", lw=1.6)

    # =========================================================================
    # ROW 3: LOSS OBJECTIVES & DOWNSTREAM USAGE
    # =========================================================================
    # Feature Matching arrow from SN-Conv3 down to Loss box
    conv3_cx = 2.90 + 2 * (bw + gap) + bw / 2  # center x of SN-Conv3
    draw_arrow(ax, conv3_cx, 2.70, conv3_cx, 1.98, color="#d97706", lw=1.8, ls="--")
    ax.text(conv3_cx + 0.14, 2.26, "★ Feature Matching\nMSE on D conv3 (λ_FM = 250)", ha="left", va="center", fontsize=8.1, color="#b45309", fontweight="bold")

    # Left Box: Alternating Training & Loss Weights
    draw_box(ax, 0.25, 0.25, 10.65, 1.70, "#f1f5f9", "#334155", lw=1.6)
    ax.text(
        0.48, 1.72,
        "Alternating Training Protocol (v2_stable: 50 epochs, 5-epoch VAE warmup, Adam β₁=0.5, TTUR lr_G=3e-4 / lr_D=1e-4, grad clip=5.0)",
        ha="left", va="center", fontsize=8.8, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.48, 1.24,
        "• Turn 1 (Update D):       L_D  =  BCE(D(x), 0.9)  +  0.5 · [ BCE(D(x̂), 0)  +  BCE(D(x_p), 0) ]",
        ha="left", va="center", fontsize=8.6, color="#991b1b", family="monospace",
    )
    ax.text(
        0.48, 0.80,
        "• Turn 2 (Update E + Dec): L_G  =  1.0 · L_recon(SSE)  +  1.0 · L_KL  +  250.0 · L_FM(conv3)  +  15.0 · L_adv(x̂, x_p)",
        ha="left", va="center", fontsize=8.6, color="#1d4ed8", family="monospace",
    )
    ax.text(
        0.48, 0.43,
        "   Note: During Turn 2, Discriminator weights are frozen; adversarial & conv3 feature-matching gradients flow back into Encoder + Decoder.",
        ha="left", va="center", fontsize=8.0, color="#475569",
    )

    # Right Box: Downstream & Parameter Summary
    draw_box(ax, 11.20, 0.25, 5.05, 1.70, "#f0fdf4", "#15803d", lw=1.6)
    ax.text(11.42, 1.72, "Post-Training Deployment & Parameter Summary", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#166534")
    summary_lines = [
        "• Generator (Enc + Dec): 2,957,251 params (Kept)",
        "• Discriminator (D):     2,764,737 params (Discarded)",
        "• Frozen Encoder → Linear Probe: 1,290 params (Table 2.4)",
        "• Decoder → Prior & Ledoit-Wolf Class-Cond Sampling",
    ]
    for i, line in enumerate(summary_lines):
        ax.text(11.42, 1.32 - i * 0.29, line, ha="left", va="center", fontsize=8.2, color="#1e293b")

    svg_path = out_dir / "vaegan_architecture.svg"
    png_path = out_dir / "vaegan_architecture.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Saved:\n  - {svg_path}\n  - {png_path}")
    return fig


if __name__ == "__main__":
    out = Path("/content/drive/MyDrive/T24_Milestone_2/phase3_vaegan_eval")
    build_diagram(out)
