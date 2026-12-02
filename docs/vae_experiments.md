# VAE Experiments and Evaluation

The study contains **seven completed VAE experiments**: the six required settings ablations (E1–E6) plus E7, a supplementary denoising run. All used a 10-class ImageNet subset of 64 × 64 RGB images. The training split contains 11,529 images and the validation split contains 1,281. Each experiment used 20 epochs, batch size 128, Adam with learning rate 0.001, and seed 42.

The baseline configuration is a 64-dimensional latent space with β = 1 and no KL warm-up. Each other experiment changes one setting relative to this baseline.

## Experimental settings

| Experiment | Latent dimension | β during training | KL warm-up |
|---|---:|---:|---|
| E1 — Baseline | 64 | 1.0 | Off |
| E2 — Latent 32 | 32 | 1.0 | Off |
| E3 — Latent 128 | 128 | 1.0 | Off |
| E4 — Beta 0.5 | 64 | 0.5 | Off |
| E5 — Beta 2 | 64 | 2.0 | Off |
| E6 — KL warm-up | 64 | 1.0 | First 10 epochs |
| E7 — Denoising (noisy input) | 64 | 1.0 | Off |

For E6, the effective β increased from 0.1 in epoch 1 to 1.0 in epoch 10 and remained at 1.0 thereafter. E7 adds Gaussian noise (σ = 0.10) to the encoder input only and uses clean reconstruction targets. **E7 validation losses are not directly comparable to E1–E6 clean-input losses.**

## Evaluation

Reconstruction error and KL divergence were measured on the validation set after each epoch. The negative ELBO used for comparing experiments is `reconstruction + KL`, with β fixed to **1** for evaluation even when a different β was used in training.

Validation MSE is calculated from deterministic reconstructions using the posterior mean. Active latent units are the dimensions for which the variance of encoder means over the validation images exceeds 0.01. Reported time is the sum of training and validation epoch times; GPU memory is peak allocated CUDA memory.

## Results after 20 epochs

| Experiment | Validation MSE ↓ | Reconstruction ↓ | KL | Negative ELBO (β=1) ↓ | Active units | Time (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 0.01856 | 249.32 | 56.25 | 305.57 | 61/64 | 66.51 | 153.66 |
| E2 | 0.02007 | 259.92 | 47.33 | 307.25 | 32/32 | 60.59 | 149.05 |
| **E3** | **0.01741** | **236.92** | **58.75** | **295.68** | **124/128** | **58.42** | **162.87** |
| E4 | **0.01723** | **223.04** | 80.84 | 303.89 | 64/64 | 56.63 | 153.66 |
| E5 | 0.02031 | 276.82 | 36.12 | 312.94 | 64/64 | 57.24 | 153.66 |
| E6 | 0.01854 | 247.71 | 58.15 | 305.86 | 60/64 | 56.87 | 153.66 |
| E7 (noisy → clean) | 0.01867 | 248.26 | 55.22 | 303.49 | 64/64 | 66.40 | 151.33 |

The exact measurements for **all seven runs** are available in [experiment_comparison.csv](../results/experiment_comparison.csv), with genuine 20-epoch histories stored in [E1–E6](../results/) and [E7_Denoising](../results/E7_Denoising/history.json). E1–E6 use clean-input evaluation; E7 uses noisy inputs and clean targets. Reported time includes training and validation.

## Training and validation curves

![Training and validation reconstruction error](../results/plots/train_vs_validation_reconstruction.svg)

![Training and validation KL divergence](../results/plots/train_vs_validation_kl.svg)

The original [six-run validation negative ELBO](../results/plots/validation_negative_elbo.svg) and [six-run reconstruction](../results/plots/validation_reconstruction.svg) charts are retained as historical records.

### Seven-experiment curves

The seven-experiment charts include E7 from its **original uploaded training history**, with a dashed line and a prominent annotation indicating its noisy-input protocol.

![Validation pixel MSE for seven experiments](../results/plots/seven_experiments/validation_pixel_mse.svg)

![Validation reconstruction SSE for seven experiments](../results/plots/seven_experiments/validation_reconstruction.svg)

![Validation KL divergence for seven experiments](../results/plots/seven_experiments/validation_kl.svg)

![Validation negative ELBO for seven experiments](../results/plots/seven_experiments/validation_negative_elbo.svg)

![Training and validation reconstruction for all seven](../results/plots/seven_experiments/train_validation_reconstruction.svg)

![Training and validation KL for all seven](../results/plots/seven_experiments/train_validation_kl.svg)

Because E7 receives corrupted inputs, these shared graphs show its training progression **for completeness**, not as a directly comparable model-selection score.

## Discussion

Reducing the latent size to 32 (E2) increased reconstruction error, while increasing it to 128 (E3) improved both reconstruction and negative ELBO. The larger latent space used more GPU memory.

Reducing β to 0.5 (E4) gave the lowest reconstruction MSE and the highest KL. Increasing β to 2 (E5) reduced KL but produced worse reconstructions. This shows the trade-off between reconstructing image details and regularizing the latent distribution.

KL warm-up (E6) produced results close to the baseline: its validation negative ELBO was 305.86 compared with 305.57 for E1. No clear improvement was observed in this run.

**E3 (latent dimension 128) was selected** because it achieved the lowest validation negative ELBO, **295.68**, after the same 20-epoch training budget. E4 had slightly lower MSE but a considerably higher KL, giving it a worse negative ELBO under the common evaluation criterion.

## Posterior collapse

Posterior collapse can occur when the approximate posterior approaches the prior and the decoder makes little use of the latent variables. Typical signs are KL values approaching zero and few active latent units. All six experiments showed substantial KL and mostly active dimensions, so there was no evidence of *complete* posterior collapse. A few dimensions were inactive in some configurations, which means partial underuse cannot be ruled out.

The reconstructions retain broad shapes and colors but lose fine details. The [E3 and E4 reconstruction comparison](https://drive.google.com/file/d/1TsbPtCPc1NcFqxHNxqn0OKpaFdexHd-r/view) illustrates this. The comparison is based on one run per configuration; small differences should not be treated as statistically conclusive.

The original six-experiment training notebook is [T24_VAE_Experiments.ipynb](../results/T24_VAE_Experiments.ipynb). The seventh denoising run has a [reproducible E7 training and resume script](../train_denoising_vae.py), based on the completed Colab training protocol. The selected [E3 checkpoint](https://drive.google.com/file/d/1RvYug7dPSXC1YuVNoEC67lg2w_yTJDc7/view) is stored on Google Drive.

## Additional experiment: E7 — Denoising VAE

In addition to the **six required VAE settings experiments above**, E7 was trained independently for 20 epochs with the E1 baseline configuration (latent size 64, β = 1, Adam learning rate 0.001, batch size 128, seed 42). Gaussian noise (standard deviation σ = 0.10, on pixel values scaled to [0, 1]) was added **only to the encoder input**, clipped to [0, 1]. The reconstruction loss was calculated against the original **clean** image.

| E7 (epoch 20) | Value |
|---|---:|
| Validation pixel MSE, noisy → clean | 0.01867154 |
| Validation sampled-latent reconstruction SSE per image | 248.26490 |
| Validation KL per image | 55.22488 |
| Validation negative ELBO (β = 1) | 303.48978 |
| Active latent units | 64/64 |
| Training + validation epoch time | 66.39568 s |
| Peak CUDA allocated memory | 151.32520 MiB |

These measurements are taken from the **original files uploaded by Malak**: [E7 history.json](../results/E7_Denoising/history.json) and [E7 summary.json](../results/E7_Denoising/summary.json). E7 was evaluated on the same 1,281-image validation split, with Gaussian noise on its inputs. E7's validation error is measured on noisy inputs, whereas E1–E6 were evaluated on clean inputs. **Do not rank these input conditions as equivalent.**

### Original E7 visuals

![Original E7 training curves](../results/plots/seven_experiments/E7_training_curves.png)

![Clean, noisy and reconstructed validation examples](../results/plots/seven_experiments/E7_denoising_examples.png)

[Individual E7 validation MSE curve](../results/plots/seven_experiments/E7_validation_mse.svg) · [E7 reconstruction SSE curve](../results/plots/seven_experiments/E7_validation_reconstruction.svg) · [Fair E1/E7 same-noise comparison graph](../results/plots/seven_experiments/denoising_same_noise_comparison.svg)

### Controlled E1/E7 noisy-input comparison

Both checkpoints were evaluated on the **same 1,281 validation images** corrupted using the same Gaussian noise (σ = 0.10). Deterministic reconstructions used `decoder(mu(input))`; MSE was measured against the clean target.

| Metric | E1 baseline | E7 denoising |
|---|---:|---:|
| Clean → clean validation MSE | 0.018563 | 0.018727 |
| Noisy → clean validation MSE | 0.018729 | **0.018672** |

The unprocessed **noisy input MSE was 0.008991**. E7's noisy-input performance improved by approximately **0.3% relative to E1**, but neither VAE reconstruction improved pixel MSE over the original noisy image. Qualitatively, the outputs removed some visible high-frequency noise but remained blurry and lost fine image details. This is a limited improvement in relative robustness rather than successful recovery of the clean image.

The comparison is based on a single seed and noise realization. Small differences are not statistically conclusive.

The baseline-derived **E3** checkpoint stays selected based on the original clean-input study's lowest validation negative ELBO. It and all six original histories remain unchanged for downstream experiments.

[Recorded same-noise evaluation](../results/denoising_comparison.json) · [E7 history and summary](../results/E7_Denoising/) · [Original six-run Colab study notebook](../results/T24_VAE_Experiments.ipynb)
