# E7 — Denoising Variational Autoencoder

E7 is the seventh experiment in the VAE study, extending the six original VAE ablations with a **noisy-input / clean-target** reconstruction task. It uses the same convolutional architecture as E1, independently initialized and trained from scratch.

## Experimental configuration

| Parameter | Value |
|---|---|
| Encoder input | Clean image plus Gaussian noise, clipped to [0, 1] |
| Reconstruction target | Original clean image |
| Input noise standard deviation | 0.10 |
| Latent dimension | 64 |
| β | 1 |
| Training epochs | 20 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Seed | 42 |
| Training images | 11,529 |
| Validation images | 1,281 |
| Input image shape | 3 × 64 × 64, RGB |

**Denoising protocol:** only the input was corrupted. The reconstruction term compared the decoded prediction with the clean target, and KL regularization used the standard-normal prior. Validation corruption was generated using a fixed seed to make the epoch curves consistent.

## Results at epoch 20

| Metric | Result |
|---|---:|
| Validation pixel MSE, noisy → clean | 0.018672 |
| Validation sampled-latent reconstruction SSE / image | 248.265 |
| Validation KL / image | 55.225 |
| Validation negative ELBO (β=1) | 303.490 |
| Active latent units | 64/64 |
| Training and validation epoch time | 66.40 s |
| Peak allocated CUDA memory | 151.33 MiB |

These values come from the **original uploaded** [summary.json](summary.json) and [20-epoch history.json](history.json). Pixel MSE uses deterministic `decoder(mu(input))`; negative ELBO uses sampled-latent reconstruction SSE plus analytic KL. Timing includes training and validation epoch loops.

## Training curves

![E7 original training curves](training_curves.png)

The 20-epoch history shows declining reconstruction error and noisy-to-clean validation MSE. Reproducible, individually labeled SVG graphs are available in [the seven-experiment plot collection](../plots/seven_experiments/).

## Visual reconstruction comparison

![E7 original vs noisy input vs denoised reconstruction](denoising_examples.png)

The reconstructions remove some of the visible high-frequency noise but are notably blurry, with considerable loss of detail.

## Fair denoising check against E1

E1 and E7 were evaluated on **identical corrupted validation images** with Gaussian noise σ=0.10 and clean targets.

| Metric | Value |
|---|---:|
| Unprocessed noisy input → clean MSE | 0.008991 |
| E1 baseline noisy → clean reconstruction MSE | 0.018729 |
| E7 denoising noisy → clean reconstruction MSE | 0.018672 |

E7's noisy-to-clean MSE is approximately **0.3% lower than E1's**, but both VAE outputs have higher pixel MSE than the unprocessed noisy input. This is a modest relative robustness improvement, **not** evidence that E7 removes more pixel error than it introduces.

This denoising validation condition differs from the **clean-input** E1–E6 study. Therefore, E7 should be included in the seven-run overview but **evaluated separately for model selection**. E3 remains the chosen representation model from the original clean-input study, and its checkpoint is unchanged.

## Experiment artifacts

- [20-epoch training and validation history](history.json)
- [Full-precision summary metrics](summary.json)
- [Original training curves image](training_curves.png)
- [Original denoising examples](denoising_examples.png)
- [E1–E7 same-noise evaluation record](../denoising_comparison.json)
- [Study methodology and comparative discussion](../../docs/vae_experiments.md)
- [Seven-run figures](../plots/seven_experiments/)
- [Reproducible denoising training script](../../train_denoising_vae.py) (defaults to a separate replication folder)

Model weights remain on the shared project Google Drive; the existing E3 checkpoint used by other team members has not changed.
