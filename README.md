# Learning ImageNet Representations with Variational Autoencoders and GANs

CSE473 Computational Intelligence — Team T24

## VAE Architecture

We implemented a convolutional Variational Autoencoder in PyTorch for 64 × 64 RGB images. The encoder consists of four convolutional layers followed by separate mean and log-variance outputs. The reparameterization trick is used to sample the latent vector, and the decoder reconstructs the image using transposed convolutions.

The objective combines squared-error reconstruction loss and KL divergence, weighted by β.

[Architecture and layer dimensions](docs/vae_architecture.md) · [Architecture diagram](docs/vae_architecture.svg) · [Model implementation](vae.py)

## Baseline Training

The baseline model was trained for 20 epochs with latent dimension 64, β = 1, Adam optimizer, learning rate 0.001, and batch size 128. The original baseline is a separate run from E1 in the six-experiment study.

[Training script](train_vae.py) · [Baseline results](results/baseline/) · [Baseline checkpoint](https://drive.google.com/file/d/1US8y1jP3kFUNhqHgGHwFSbYWOc4yca17/view)

## VAE Experiments — seven completed runs

The six required VAE ablations (E1–E6) study latent dimension, β, and KL warm-up. **E7 adds a seventh, supplementary denoising experiment** using the same architecture and clean reconstruction targets but noise-corrupted inputs. All seven runs trained for 20 epochs with 11,529 training and 1,281 validation images, batch size 128, Adam learning rate 0.001, and seed 42.

| Experiment | Latent | Training β | KL warm-up | Validation input → target | VAL pixel MSE ↓ | Negative ELBO (β=1) ↓ |
|---|---:|---:|---|---|---:|---:|
| E1 — Baseline | 64 | 1.0 | Off | Clean → clean | 0.018563 | 305.57 |
| E2 — Latent 32 | 32 | 1.0 | Off | Clean → clean | 0.020070 | 307.25 |
| **E3 — Latent 128** | **128** | **1.0** | **Off** | **Clean → clean** | **0.017414** | **295.68** |
| E4 — Beta 0.5 | 64 | 0.5 | Off | Clean → clean | **0.017229** | 303.89 |
| E5 — Beta 2 | 64 | 2.0 | Off | Clean → clean | 0.020310 | 312.94 |
| E6 — KL warm-up | 64 | 1.0 | First 10 epochs | Clean → clean | 0.018536 | 305.86 |
| E7 — Denoising | 64 | 1.0 | Off | **Noisy → clean** | 0.018672 | 303.49 |

**E7 is shown in the same seven-experiment overview but is evaluated on a different input condition.** Its losses should not be ranked directly against E1–E6 clean-input measurements. **E3 remains the selected model** based on the lowest validation negative ELBO from the original clean-input experiments. E4 has the best clean-input reconstruction MSE, but higher KL divergence.

[Full experimental methodology](docs/vae_experiments.md) · [Seven-row results CSV](results/experiment_comparison.csv) · [Original six-run Colab study](results/T24_VAE_Experiments.ipynb)

## Experiment E7 — Denoising VAE

E7 was trained independently from scratch using the E1 settings (latent 64, β=1). Gaussian noise σ=0.10 was added **only to the encoder input**; the reconstruction target remained the clean image. Its final noisy-to-clean validation MSE was **0.018672**, validation reconstruction SSE **248.265**, KL **55.225**, negative ELBO **303.490**, with **64/64** active units. Combined training-and-validation epoch time was **66.40 s** and peak allocated GPU memory **151.33 MiB**.

Both E1 and E7 were additionally evaluated on *the same noisy validation inputs*: E1 yielded MSE **0.018729** and E7 **0.018672**. The noisy inputs themselves had MSE **0.008991**, so denoising training improved slightly over the E1 VAE but **neither VAE reconstruction outperformed leaving the noisy image unchanged in pixel MSE**.

### E7 training curves

![E7 original training and validation curves](results/plots/seven_experiments/E7_training_curves.png)

### E7 reconstruction examples — clean, noisy, decoded

![E7 qualitative denoising examples](results/plots/seven_experiments/E7_denoising_examples.png)

[Full E7 experiment results](results/E7_Denoising/) · [Original 20-epoch history](results/E7_Denoising/history.json) · [Original summary](results/E7_Denoising/summary.json) · [Denoising training code](train_denoising_vae.py) · [Same-noise comparison](results/denoising_comparison.json)

## Training and Validation Curves — all seven experiments

The charts below use the actual 20-epoch histories from **E1–E7**. E7 is distinguished with a dashed line because it receives noisy inputs; all other runs use clean inputs.

![Seven-experiment validation pixel MSE](results/plots/seven_experiments/validation_pixel_mse.svg)

![Seven-experiment validation negative ELBO](results/plots/seven_experiments/validation_negative_elbo.svg)

![Seven-experiment training versus validation reconstruction](results/plots/seven_experiments/train_validation_reconstruction.svg)

![Seven-experiment training versus validation KL divergence](results/plots/seven_experiments/train_validation_kl.svg)

![Fair same-noise E1 E7 robustness check](results/plots/seven_experiments/denoising_same_noise_comparison.svg)

[All seven-experiment charts](results/plots/seven_experiments/) · [Legacy original six-run plots](results/plots/) · [Plot regeneration code](plot_vae_study.py)

## Model Checkpoints

The dataset and model weights are stored on Google Drive rather than GitHub.

[All six experiment checkpoints](https://drive.google.com/drive/folders/11uIykXqDXNIukItKjxJA81N2B253q0rB) · [Selected E3 checkpoint](https://drive.google.com/file/d/1RvYug7dPSXC1YuVNoEC67lg2w_yTJDc7/view)
