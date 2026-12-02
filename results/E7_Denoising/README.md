# E7 Denoising VAE — original run artifacts

This directory is reserved for the **supplementary seventh VAE experiment**. E1–E6 remain the six required configurations, and E3 remains the selected frozen encoder.

E7 finished training in Google Colab using the E1 architecture and settings (latent dimension 64, β = 1, 20 epochs, batch size 128, Adam learning rate 0.001, seed 42), with Gaussian noise σ = 0.10 added **only to the image input** and a clean reconstruction target.

## Files for Malak to upload from the completed Colab run

Upload these four **original files** next to this README using Malak's GitHub account:

- `history.json` — genuine per-epoch logs for all 20 epochs
- `summary.json` — original full-precision final metrics
- `training_curves.png` — the original E7 training and validation curves
- `denoising_examples.png` — original clean/noisy/reconstructed validation examples

They were saved in Colab-mounted Google Drive at:

```text
/content/drive/MyDrive/T24_VAE_Results/VAE_6_Experiments/E7_Denoising/
```

**Do not upload** `checkpoint.pth` (large trained weights); keep it in Google Drive. Do not rename, regenerate, or transcribe the four listed files from screenshots.

GitHub cannot keep a truly empty directory, so this README is a placeholder that reserves the upload location. The files named above have **not** yet been committed.

The final rounded E7 numbers are temporarily recorded in [experiment_comparison.csv](../experiment_comparison.csv), and the controlled same-noise E1/E7 evaluation in [denoising_comparison.json](../denoising_comparison.json). After the original `history.json` is uploaded, running `python plot_vae_study.py` can generate extra E7 epoch curves alongside the six existing study figures, **without overwriting them**.

No change to `vae.py`, any E1–E6 checkpoints or histories, or Basant's work is needed.
