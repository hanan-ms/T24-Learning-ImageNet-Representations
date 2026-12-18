import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

from vae import Encoder, Decoder, VAE


def _maybe_sn(module: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(module) if use_sn else module


class Discriminator(nn.Module):
    """4-layer 4x4 strided Conv Discriminator (64x64x3 -> 4x4x512 -> 1 logit).

    Also exposes intermediate conv3 features (256x8x8) for learned-similarity
    feature matching without any pretrained network.
    """

    def __init__(self, use_spectral_norm: bool = True):
        super().__init__()
        self.use_spectral_norm = use_spectral_norm

        self.block1 = nn.Sequential(
            _maybe_sn(nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = nn.Sequential(
            _maybe_sn(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = nn.Sequential(
            _maybe_sn(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block4 = nn.Sequential(
            _maybe_sn(nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1), use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = _maybe_sn(nn.Linear(512 * 4 * 4, 1), use_spectral_norm)

    def forward(self, x: torch.Tensor):
        # Center [0, 1] images to [-1, 1] for symmetric discriminator activations
        h = x * 2.0 - 1.0
        h = self.block1(h)
        h = self.block2(h)
        feat = self.block3(h)      # (B, 256, 8, 8) used for Feature Matching
        h = self.block4(feat)      # (B, 512, 4, 4)
        h = torch.flatten(h, start_dim=1)
        logit = self.fc(h).squeeze(1)
        return logit, feat


class VAEGAN(nn.Module):
    """Combined VAE + Discriminator container."""

    def __init__(self, latent_dim: int = 128, use_spectral_norm: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.vae = VAE(latent_dim=latent_dim)
        self.discriminator = Discriminator(use_spectral_norm=use_spectral_norm)

    @property
    def encoder(self):
        return self.vae.encoder

    @property
    def decoder(self):
        return self.vae.decoder
