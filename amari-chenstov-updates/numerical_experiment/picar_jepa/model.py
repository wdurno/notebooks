"""Single-scale LeWorldModel objective with a small spatial CNN."""

import math

import torch
from torch import nn


class WorldModel(nn.Module):
    def __init__(self, width=32, conditioned=True):
        super().__init__()
        self.width, self.conditioned = width, conditioned
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(768, width),
        )
        self.predictor = nn.Sequential(nn.Linear(3 * (width + 5), 192), nn.SiLU(),
                                       nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, width))
        self.register_buffer("units", torch.tensor([math.pi / 3, .664, .437, .2]))

    def encode(self, rgb):
        if rgb.dtype != torch.uint8 or rgb.shape[-1] != 3:
            raise ValueError("expected native uint8 RGB channels last")
        x = rgb.reshape(-1, *rgb.shape[-3:]).permute(0, 3, 1, 2)
        x = x.to(torch.float32, memory_format=torch.channels_last).mul_(1 / 255).sub_(.5)
        return self.encoder(x).reshape(*rgb.shape[:-3], self.width)

    def predict(self, z, action, dt):
        action = action / self.units if self.conditioned else torch.zeros_like(action)
        features = torch.cat((z, action, dt.unsqueeze(-1).to(z)), dim=-1)
        return self.predictor(features.flatten(-2))

    def objective(self, rgb, action, dt, directions, weight):
        z = self.encode(rgb).float()
        pred = self.predict(z[:, :3], action, dt).float()
        pred_loss = (pred - z[:, 3]).square().sum(-1).mean()
        regularizer = sigreg(z, directions)
        return pred_loss + weight * regularizer, pred_loss, regularizer


def sigreg(z, directions):
    """Time-position mean of sketched Epps-Pulley quadratures (positive t)."""
    if z.ndim != 3 or directions.ndim != 2 or directions.shape[0] != z.shape[-1]:
        raise ValueError("expected batch × time × latent and latent × sketches")
    # Trig and characteristic moments stay FP32 under mixed precision.
    with torch.autocast(z.device.type, enabled=False):
        h = z.float().transpose(0, 1) @ directions.float()
        grid = torch.linspace(.2, 4., 17, device=z.device)
        gaussian = (-grid.square() / 2).exp()
        phase = h.unsqueeze(-1) * grid
        residual = (phase.cos().mean(1) - gaussian).square() + phase.sin().mean(1).square()
        return z.shape[0] * torch.trapezoid(residual * gaussian, grid, dim=-1).mean()


def sketches(width, count, generator, device):
    gaussian = torch.randn(width, count, generator=generator)
    return nn.functional.normalize(gaussian, dim=0).to(device)


@torch.no_grad()
def health(z):
    centered = z.flatten(0, -2).detach().double().cpu()
    centered -= centered.mean(0)
    cov = centered.T @ centered / max(1, len(centered) - 1)
    values = torch.linalg.eigvalsh(cov).clamp_min(0.)
    energy = values.sum()
    p = values / energy.clamp_min(1e-30)
    return {"effective_rank": float((-torch.special.xlogy(p, p).sum()).exp()) if energy else 0.,
            "variance_mean": float(values.mean()), "variance_min": float(cov.diag().min()),
            "eigenvalues": values.flip(0).tolist()}
