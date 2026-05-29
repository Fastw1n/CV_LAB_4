from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _model_condition(condition: torch.Tensor) -> torch.Tensor:
    if condition.dim() == 1:
        condition = condition.unsqueeze(1)
    return condition.float() * 2.0 - 1.0


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        condition_dim: int = 0,
        image_channels: int = 3,
        feature_maps: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        input_dim = latent_dim + condition_dim
        fm = feature_maps
        self.net = nn.Sequential(
            nn.ConvTranspose2d(input_dim, fm * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(fm * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(fm * 8, fm * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(fm * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(fm * 4, fm * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(fm * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(fm * 2, fm, 4, 2, 1, bias=False),
            nn.BatchNorm2d(fm),
            nn.ReLU(True),
            nn.ConvTranspose2d(fm, image_channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        if self.condition_dim:
            if condition is None:
                raise ValueError("Conditional generator requires condition tensor.")
            z = torch.cat([z, _model_condition(condition)], dim=1)
        return self.net(z.view(z.size(0), z.size(1), 1, 1))


class Critic(nn.Module):
    def __init__(
        self,
        condition_dim: int = 0,
        image_channels: int = 3,
        feature_maps: int = 64,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        in_channels = image_channels + condition_dim
        fm = feature_maps
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, fm, 4, 2, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(fm, fm * 2, 4, 2, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(fm * 2, fm * 4, 4, 2, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(fm * 4, fm * 8, 4, 2, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(fm * 8, 1, 4, 1, 0, bias=True),
        )

    def forward(self, image: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        if self.condition_dim:
            if condition is None:
                raise ValueError("Conditional critic requires condition tensor.")
            condition = _model_condition(condition).view(condition.size(0), self.condition_dim, 1, 1)
            condition_map = condition.expand(-1, -1, image.size(2), image.size(3))
            image = torch.cat([image, condition_map], dim=1)
        return self.net(image).view(image.size(0))


def weights_init(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)


def build_models(
    mode: str,
    latent_dim: int,
    feature_maps: int,
    image_channels: int = 3,
) -> tuple[Generator, Critic, dict[str, Any]]:
    condition_dim = 1 if mode == "conditional" else 0
    generator = Generator(
        latent_dim=latent_dim,
        condition_dim=condition_dim,
        image_channels=image_channels,
        feature_maps=feature_maps,
    )
    critic = Critic(
        condition_dim=condition_dim,
        image_channels=image_channels,
        feature_maps=feature_maps,
    )
    config = {
        "mode": mode,
        "latent_dim": latent_dim,
        "feature_maps": feature_maps,
        "image_channels": image_channels,
        "condition_dim": condition_dim,
    }
    return generator, critic, config


def load_matching_state_dict(module: nn.Module, source: dict[str, torch.Tensor]) -> list[str]:
    current = module.state_dict()
    matched = {
        key: value
        for key, value in source.items()
        if key in current and current[key].shape == value.shape
    }
    current.update(matched)
    module.load_state_dict(current)
    return sorted(matched.keys())
