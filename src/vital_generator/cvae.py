from __future__ import annotations

from typing import Any


def require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('PyTorch is required; run: pip install -e ".[ml]"') from exc
    return torch


def build_model(
    feature_dim: int,
    condition_dim: int,
    latent_dim: int = 64,
    hidden_dim: int = 512,
    label_dim: int = 0,
    categorical_groups: list[tuple[int, int]] | None = None,
    module_sizes: list[int] | None = None,
    semantic_dim: int = 0,
    subtype_dim: int = 0,
):
    torch = require_torch()
    categorical_groups = categorical_groups or []
    module_sizes = module_sizes or [feature_dim]
    if sum(module_sizes) != feature_dim:
        raise ValueError("module_sizes must cover feature_dim exactly")

    class ResidualBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(hidden_dim, hidden_dim),
            )

        def forward(self, inputs):
            return inputs + self.layers(inputs)

    class ConditionalVAE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(feature_dim + condition_dim, hidden_dim),
                torch.nn.SiLU(),
                ResidualBlock(),
                ResidualBlock(),
                torch.nn.LayerNorm(hidden_dim),
            )
            self.mu = torch.nn.Linear(hidden_dim, latent_dim)
            self.logvar = torch.nn.Linear(hidden_dim, latent_dim)
            self.prior = torch.nn.Sequential(
                torch.nn.Linear(condition_dim, hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.SiLU(),
            )
            self.prior_mu = torch.nn.Linear(hidden_dim, latent_dim)
            self.prior_logvar = torch.nn.Linear(hidden_dim, latent_dim)
            self.decoder_trunk = torch.nn.Sequential(
                torch.nn.Linear(latent_dim + condition_dim, hidden_dim),
                torch.nn.SiLU(),
                ResidualBlock(),
                ResidualBlock(),
                torch.nn.LayerNorm(hidden_dim),
            )
            self.module_heads = torch.nn.ModuleList(
                torch.nn.Linear(hidden_dim, size) for size in module_sizes
            )
            self.label_head = (
                torch.nn.Linear(feature_dim, label_dim) if label_dim else None
            )
            self.semantic_head = (
                torch.nn.Linear(feature_dim, semantic_dim) if semantic_dim else None
            )
            self.latent_head = torch.nn.Linear(feature_dim, latent_dim)
            self.subtype_head = (
                torch.nn.Linear(feature_dim, subtype_dim) if subtype_dim else None
            )

        def decode_logits(self, z, condition):
            hidden = self.decoder_trunk(torch.cat((z, condition), dim=1))
            return torch.cat([head(hidden) for head in self.module_heads], dim=1)

        def activate(self, logits):
            features = torch.sigmoid(logits)
            if categorical_groups:
                features = features.clone()
                for start, length in categorical_groups:
                    features[:, start : start + length] = torch.softmax(
                        logits[:, start : start + length], dim=1
                    )
            return features

        def forward(self, x, condition):
            hidden = self.encoder(torch.cat((x, condition), dim=1))
            mu, logvar = self.mu(hidden), self.logvar(hidden)
            prior_hidden = self.prior(condition)
            prior_mu = self.prior_mu(prior_hidden)
            prior_logvar = self.prior_logvar(prior_hidden)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            logits = self.decode_logits(z, condition)
            return self.activate(logits), logits, mu, logvar, prior_mu, prior_logvar, z

        def generate(
            self, condition, count: int, temperature: float = 1.0, guidance: float = 1.0
        ):
            conditioned = condition.repeat(count, 1)
            prior_hidden = self.prior(conditioned)
            prior_mu = self.prior_mu(prior_hidden)
            prior_logvar = self.prior_logvar(prior_hidden)
            noise = torch.randn_like(prior_mu) * temperature
            z = prior_mu + noise * torch.exp(0.5 * prior_logvar)
            logits = self.decode_logits(z, conditioned)
            if guidance != 1.0:
                empty_condition = torch.zeros_like(conditioned)
                empty_hidden = self.prior(empty_condition)
                empty_mu = self.prior_mu(empty_hidden)
                empty_logvar = self.prior_logvar(empty_hidden)
                empty_z = empty_mu + noise * torch.exp(0.5 * empty_logvar)
                unconditional = self.decode_logits(empty_z, empty_condition)
                logits = unconditional + guidance * (logits - unconditional)
            return self.activate(logits)

        def classify(self, features):
            if self.label_head is None:
                raise RuntimeError("this model has no label head")
            return self.label_head(features)

        def semantic_projection(self, features):
            if self.semantic_head is None:
                raise RuntimeError("this model has no semantic head")
            return self.semantic_head(features)

        def reconstruct_latent(self, features):
            return self.latent_head(features)

        def classify_subtype(self, features):
            if self.subtype_head is None:
                raise RuntimeError("this model has no subtype head")
            return self.subtype_head(features)

    return ConditionalVAE()
