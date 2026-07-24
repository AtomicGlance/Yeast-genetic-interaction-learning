"""Beta-annealed variational autoencoder for SVD query scores."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class VAEConfig:
    input_dim: int
    latent_dim: int = 9
    hidden_dim: int = 96
    epochs: int = 50
    batch_size: int = 128
    learning_rate: float = 1e-3
    warmup_epochs: int = 25
    validation_fraction: float = 0.2
    patience: int = 12
    seed: int = 42


class VariationalAutoencoder(nn.Module):
    """Small fully connected VAE for dense low-dimensional profiles."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_variance = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(values)
        return self.mu(hidden), self.log_variance(hidden)

    @staticmethod
    def reparameterize(
        mean: torch.Tensor, log_variance: torch.Tensor
    ) -> torch.Tensor:
        standard_deviation = torch.exp(0.5 * log_variance)
        noise = torch.randn_like(standard_deviation)
        return mean + noise * standard_deviation

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_variance = self.encode(values)
        latent = self.reparameterize(mean, log_variance)
        return self.decoder(latent), mean, log_variance


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batch_loss(
    model: VariationalAutoencoder,
    batch: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reconstruction, mean, log_variance = model(batch)
    reconstruction_loss = functional.mse_loss(
        reconstruction, batch, reduction="sum"
    ) / batch.shape[0]
    kl_divergence = (
        -0.5
        * torch.sum(1 + log_variance - mean.pow(2) - log_variance.exp())
        / batch.shape[0]
    )
    total = reconstruction_loss + beta * kl_divergence
    return total, reconstruction_loss, kl_divergence


def _evaluate(
    model: VariationalAutoencoder,
    loader: DataLoader,
    beta: float,
) -> tuple[float, float, float]:
    model.eval()
    totals = np.zeros(3, dtype=np.float64)
    examples = 0
    with torch.no_grad():
        for (batch,) in loader:
            total, reconstruction, kl_divergence = _batch_loss(model, batch, beta)
            batch_size = batch.shape[0]
            totals += np.asarray(
                [total.item(), reconstruction.item(), kl_divergence.item()]
            ) * batch_size
            examples += batch_size
    return tuple((totals / examples).tolist())


def train_vae(
    features: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    latent_dim: int = 9,
    hidden_dim: int | None = None,
    epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    warmup_epochs: int = 25,
    validation_fraction: float = 0.2,
    patience: int = 12,
    seed: int = 42,
    training_indices: np.ndarray | None = None,
    validation_indices: np.ndarray | None = None,
) -> dict[str, object]:
    """Train a VAE, retaining the best validation checkpoint and artifacts."""

    values = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=str)
    if values.ndim != 2 or values.shape[0] != labels.shape[0]:
        raise ValueError("features must be 2D and labels must match its rows.")
    if not np.isfinite(values).all():
        raise ValueError("features contain non-finite values.")
    if not 1 <= latent_dim < values.shape[1]:
        raise ValueError("latent_dim must be positive and smaller than input_dim.")
    if values.shape[0] < 8:
        raise ValueError("At least eight query profiles are required for train/validation.")

    _set_seed(seed)
    hidden = hidden_dim or max(32, min(128, values.shape[1] * 2))
    config = VAEConfig(
        input_dim=values.shape[1],
        latent_dim=latent_dim,
        hidden_dim=hidden,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_epochs=warmup_epochs,
        validation_fraction=validation_fraction,
        patience=patience,
        seed=seed,
    )

    if (training_indices is None) != (validation_indices is None):
        raise ValueError("Provide both training_indices and validation_indices.")
    if training_indices is None:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(values.shape[0])
        validation_size = max(1, int(round(values.shape[0] * validation_fraction)))
        validation_indices = indices[:validation_size]
        training_indices = indices[validation_size:]
    else:
        training_indices = np.asarray(training_indices, dtype=int)
        validation_indices = np.asarray(validation_indices, dtype=int)
        combined = np.concatenate([training_indices, validation_indices])
        if (
            training_indices.ndim != 1
            or validation_indices.ndim != 1
            or len(training_indices) < 2
            or len(validation_indices) < 1
            or len(np.unique(combined)) != len(combined)
            or combined.min() < 0
            or combined.max() >= len(values)
        ):
            raise ValueError("The supplied query split is invalid or overlapping.")

    scaler = StandardScaler()
    training_values = scaler.fit_transform(values[training_indices]).astype(np.float32)
    validation_values = scaler.transform(values[validation_indices]).astype(np.float32)
    all_values = scaler.transform(values).astype(np.float32)

    training_loader = DataLoader(
        TensorDataset(torch.from_numpy(training_values)),
        batch_size=min(batch_size, len(training_values)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_values)),
        batch_size=min(batch_size, len(validation_values)),
        shuffle=False,
    )

    model = VariationalAutoencoder(config.input_dim, hidden, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, float | int]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_validation = float("inf")
    best_validation_reconstruction = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        beta = min(1.0, (epoch - 1) / max(1, warmup_epochs - 1))
        model.train()
        totals = np.zeros(3, dtype=np.float64)
        examples = 0
        for (batch,) in training_loader:
            optimizer.zero_grad(set_to_none=True)
            total, reconstruction, kl_divergence = _batch_loss(model, batch, beta)
            total.backward()
            optimizer.step()
            batch_count = batch.shape[0]
            totals += np.asarray(
                [total.item(), reconstruction.item(), kl_divergence.item()]
            ) * batch_count
            examples += batch_count

        train_total, train_reconstruction, train_kl = (totals / examples).tolist()
        validation_total, validation_reconstruction, validation_kl = _evaluate(
            model, validation_loader, beta
        )
        history.append(
            {
                "epoch": epoch,
                "beta": beta,
                "train_total": train_total,
                "train_reconstruction": train_reconstruction,
                "train_kl": train_kl,
                "validation_total": validation_total,
                "validation_reconstruction": validation_reconstruction,
                "validation_kl": validation_kl,
            }
        )

        if validation_total < best_validation - 1e-6:
            best_validation = validation_total
            best_validation_reconstruction = validation_reconstruction
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        posterior_mean, _ = model.encode(torch.from_numpy(all_values))
    embeddings = posterior_mean.numpy().astype(np.float32)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(config)},
        destination / "model.pt",
    )
    np.savez_compressed(
        destination / "scaler.npz",
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
    )
    embedding_columns = [f"z_{index + 1:02d}" for index in range(latent_dim)]
    embedding_frame = pd.DataFrame(embeddings, columns=embedding_columns)
    embedding_frame.insert(0, "label", labels)
    embedding_frame.to_csv(destination / "latent_embeddings.tsv", sep="\t", index=False)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(destination / "training_history.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        history_frame["epoch"],
        history_frame["train_total"],
        label="Train",
        color="#386cb0",
        linewidth=1.8,
    )
    axis.plot(
        history_frame["epoch"],
        history_frame["validation_total"],
        label="Validation",
        color="#d9a441",
        linewidth=1.8,
        linestyle="--",
    )
    axis.set(
        title="VAE loss by epoch",
        xlabel="Epoch",
        ylabel="Loss per profile",
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "loss_curve.png", dpi=180)
    plt.close(figure)

    summary: dict[str, object] = {
        "config": asdict(config),
        "epochs_completed": int(history_frame["epoch"].iloc[-1]),
        "best_validation_total": best_validation,
        "best_validation_reconstruction": best_validation_reconstruction,
        "training_profiles": int(len(training_indices)),
        "validation_profiles": int(len(validation_indices)),
        "latent_shape": list(embeddings.shape),
        "validation_split_unit": "query profiles",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "embeddings": embeddings,
        "history": history_frame,
        "summary": summary,
    }
