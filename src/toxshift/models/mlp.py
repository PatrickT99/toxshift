"""Multitask feed-forward network with masked BCE training, MC-dropout prediction and
penultimate-feature extraction (for the last-layer Laplace approximation)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class MLPConfig:
    hidden: tuple[int, ...] = (512, 256)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 20
    extra: dict = field(default_factory=dict)


class MultitaskMLP(nn.Module):
    def __init__(self, in_dim: int, n_tasks: int, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_tasks)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def masked_bce_with_logits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy over observed (non-NaN) labels only."""
    mask = ~torch.isnan(y)
    loss = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(y), reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def _to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


def train_mlp(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_valid: np.ndarray,
    Y_valid: np.ndarray,
    cfg: MLPConfig,
    *,
    seed: int,
    device: str | torch.device = "cpu",
) -> tuple[MultitaskMLP, dict]:
    """Train with Adam and early stopping on validation masked BCE.

    Returns the model restored to its best validation epoch, plus a training summary.
    """
    device = torch.device(device)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = MultitaskMLP(X_train.shape[1], Y_train.shape[1], cfg.hidden, cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    Xt, Yt = _to_tensor(X_train, device), _to_tensor(Y_train, device)
    Xv, Yv = _to_tensor(X_valid, device), _to_tensor(Y_valid, device)

    best_state = copy.deepcopy(model.state_dict())
    best_val, bad, history = float("inf"), 0, []
    n = len(Xt)
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        train_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = masked_bce_with_logits(model(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(idx)
        train_loss /= n

        model.eval()
        with torch.no_grad():
            val_loss = masked_bce_with_logits(model(Xv), Yv).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val - 1e-5:
            best_val, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    summary = {"best_val_loss": best_val, "epochs_run": len(history), "history": history}
    return model, summary


@torch.no_grad()
def predict_logits(
    model: MultitaskMLP,
    X: np.ndarray,
    *,
    mc_dropout: bool = False,
    n_samples: int = 1,
    seed: int | None = None,
    batch_size: int = 4096,
) -> np.ndarray:
    """Return logits of shape ``(n_samples, N, K)``.

    With ``mc_dropout=True`` dropout stays active at inference and each sample is a
    stochastic forward pass; otherwise ``n_samples`` must be 1.
    """
    if not mc_dropout and n_samples != 1:
        raise ValueError("n_samples > 1 requires mc_dropout=True")
    device = next(model.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)
    model.train(mode=mc_dropout)  # only dropout layers behave differently; no batch-norm here
    Xt = _to_tensor(X, device)
    out = np.empty((n_samples, len(X), model.head.out_features), dtype=np.float32)
    for s in range(n_samples):
        for start in range(0, len(Xt), batch_size):
            out[s, start : start + batch_size] = model(Xt[start : start + batch_size]).cpu().numpy()
    model.eval()
    return out


@torch.no_grad()
def extract_features(model: MultitaskMLP, X: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
    """Penultimate-layer activations in eval mode, shape ``(N, H)``."""
    device = next(model.parameters()).device
    model.eval()
    Xt = _to_tensor(X, device)
    chunks = [
        model.features(Xt[start : start + batch_size]).cpu().numpy()
        for start in range(0, len(Xt), batch_size)
    ]
    return np.concatenate(chunks, axis=0)


def last_layer_params(model: MultitaskMLP) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weight (K, H), bias (K,))`` of the output layer as numpy arrays."""
    return (
        model.head.weight.detach().cpu().numpy().astype(np.float64),
        model.head.bias.detach().cpu().numpy().astype(np.float64),
    )
