# nets.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ActionSpec:
    """
    Action range for environment.
    We assume symmetric range by default, but keep both low/high for clarity.
    """
    low: float = -50.0
    high: float = 50.0

    @property
    def scale(self) -> float:
        # map tanh output [-1,1] to [low,high]
        return (self.high - self.low) / 2.0

    @property
    def bias(self) -> float:
        return (self.high + self.low) / 2.0


def unit_to_env(a_unit: torch.Tensor, spec: ActionSpec) -> torch.Tensor:
    """Map actions from [-1,1] to [low,high]."""
    return a_unit * spec.scale + spec.bias


def env_clip(a_env: torch.Tensor, spec: ActionSpec) -> torch.Tensor:
    """Clip actions to [low,high]."""
    return torch.clamp(a_env, spec.low, spec.high)


class GaussianActor(nn.Module):
    """
    Gaussian policy with tanh-squash:
      - network outputs mu, log_std for pre-squash Gaussian
      - sample z ~ N(mu, std), then a_unit = tanh(z) in [-1,1]
      - map a_unit to env range via linear transform
      - return a_env and corrected logp(a_env|s)
    """
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        log_std_bounds: Tuple[float, float] = (-5.0, 2.0),
        dropout_p: float = 0.0,
        action_spec: Optional[ActionSpec] = None,
    ):
        super().__init__()
        assert obs_dim > 0 and act_dim > 0
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.log_std_bounds = log_std_bounds
        self.action_spec = action_spec or ActionSpec()

        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, hidden), nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(p=dropout_p),
        )
        self.mu_head = nn.Linear(hidden, self.act_dim)
        self.log_std_head = nn.Linear(hidden, self.act_dim)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(s)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h)
        log_std = torch.clamp(log_std, self.log_std_bounds[0], self.log_std_bounds[1])
        return mu, log_std

    def sample(
        self,
        s: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            a_env:  (B, act_dim) actions in env range [low, high]
            logp:   (B, 1) log pi(a_env | s) with tanh + linear correction
            a_unit: (B, act_dim) tanh output in [-1,1]
        """
        mu, log_std = self.forward(s)
        std = torch.exp(log_std)

        if deterministic:
            z = mu
        else:
            eps = torch.randn_like(mu)
            z = mu + std * eps

        a_unit = torch.tanh(z)
        a_env = unit_to_env(a_unit, self.action_spec)
        a_env = env_clip(a_env, self.action_spec)

        # log p(z) under Gaussian N(mu, std)
        # shape: (B, act_dim) -> sum to (B,1)
        logp_z = -0.5 * (
            ((z - mu) / (std + 1e-8)) ** 2
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        logp_z = logp_z.sum(dim=-1, keepdim=True)

        # tanh correction: log |det d(tanh(z))/dz| = sum log(1 - tanh(z)^2)
        logp_tanh = torch.log(1.0 - a_unit.pow(2) + 1e-8).sum(dim=-1, keepdim=True)

        # linear transform Jacobian: a_env = scale * a_unit + bias
        # det = scale^{act_dim}
        log_det_linear = self.act_dim * math.log(self.action_spec.scale + 1e-8)

        logp_env = logp_z - logp_tanh - log_det_linear
        return a_env, logp_env, a_unit


class CriticTwin(nn.Module):
    """Twin Q-networks Q1(s,a), Q2(s,a)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        assert obs_dim > 0 and act_dim > 0
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)

        def make_q():
            return nn.Sequential(
                nn.Linear(self.obs_dim + self.act_dim, hidden), nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(hidden, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x), self.q2(x)
