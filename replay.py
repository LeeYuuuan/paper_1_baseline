# replay.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch


@dataclass
class Batch:
    obs: torch.Tensor       # (B, obs_dim)
    act: torch.Tensor       # (B, act_dim)
    rew: torch.Tensor       # (B, 1)
    next_obs: torch.Tensor  # (B, obs_dim)
    done: torch.Tensor      # (B, 1)


class ReplayBuffer:
    """
    Simple circular replay buffer.

    Stores transitions:
        (obs, act, rew, next_obs, done)

    Notes:
    - obs, next_obs: float32 vectors
    - act: float32 vector (flattened)
    - rew: float32 scalar
    - done: float32 scalar (0/1)
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: str = "cpu"):
        assert obs_dim > 0 and act_dim > 0 and capacity > 0
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.capacity = int(capacity)
        self.device = torch.device(device)

        self.obs_buf = np.zeros((capacity, self.obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((capacity, self.act_dim), dtype=np.float32)
        self.rew_buf = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs_buf = np.zeros((capacity, self.obs_dim), dtype=np.float32)
        self.done_buf = np.zeros((capacity, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def store(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)

        act = np.asarray(act, dtype=np.float32)
        # allow (M,2) action or flat action
        act = act.reshape(-1)

        assert obs.shape[0] == self.obs_dim, f"obs_dim mismatch: {obs.shape[0]} vs {self.obs_dim}"
        assert next_obs.shape[0] == self.obs_dim, f"next_obs_dim mismatch: {next_obs.shape[0]} vs {self.obs_dim}"
        assert act.shape[0] == self.act_dim, f"act_dim mismatch: {act.shape[0]} vs {self.act_dim}"

        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr, 0] = float(rew)
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr, 0] = 1.0 if bool(done) else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        assert self.size > 0, "replay buffer is empty"
        assert batch_size > 0
        idx = np.random.randint(0, self.size, size=batch_size)

        obs = torch.as_tensor(self.obs_buf[idx], device=self.device)
        act = torch.as_tensor(self.act_buf[idx], device=self.device)
        rew = torch.as_tensor(self.rew_buf[idx], device=self.device)
        next_obs = torch.as_tensor(self.next_obs_buf[idx], device=self.device)
        done = torch.as_tensor(self.done_buf[idx], device=self.device)

        return Batch(obs=obs, act=act, rew=rew, next_obs=next_obs, done=done)

    @torch.no_grad()
    def to(self, device: str) -> "ReplayBuffer":
        self.device = torch.device(device)
        return self
