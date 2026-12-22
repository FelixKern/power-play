from typing import NamedTuple

import numpy as np
import torch


class Batch(NamedTuple):
    """A sampled minibatch, as torch tensors. Shapes for batch size B:"""
    obs: torch.Tensor        # (B, obs_dim)
    act: torch.Tensor        # (B, act_dim)
    rew: torch.Tensor        # (B, 1)
    next_obs: torch.Tensor   # (B, obs_dim)
    terminated: torch.Tensor # (B, 1), 1.0 if the episode really ended (not truncated)


class ReplayBuffer:

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 1_000_000,
                 device: str | torch.device = "cpu", seed: int | None = None):
        pass

    def add(self, obs, act, rew, next_obs, terminated) -> None:
        pass

    def sample(self, batch_size: int) -> Batch:
        pass

    def __len__(self) -> int:
        return self.size
