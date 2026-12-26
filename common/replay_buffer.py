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
    """Ring buffer with preallocated numpy arrays. The oldest transitions get overwritten."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 1_000_000,
                 device: str | torch.device = "cpu", seed: int | None = None):
        self.capacity = capacity
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0   # next index to write
        self.size = 0  # number of valid entries

    def add(self, obs, act, rew, next_obs, terminated) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        idx = self.rng.integers(0, self.size, size=batch_size)
        to_t = lambda x: torch.as_tensor(x[idx], device=self.device)
        return Batch(to_t(self.obs), to_t(self.act), to_t(self.rew),
                     to_t(self.next_obs), to_t(self.terminated))

    def __len__(self) -> int:
        return self.size