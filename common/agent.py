from abc import ABC, abstractmethod

import numpy as np

from common.replay_buffer import Batch


class Agent(ABC):

    @abstractmethod
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Return one action for one observation.

        obs: shape (obs_dim,). Returns shape (act_dim,), inside the env's action bounds.
        deterministic=True is used for evaluation and in the tournament
        (no exploration noise / the mean of a stochastic policy).
        """

    @abstractmethod
    def update(self, batch: Batch) -> dict[str, float]:
        """Do one gradient step on a batch from the replay buffer.

        Returns scalars to log, e.g. {"critic_loss": 0.3, "actor_loss": -12.0}.
        The training loop averages them per episode and writes them to metrics.csv.
        """

    @abstractmethod
    def save(self, path: str) -> None:
        """Write everything needed to act (and to resume training) to `path`."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Load what `save` wrote, into an agent built with the same config."""

    def reset(self) -> None:
        """Called at the start of every episode, e.g. to reset a noise process."""
