import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.networks import mlp

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


class SquashedGaussianActor(nn.Module):
    """pi(a|s): a = tanh(u), u ~ N(mu(s), sigma(s)). Actions lie in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int]):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 2 * act_dim)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        """Returns (action, log_prob) with shapes (B, act_dim) and (B, 1)."""
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        # reparameterization trick: the sample is differentiable w.r.t. mean and std
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        action = torch.tanh(u)

        # log pi(a|s) = log N(u; mu, sigma) - sum_i log(1 - tanh(u_i)^2)
        # with the numerically stable form log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))
        log_prob = torch.distributions.Normal(mean, std).log_prob(u).sum(-1, keepdim=True)
        log_prob -= (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1, keepdim=True)
        return action, log_prob


class QEnsemble(nn.Module):
    """n independent Q-networks Q_k(s, a). Output (B, n)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], n_nets: int = 2):
        super().__init__()
        self.nets = nn.ModuleList(mlp(obs_dim + act_dim, hidden, 1) for _ in range(n_nets))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        # cols are the outputs of the n networks, shape (B, n)
        return torch.cat([net(x) for net in self.nets], dim=-1)


class QuantileEnsemble(nn.Module):
    """n networks, each predicting M quantiles of the return distribution Z(s, a).

    Output (B, n_nets, n_quantiles).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int],
                 n_nets: int = 5, n_quantiles: int = 25):
        super().__init__()
        # each network outputs n_quantiles values, so the last layer has n_quantiles outputs.
        self.nets = nn.ModuleList(mlp(obs_dim + act_dim, hidden, n_quantiles)
                                  for _ in range(n_nets))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        # cols are the outputs of the n networks, shape (B, n_nets, n_quantiles)
        return torch.stack([net(x) for net in self.nets], dim=1)