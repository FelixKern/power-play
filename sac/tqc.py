from dataclasses import dataclass, field 

import torch
import torch.nn.functional as F

from common.replay_buffer import Batch
from sac.networks import QuantileEnsemble
from sac.sac import SACAgent, SACConfig


@dataclass
class TQCConfig(SACConfig):
    hidden_critic: list[int] = field(default_factory=lambda: [512, 512, 512]) 
    n_critics: int = 5          # N: number of critics
    n_quantiles: int = 25       # M: number of quantiles predicted by each critic
    drop_per_net: int = 2       # d: drop the d*N largest atoms of the pooled N*M target atoms (keep k*N, k = M - d)

class TQCAgent(SACAgent):
    """Truncated Quantile Critics (Kuznetsov et al., 2020) on top of SAC.

    Differences from SAC:
    - each critic predicts M quantiles of Z(s,a) instead of a scalar Q(s,a)
    - target: pool the N*M target atoms, sort them, drop the largest d*N
      (controls overestimation instead of the min over critics)
    - loss: quantile Huber loss against all kept target atoms
    - actor: maximizes the mean over all N*M atoms
    """

    cfg: TQCConfig

    def _build_critic(self, obs_dim: int, act_dim: int) -> torch.nn.Module:
        return QuantileEnsemble(obs_dim, act_dim, self.cfg.hidden_critic,
                                self.cfg.n_critics, self.cfg.n_quantiles)

    def _critic_loss(self, b: Batch, alpha: torch.Tensor) -> torch.Tensor:
        n_keep = (self.cfg.n_quantiles - self.cfg.drop_per_net) * self.cfg.n_critics
        with torch.no_grad():
            next_act, next_logp = self.actor(b.next_obs)
            z_next = self.critic_target(b.next_obs, next_act)            # (B, N, M)
            z_next = z_next.reshape(z_next.shape[0], -1)                 # (B, N*M)
            z_next = torch.sort(z_next, dim=1).values[:, :n_keep]        # (B, n_keep)
            target = b.rew + self.cfg.gamma * (1.0 - b.terminated) * (z_next - alpha * next_logp)
        z = self.critic(b.obs, b.act)                                    # (B, N, M)
        return quantile_huber_loss(z, target)

    def _q_for_actor(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.critic(obs, act).mean(dim=(1, 2)).unsqueeze(-1)     # (B, 1)


def quantile_huber_loss(quantiles: torch.Tensor, targets: torch.Tensor,
                        kappa: float = 1.0) -> torch.Tensor:
    """quantiles: (B, N, M) predicted, targets: (B, K) target atoms.

    rho_tau(delta) = |tau - 1{delta < 0}| * Huber_kappa(delta),  delta = target - quantile,
    with the quantile midpoints tau_m = (m + 0.5) / M.
    """
    n_quantiles = quantiles.shape[-1]
    tau = (torch.arange(n_quantiles, device=quantiles.device, dtype=quantiles.dtype) + 0.5) / n_quantiles
    pred = quantiles[..., None]                                          # (B, N, M, 1)
    targ = targets[:, None, None, :]                                     # (B, 1, 1, K)
    pred, targ = torch.broadcast_tensors(pred, targ)                     # (B, N, M, K)
    huber = F.huber_loss(pred, targ, reduction="none", delta=kappa)     
    with torch.no_grad():
        weight = (tau[None, None, :, None] - (targ < pred).to(pred.dtype)).abs()
    return (weight * huber).mean()