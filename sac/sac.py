import copy
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from common.agent import Agent
from common.replay_buffer import Batch
from sac.networks import QEnsemble, SquashedGaussianActor


@dataclass
class SACConfig:
    gamma: float = 0.99                # discount factor for the MDP
    tau: float = 0.005                 # Polyak factor for the target critic
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    hidden_actor: list[int] = field(default_factory=lambda: [256, 256])
    hidden_critic: list[int] = field(default_factory=lambda: [256, 256])
    n_critics: int = 2                 # clipped double Q: min over the critics
    init_alpha: float = 1.0
    target_entropy: float | None = None  # if None, defaults to -act_dim (the "automatic" heuristic from SAC paper)


class SACAgent(Agent):
    """Soft Actor-Critic with automatic temperature tuning (Haarnoja et al., 2018)."""

    def __init__(self, obs_dim: int, act_dim: int, config: SACConfig,
                 device: str | torch.device = "cpu"):
        self.cfg = config
        self.device = torch.device(device)
        self.act_dim = act_dim

        self.actor = SquashedGaussianActor(obs_dim, act_dim, config.hidden_actor).to(self.device)
        self.critic = self._build_critic(obs_dim, act_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

        # alpha is optimized in log space so that it stays positive
        self.log_alpha = torch.tensor(np.log(config.init_alpha), dtype=torch.float32,
                                      device=self.device, requires_grad=True)
        self.target_entropy = (config.target_entropy if config.target_entropy is not None
                               else -float(act_dim))

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.lr_alpha)


    def _build_critic(self, obs_dim: int, act_dim: int) -> torch.nn.Module:
        return QEnsemble(obs_dim, act_dim, self.cfg.hidden_critic, self.cfg.n_critics)


    def _critic_loss(self, b: Batch, alpha: torch.Tensor) -> torch.Tensor:
        # y = r + gamma (1 - d) [ min_k Q_targ_k(s', a') - alpha log pi(a'|s') ],  a' ~ pi(.|s')
        with torch.no_grad():
            next_act, next_logp = self.actor(b.next_obs) 
            q_next = self.critic_target(b.next_obs, next_act).min(dim=1, keepdim=True).values
            target = b.rew + self.cfg.gamma * (1.0 - b.terminated) * (q_next - alpha * next_logp)
        q = self.critic(b.obs, b.act)                                   # (B, n)
        # sum of the per-critic MSE losses
        return F.mse_loss(q, target.expand_as(q), reduction="none").mean(dim=0).sum()


    def _q_for_actor(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.critic(obs, act).min(dim=1, keepdim=True).values   # (B, 1)


    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            a, _ = self.actor(o, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy()


    def update(self, b: Batch) -> dict[str, float]:
        alpha = self.log_alpha.exp().detach()

        # update both critics
        # L_critic = E_s,a,r,s' [(Q(s, a) - y)^2], summed over the n critics
        critic_loss = self._critic_loss(b, alpha)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # actor update
        act, logp = self.actor(b.obs) # sample fresh actions for the actor loss
        # L_pi = E_s [alpha log pi(a|s) - min_k Q_k(s, a)]
        actor_loss = (alpha * logp - self._q_for_actor(b.obs, act)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()  
        self.actor_opt.step()

        # automatic temperature tuning 
        # L_alpha = -E_s [log alpha * (log pi(a|s) + target_entropy)]
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # target critic update, Polyak averaging
        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.mul_(1.0 - self.cfg.tau).add_(p, alpha=self.cfg.tau)

        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "alpha_loss": alpha_loss.item(), "alpha": alpha.item(),
                "entropy": -logp.mean().item()}

    def save(self, path: str) -> None:
        torch.save({
            "config": asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.alpha_opt.load_state_dict(ckpt["alpha_opt"])