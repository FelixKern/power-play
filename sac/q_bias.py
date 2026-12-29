# Follows the bias evaluation of REDQ (Chen et al., ICLR 2021), official code:
# https://github.com/watchernyu/REDQ/blob/main/redq/utils/bias_utils.py
import gymnasium as gym
import numpy as np
import torch

from sac.sac import SACAgent


@torch.no_grad()
def q_bias(agent: SACAgent, env: gym.Env, n_states: int = 1000, cutoff: int = 350,
           seed: int = 0) -> dict[str, float]:
    """Q-estimation bias: critic estimate minus soft Monte Carlo return.

    - run episodes with the stochastic policy (the critic estimates its value) until
      `n_states` state-action pairs are collected (REDQ: n_mc_eval = 1000)
    - soft discounted return, backwards (the critic learns the soft Q-value):
          G_t = r_t + gamma * (G_{t+1} - alpha * log pi(a_{t+1}|s_{t+1})),   G_{T-1} = r_{T-1}
    - use only the first `cutoff` steps of every episode (REDQ: n_mc_cutoff = 350 with
      1000-step episodes): later states would miss the rewards after the time limit
    - Q estimate: mean over all critic outputs (SAC: both critics, TQC: all N*M atoms)
    - normalized bias per state: bias / max(|G_t|, 10)
    """
    gamma = agent.cfg.gamma
    alpha = agent.log_alpha.exp().item()
    obs_all, act_all, ret_all = [], [], []
    episode = 0
    while len(ret_all) < n_states:
        obs, _ = env.reset(seed=seed + episode)
        episode += 1
        observations, actions, rewards, logps = [], [], [], []
        done = False
        while not done:
            o = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
            a, logp = agent.actor(o)                     # sampled action, not the mean
            a = a.squeeze(0).cpu().numpy()
            next_obs, rew, terminated, truncated, _ = env.step(a)
            observations.append(obs)
            actions.append(a)
            rewards.append(float(rew))
            logps.append(logp.item())
            obs = next_obs
            done = terminated or truncated

        # compute soft discounted returns backwards
        T = len(rewards)
        returns = np.zeros(T)
        returns[T - 1] = rewards[T - 1]
        for t in range(T - 2, -1, -1):
            returns[t] = rewards[t] + gamma * (returns[t + 1] - alpha * logps[t + 1])
        obs_all += observations[:cutoff]
        act_all += actions[:cutoff]
        ret_all += list(returns[:cutoff])

    obs_t = torch.as_tensor(np.array(obs_all), dtype=torch.float32, device=agent.device)
    act_t = torch.as_tensor(np.array(act_all), dtype=torch.float32, device=agent.device)
    # Q estimate: mean over all critic outputs (SAC: both critics, TQC: all N*M atoms)
    q_pred = agent.critic(obs_t, act_t).reshape(len(obs_all), -1).mean(dim=1).cpu().numpy()
    q_true = np.array(ret_all)
    bias = q_pred - q_true
    norm_bias = bias / np.maximum(np.abs(q_true), 10.0)
    return {"q_pred": float(q_pred.mean()), "q_true": float(q_true.mean()),
            "q_bias": float(bias.mean()), "q_bias_std": float(bias.std()),
            "q_bias_norm": float(norm_bias.mean()), "q_bias_norm_std": float(norm_bias.std())}