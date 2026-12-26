import numpy as np

from common.agent import Agent


def evaluate(agent: Agent, env, n_episodes: int = 10, seed: int = 0) -> dict[str, float]:
    """Run the deterministic policy for n_episodes.

    Episode i always uses seed + i, so successive evaluations see the same start
    states and the curves are comparable over training.
    """
    returns, lengths = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        agent.reset()
        done, ep_return, ep_len = False, 0.0, 0
        while not done:
            obs, rew, terminated, truncated, _ = env.step(agent.act(obs, deterministic=True))
            ep_return += rew
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_return)
        lengths.append(ep_len)
    return {"return_mean": float(np.mean(returns)), "return_std": float(np.std(returns)),
            "length_mean": float(np.mean(lengths))}