import numpy as np

from common.agent import Agent


def evaluate(agent: Agent, env, n_episodes: int = 10, seed: int = 0) -> dict[str, float]:
    returns, lengths, winners = [], [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        agent.reset()
        done, ep_return, ep_len = False, 0.0, 0
        while not done:
            obs, rew, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
            ep_return += rew
            ep_len += 1
            done = terminated or truncated
        returns.append(ep_return)
        lengths.append(ep_len)
        if "winner" in info:
            winners.append(info["winner"])   # 1 = we scored, -1 = opponent scored, 0 = draw

    res = {"return_mean": float(np.mean(returns)), "return_std": float(np.std(returns)),
           "length_mean": float(np.mean(lengths))}
    if winners:
        w = np.array(winners)
        res.update(win_rate=float(np.mean(w == 1)), draw_rate=float(np.mean(w == 0)),
                   loss_rate=float(np.mean(w == -1)))
    return res