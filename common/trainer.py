from collections import defaultdict
from typing import Callable

import gymnasium as gym
import numpy as np

from common.agent import Agent
from common.logger import Logger
from common.replay_buffer import ReplayBuffer
from evaluate.evaluate import evaluate


def train_off_policy(agent: Agent, env: gym.Env, eval_env: gym.Env, buffer: ReplayBuffer,
                     logger: Logger, *, total_steps: int, start_steps: int, batch_size: int,
                     updates_per_step: int = 1, eval_every: int = 5_000,
                     eval_episodes: int = 10, checkpoint_every: int = 50_000,
                     seed: int = 0, extra_eval: Callable[[Agent], dict] | None = None) -> None:
    """Generic loop for any off-policy agent, counted in env steps.

    - the first `start_steps` steps use uniform random actions (fills the buffer, exploration)
    - afterwards: one env step, then `updates_per_step` gradient steps
    - every `eval_every` steps: evaluate the deterministic policy on `eval_env`
    """
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    agent.reset()
    ep_return, ep_len, episode = 0.0, 0, 0
    stats = defaultdict(list)  # update statistics collected during the current episode

    for step in range(1, total_steps + 1):

        # Randomly sampled actions from a uniform distribution for the first `start_steps` 
        # steps, for better exploration. Afterwards use the agent's policy. 
        if step <= start_steps:
            act = env.action_space.sample()
        else:
            act = agent.act(obs)

        next_obs, rew, terminated, truncated, _ = env.step(act)
        # Only `terminated` cuts off bootstrapping (done flag d). A time-limit truncation is not a real
        # end of the episode, so the target keeps bootstrapping: y = r + gamma * V(s').
        buffer.add(obs, act, rew, next_obs, terminated)
        obs = next_obs
        ep_return += rew
        ep_len += 1

        if step > start_steps and len(buffer) >= batch_size:
            for _ in range(updates_per_step):
                for k, v in agent.update(buffer.sample(batch_size)).items():
                    stats[k].append(v)

        if terminated or truncated:
            episode += 1
            logger.log_episode(step=step, episode=episode, ep_return=ep_return, length=ep_len,
                               **{k: float(np.mean(v)) for k, v in stats.items()})
            obs, _ = env.reset()
            agent.reset()
            ep_return, ep_len = 0.0, 0
            stats.clear()

        if step % eval_every == 0:
            res = evaluate(agent, eval_env, n_episodes=eval_episodes, seed=10_000 + seed)
            if extra_eval is not None:
                res.update(extra_eval(agent))
            logger.log_eval(step=step, **res)
            print(f"step {step:>8d} | episode {episode:>5d} | "
                  f"eval return {res['return_mean']:9.2f} +/- {res['return_std']:.2f}"  
                  + (f" | Q bias {res['q_bias']:8.2f}" if "q_bias" in res else "")
                  + (f" | win {res['win_rate']:.2f} draw {res['draw_rate']:.2f} loss {res['loss_rate']:.2f}"
                     if "win_rate" in res else "")
                  + (f" | win vs weak {res['win_rate_weak']:.2f} vs strong {res['win_rate_strong']:.2f}"
                     if "win_rate_weak" in res else ""), flush=True)

        if step % checkpoint_every == 0:
            agent.save(logger.checkpoint_path(f"step{step}"))

    agent.save(logger.checkpoint_path("final"))