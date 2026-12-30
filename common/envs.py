import gymnasium as gym
import numpy as np
from hockey.hockey_env import Mode
from common.hockey_wrapper import HockeyWrapper

HOCKEY_ENVS = {
    "Hockey-weak": ("NORMAL", "weak"),                 # full game vs. weak basic opponent
    "Hockey-strong": ("NORMAL", "strong"),             # full game vs. strong basic opponent
    "Hockey-shooting": ("TRAIN_SHOOTING", "static"),   # training camp: score against a static opponent
    "Hockey-defense": ("TRAIN_DEFENSE", "static"),     # training camp: block incoming shots
    "Hockey-mixed": ("NORMAL", ["weak", "strong"]),    # full game, opponent drawn at every reset
}


def make_env(name: str, render_mode: str | None = None,
             max_episode_steps: int | None = None, **hockey_kwargs) -> gym.Env:
    # max_episode_steps: overrides the envs time limit (None = the envs default, e.g. 200 for Pendulum)
    # Used for the Q-bias measurement.
    # hockey_kwargs: passed to HockeyWrapper, e.g. touch_bonus=1.0 (reward tuning)

    if name in HOCKEY_ENVS:
        mode, opponent = HOCKEY_ENVS[name]
        return HockeyWrapper(mode=Mode[mode], opponent=opponent, render_mode=render_mode,
                             **hockey_kwargs)

    kwargs = {"render_mode": render_mode, "max_episode_steps": max_episode_steps}
    if name == "LunarLander-v3":
        env = gym.make(name, continuous=True, **kwargs)
    else:
        env = gym.make(name, **kwargs)

    return gym.wrappers.RescaleAction(env, min_action=np.float32(-1.0), max_action=np.float32(1.0))