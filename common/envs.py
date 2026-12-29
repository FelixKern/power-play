import gymnasium as gym
import numpy as np

def make_env(name: str, render_mode: str | None = None) -> gym.Env:
    if name == "LunarLander-v3":
        env = gym.make(name, continuous=True, render_mode=render_mode)
    else:
        # Hockey: will be added here together with common/hockey_wrapper.py
        env = gym.make(name, render_mode=render_mode)
    # all agents act in [-1, 1]; the wrapper maps that to the env's real bounds
    # (e.g. Pendulum: [-2, 2]). Hockey is already [-1, 1], so it changes nothing there.
    return gym.wrappers.RescaleAction(env, min_action=np.float32(-1.0), max_action=np.float32(1.0))
