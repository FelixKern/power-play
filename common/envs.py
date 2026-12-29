import gymnasium as gym
import numpy as np

def make_env(name: str, render_mode: str | None = None, 
             max_episode_steps: int | None = None) -> gym.Env:

    kwargs = {"render_mode": render_mode, "max_episode_steps": max_episode_steps}
    if name == "LunarLander-v3":
        env = gym.make(name, continuous=True, **kwargs)
    else:
        # Hockey: will be added here together with common/hockey_wrapper.py
        env = gym.make(name, **kwargs)
    # all agents act in [-1, 1]; the wrapper maps that to the env's real bounds
    # (e.g. Pendulum: [-2, 2]). Hockey is already [-1, 1], so it changes nothing there.
    return gym.wrappers.RescaleAction(env, min_action=np.float32(-1.0), max_action=np.float32(1.0))




    