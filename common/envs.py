import gymnasium as gym


def make_env(name: str, render_mode: str | None = None) -> gym.Env:
    if name == "LunarLander-v3":
        return gym.make(name, continuous=True, render_mode=render_mode)
    # Hockey: will be added here together with common/hockey_wrapper.py 
    return gym.make(name, render_mode=render_mode)
