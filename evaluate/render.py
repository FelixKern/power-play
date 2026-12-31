import argparse
import json
import os

import gymnasium as gym

from common.envs import make_env
from sac.train import ALGOS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="folder with config.json and checkpoints/")
    p.add_argument("--checkpoint", default="final", help="e.g. final or step50000")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--video", default=None, help="folder for mp4 files (needs moviepy) instead of a window")
    p.add_argument("--opponent", choices=["weak", "strong"], default=None,
                   help="play against this opponent instead of the training env's opponent")
    args = p.parse_args()

    with open(os.path.join(args.run, "config.json")) as f:
        cfg = json.load(f)["config"]
    agent_cls, config_cls = ALGOS[cfg["args"]["algo"]]
    env_name = f"Hockey-{args.opponent}" if args.opponent else cfg["args"]["env"]
    env = make_env(env_name, render_mode="rgb_array" if args.video else "human")
    if args.video:
        env = gym.wrappers.RecordVideo(env, args.video, episode_trigger=lambda i: True,
                                       name_prefix=os.path.basename(os.path.normpath(args.run)))

    agent = agent_cls(env.observation_space.shape[0], env.action_space.shape[0],
                      config_cls(**cfg["agent"]))
    agent.load(os.path.join(args.run, "checkpoints", f"{args.checkpoint}.pt"))

    for i in range(args.episodes):
        obs, _ = env.reset(seed=30_000 + i)
        done, ep_return = False, 0.0
        while not done:
            obs, rew, terminated, truncated, _ = env.step(agent.act(obs, deterministic=True))
            ep_return += rew
            done = terminated or truncated
        print(f"episode {i}: return {ep_return:.1f}")
    env.close()


if __name__ == "__main__":
    main()