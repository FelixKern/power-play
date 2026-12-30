import numpy as np
from hockey.hockey_env import BasicOpponent

from common.hockey_wrapper import HockeyWrapper
from common.replay_buffer import ReplayBuffer


def prefill_buffer(buffer: ReplayBuffer, env: HockeyWrapper, n_steps: int,
                   players: tuple[str, str] = ("strong", "weak"),
                   both_sides: bool = True) -> dict[str, float]:
    """Fill the replay buffer with games between the scripted basic opponents before training.
    Off-policy learning does not need data from the agents own policy, so the agent can start
    from these demonstrations instead of uniform random actions. 
    """
    p1, p2 = (BasicOpponent(weak=(p == "weak")) for p in players)
    hockey = env.env                  # the raw HockeyEnv inside the wrapper
    winners, steps = [], 0
    while steps < n_steps:
        obs1, _ = hockey.reset()
        obs2 = hockey.obs_agent_two()
        done = False
        while not done and steps < n_steps:
            a1, a2 = p1.act(obs1), p2.act(obs2)
            next1, _, done, _, info1 = hockey.step(np.hstack([a1, a2]))
            next2, info2 = hockey.obs_agent_two(), hockey.get_info_agent_two()
            terminated = info1["winner"] != 0          # goal = real end, time limit = no end

            buffer.add(obs1, a1, env.reward_from_info(info1, done), next1, terminated)
            if both_sides:                              # info2["winner"] is already mirrored
                buffer.add(obs2, a2, env.reward_from_info(info2, done), next2, terminated)
            obs1, obs2 = next1, next2
            steps += 1
        if done:
            winners.append(info1["winner"])
    w = np.array(winners)
    return {"games": len(w), "transitions": len(buffer),
            "left_win_rate": float(np.mean(w == 1)) if len(w) else 0.0,
            "draw_rate": float(np.mean(w == 0)) if len(w) else 0.0}