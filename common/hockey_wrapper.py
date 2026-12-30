from typing import Callable

import gymnasium as gym
import numpy as np
from hockey.hockey_env import BasicOpponent, HockeyEnv, Mode

# an opponent maps its (mirrored) observation to its 4-dim action
Opponent = Callable[[np.ndarray], np.ndarray]


def make_opponent(name: str) -> Opponent:
    # 'weak' / 'strong': the scripted BasicOpponent
    if name in ("weak", "strong"):
        return BasicOpponent(weak=(name == "weak")).act
    # 'static': does not move (for training camp tasks)
    if name == "static":
        return lambda obs: np.zeros(4)
    raise ValueError(f"unknown opponent {name!r}")


class HockeyWrapper(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, mode: Mode = Mode.NORMAL, 
                 opponent: str | Opponent | list[str | Opponent] = "weak",
                 render_mode: str | None = None,
                 touch_bonus: float = 0.0, direction_bonus: float = 0.0,
                 closeness_weight: float = 1.0):
        self.env = HockeyEnv(mode=mode)
        self.set_opponent(opponent)
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32) # only the agents 4 dim action, not the opponents
        # TODO: reward tuning 
        # weights of the shaping terms, see step(). Defaults = the envs own reward. 
        # The sparse game result (+10 win / -10 loss / 0 draw) is never changed.
        #   closeness_weight: envs penalty for being far from the puck while it moves towards
        #                     our goal in our half (<= 0, sums to at most about -30 per game)
        #   touch_bonus:      +1 * bonus each time we catch the puck (info["reward_touch_puck"])
        #   direction_bonus:  puck velocity towards the opponents goal
        #                     (info["reward_puck_direction"], sums to at most about +1 per game,
        #                     useful weights are rather 1 to 10)
        self.touch_bonus = touch_bonus
        self.direction_bonus = direction_bonus
        self.closeness_weight = closeness_weight

    def set_opponent(self, opponent: str | Opponent | list[str | Opponent]) -> None:
        # swap the opponent, for self-play with a frozen copy of the agent.
        # A list is a pool: at every reset one of them is drawn uniformly at random, e.g.
        # ["weak", "strong"]. All their games go into the same replay buffer (off-policy).
        pool = opponent if isinstance(opponent, list) else [opponent]
        self.pool = [make_opponent(o) if isinstance(o, str) else o for o in pool]
        self.opponent = self.pool[0]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)               # seeds self.np_random (used to draw the opponent)
        self.opponent = self.pool[self.np_random.integers(len(self.pool))]
        obs, info = self.env.reset(seed=seed)
        self._render()
        return obs.astype(np.float32), info

    def reward_from_info(self, info: dict, done: bool) -> float:
        result = 10.0 * info["winner"] if done else 0.0
        # TODO: reward tuning: change the weights in init, or add new terms here
                # (penalty per step or a bonus for shots on goal)
        return float(result
                     + self.closeness_weight * info["reward_closeness_to_puck"]
                     + self.touch_bonus * info["reward_touch_puck"]
                     + self.direction_bonus * info["reward_puck_direction"])

    def step(self, action):
        opp_action = self.opponent(self.env.obs_agent_two())
        obs, _, done, _, info = self.env.step(np.hstack([action, opp_action]))

        # The env reports a goal and the time limit both as done (truncated is always False).
        # Only a goal really ends the game. At the time limit the critic must still bootstrap.
        terminated = info["winner"] != 0
        truncated = done and not terminated

        # calculating the reward from the game result again with additional shaping terms
        reward = self.reward_from_info(info, done)

        self._render()
        return obs.astype(np.float32), float(reward), terminated, truncated, info

    def _render(self):
        if self.render_mode == "human":
            self.env.render(mode="human")

    def render(self):
        if self.render_mode is not None:
            return self.env.render(mode=self.render_mode)

    def close(self):
        self.env.close()