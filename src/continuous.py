"""Continuous-action view of the environment, used for SAC (proposal: PPO and/or SAC).
The agent outputs a vector in [-1, 1]^3; it is mapped to an order quantity in [0, max_level] per supplier
and snapped to the nearest allowed order level, so the underlying dynamics and costs are unchanged."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ContinuousActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.levels = env.unwrapped.levels
        self.action_space = spaces.Box(-1.0, 1.0, shape=(env.unwrapped.n,), dtype=np.float32)

    def action(self, a):
        q = (np.clip(a, -1, 1) + 1) / 2 * self.levels.max()
        return np.abs(q[:, None] - self.levels[None, :]).argmin(axis=1).astype(np.int64)
