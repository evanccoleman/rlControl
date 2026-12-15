# memory_wrappers.py

"""
Environment wrappers that give any agent a short memory.

FrameStack lets Stable-Baselines3 agents (PPO, TD3, ...) see the last few
observations the same way FrameDDPG does with its own deque, so stacking can
be compared across algorithms. PreviousAction appends the last action to the
observation.
"""

import collections

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class FrameStack(gym.Wrapper):
    """
    Gives the agent the last stack_size observations as one flat vector.

    Uses the same convention as FrameDDPG: the newest observation goes in the
    rightmost slot, and after a reset the stack is filled with copies of the
    first observation ("we haven't moved yet").
    """

    def __init__(self, env, stack_size: int = 4):
        super().__init__(env)
        self.stack_size = int(stack_size)
        self.deque = collections.deque(maxlen=self.stack_size)

        # the observation space is the raw one repeated stack_size times
        raw_space = env.observation_space
        self.observation_space = spaces.Box(
            low=np.tile(raw_space.low, self.stack_size),
            high=np.tile(raw_space.high, self.stack_size),
            dtype=raw_space.dtype,
        )

    def _stacked_obs(self):
        return np.array(self.deque).flatten()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(0, self.stack_size):
            self.deque.append(obs)
        return self._stacked_obs(), info

    def step(self, action):
        obs, reward, terminated, trunc, info = self.env.step(action)
        self.deque.append(obs)
        return self._stacked_obs(), reward, terminated, trunc, info


class PreviousAction(gym.Wrapper):
    """
    Appends the action taken on the previous step to the observation.

    The appended entries are zero right after a reset. The action is clipped
    to the action space first, because that is what the environment applies.
    """

    def __init__(self, env):
        super().__init__(env)
        raw_space = env.observation_space
        act_space = env.action_space
        self.observation_space = spaces.Box(
            low=np.concatenate([raw_space.low, act_space.low]),
            high=np.concatenate([raw_space.high, act_space.high]),
            dtype=raw_space.dtype,
        )

    def _with_action(self, obs, action):
        return np.concatenate([obs, action]).astype(self.observation_space.dtype)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._with_action(obs, np.zeros(self.action_space.shape)), info

    def step(self, action):
        obs, reward, terminated, trunc, info = self.env.step(action)
        applied = np.clip(action, self.action_space.low, self.action_space.high)
        return self._with_action(obs, applied), reward, terminated, trunc, info
