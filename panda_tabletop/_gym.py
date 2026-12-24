"""Use gymnasium if installed, otherwise fall back to the legacy gym package.

Only ``gym.Env`` and ``gym.spaces`` are used, so either works.
"""

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces

__all__ = ['gym', 'spaces']
