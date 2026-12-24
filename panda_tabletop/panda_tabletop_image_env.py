"""Image observation wrapper for PandaTabletopEnv.

Provides:
- 'agent_view': (3, H, W) float32 [0,1] — 3rd person view
- 'wrist_cam':  (3, H, W) float32 [0,1] — wrist camera view
- 'joint_pos':  (7,)  float32 — arm joint positions (radians)
- 'gripper':    (1,)  float32 — gripper openness [0,1]
"""

import numpy as np
from panda_tabletop._gym import spaces
from panda_tabletop.panda_tabletop_env import PandaTabletopEnv


class PandaTabletopImageEnv(PandaTabletopEnv):
    metadata = {'render.modes': ['rgb_array'], 'video.frames_per_second': 10}

    def __init__(self, render_size=224, **kwargs):
        super().__init__(render_size=render_size, **kwargs)
        self.observation_space = spaces.Dict(
            {
                'agent_view': spaces.Box(
                    low=0,
                    high=1,
                    shape=(3, render_size, render_size),
                    dtype=np.float32,
                ),
                'wrist_cam': spaces.Box(
                    low=0,
                    high=1,
                    shape=(3, render_size, render_size),
                    dtype=np.float32,
                ),
                'joint_pos': spaces.Box(
                    low=-2 * np.pi,
                    high=2 * np.pi,
                    shape=(7,),
                    dtype=np.float32,
                ),
                'gripper': spaces.Box(
                    low=0,
                    high=1,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.render_cache = None

    def _get_obs(self):
        images = self.render_cameras()
        agent_img = np.moveaxis(images['agent_view'].astype(np.float32) / 255, -1, 0)
        wrist_img = np.moveaxis(images['wrist_cam'].astype(np.float32) / 255, -1, 0)

        joint_pos = self.osc.get_joint_pos().astype(np.float32)
        gripper = np.array([self._get_gripper_state()], dtype=np.float32)

        obs = {
            'agent_view': agent_img,
            'wrist_cam': wrist_img,
            'joint_pos': joint_pos,
            'gripper': gripper,
        }
        self.render_cache = images['agent_view']
        return obs

    def render(self, mode='rgb_array', camera='agent_view'):
        if self.render_cache is not None and camera == 'agent_view':
            return self.render_cache
        return super().render(mode=mode, camera=camera)
