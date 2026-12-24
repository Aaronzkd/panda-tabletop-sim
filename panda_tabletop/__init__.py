"""Panda tabletop MuJoCo environment: open drawer -> pick cube -> place -> close drawer."""

import os
import sys

# MuJoCo picks its offscreen GL backend when it is first imported. Headless
# Linux needs EGL; macOS / Windows use their native backend. Respect any value
# the user already set.
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from panda_tabletop.osc_controller import OSCController  # noqa: E402
from panda_tabletop.panda_tabletop_env import OBJECT_LABELS, OBJECT_NAMES, PandaTabletopEnv  # noqa: E402
from panda_tabletop.panda_tabletop_fixedcolor_env import PandaTabletopFixedColorEnv  # noqa: E402
from panda_tabletop.panda_tabletop_image_env import PandaTabletopImageEnv  # noqa: E402
from panda_tabletop.scripted_policy import execute_task  # noqa: E402

__all__ = [
    'PandaTabletopEnv',
    'PandaTabletopImageEnv',
    'PandaTabletopFixedColorEnv',
    'OSCController',
    'OBJECT_NAMES',
    'OBJECT_LABELS',
    'execute_task',
]
