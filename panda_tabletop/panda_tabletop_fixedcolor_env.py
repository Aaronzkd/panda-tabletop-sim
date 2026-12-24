"""Fixed-color variant of PandaTabletopImageEnv.

Drawer: charcoal,  Table: warm beige.
Chosen via automated Molmo pointing tests across 20 seeds — 98.1% overall
accuracy (handle 100% closed / 85% open, cubes 100%, drawer_inside 100%).
Clearly distinguishable from all five block colors (red, blue, green,
yellow, purple) and from the metallic drawer handle.
"""

import numpy as np

from panda_tabletop.panda_tabletop_image_env import PandaTabletopImageEnv

# Charcoal — dark neutral, distinct from all block hues
DRAWER_COLOR = np.array([0.30, 0.28, 0.27, 1.0], dtype=np.float32)
# Warm beige — mid-tone, not too bright, easy to distinguish from drawer and blocks
TABLE_COLOR = np.array([0.62, 0.58, 0.50, 1.0], dtype=np.float32)


class PandaTabletopFixedColorEnv(PandaTabletopImageEnv):
    """PandaTabletopImageEnv with fixed drawer/table colors."""

    def _randomize_materials(self):
        """Override: set fixed colors instead of random ones."""
        self.model.mat_rgba[self._table_mat_id] = TABLE_COLOR
        self.model.mat_rgba[self._drawer_mat_id] = DRAWER_COLOR
