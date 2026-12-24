"""Panda Tabletop MuJoCo environment.

A tabletop manipulation environment with a Franka Panda robot.
Scene: table with drawer and 5 colored cubes.
Action: xyz(3) + rot6D(6) + gripper(1) = 10D
Controller: differential IK / OSC with position-mode actuators.
Cameras: agent_view (3rd person) + wrist_cam (on hand).
"""

import os

import mujoco
import numpy as np

from panda_tabletop._gym import gym
from panda_tabletop.osc_controller import OSCController

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'assets')
_SCENE_XML = os.path.join(_ASSETS_DIR, 'tabletop_scene.xml')

OBJECT_NAMES = ['red_cube', 'blue_cube', 'green_cube', 'yellow_cube', 'purple_cube']
OBJECT_LABELS = {
    'red_cube': 'red cube',
    'blue_cube': 'blue cube',
    'green_cube': 'green cube',
    'yellow_cube': 'yellow cube',
    'purple_cube': 'purple cube',
}

# Object spawn: compact circular zone near robot, well separated from furniture.
# Shifted slightly toward the robot so the opened drawer doesn't crowd objects.
SPAWN_CENTER = np.array([0.50, 0.0])
SPAWN_RADIUS = 0.17
# All cubes are identical size (half-edge 0.030 m -> 6 cm cube).
# Spawn slightly above rest so they settle under gravity without inter-penetration.
_TABLE_SURFACE_Z = 0.74
_CUBE_HALF_H = 0.030
_OBJECT_SPAWN_Z = {name: _TABLE_SURFACE_Z + _CUBE_HALF_H + 0.01 for name in OBJECT_NAMES}
TABLE_Z = 0.78

# Widen fingertip collision pads only along the face width (local x) so the
# gripper keeps more support during off-center cube grasps without altering
# visuals or making contacts artificially sticky.
_GRIPPER_PAD_BOX_HALF_X = (0.0105, 0.0040, 0.0040, 0.0040, 0.0040)


class PandaTabletopEnv(gym.Env):
    """Panda tabletop manipulation environment.

    Action space: 10D continuous
        [0:3] - delta xyz position (meters, clipped)
        [3:9] - target rot6D (6D rotation representation)
        [9]   - gripper command (0=closed, 1=open)
    """

    metadata = {'render.modes': ['rgb_array'], 'video.frames_per_second': 10}
    reward_range = (0.0, 1.0)

    def __init__(
        self, render_size=224, sim_hz=500, control_hz=10, max_delta_pos=0.02, randomize_objects=True, seed=None
    ):
        self.render_size = render_size
        self.sim_hz = sim_hz
        self.control_hz = control_hz
        self.steps_per_ctrl = sim_hz // control_hz
        self.max_delta_pos = max_delta_pos
        self.randomize_objects = randomize_objects

        # Load model (Panda meshes are downloaded separately, see README)
        from panda_tabletop.download_assets import missing_meshes

        if missing_meshes():
            raise FileNotFoundError(
                'Franka Panda meshes are missing. Run: python -m panda_tabletop.download_assets'
            )
        self.model = mujoco.MjModel.from_xml_path(_SCENE_XML)
        self.model.opt.timestep = 1.0 / sim_hz
        self.data = mujoco.MjData(self.model)

        # OSC
        self.osc = OSCController(self.model, self.data, kp_pos=10.0, kp_ori=5.0, kp_null=0.1, damping=1e-4, max_dq=0.5)

        # Renderer
        self._renderer = mujoco.Renderer(self.model, render_size, render_size)

        # Cache IDs
        self._grip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'grip_site')
        self._drawer_handle_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'drawer_handle_site')
        self._obj_joint_ids = {}
        self._obj_body_ids = {}
        self._obj_geom_ids = {}
        for name in OBJECT_NAMES:
            self._obj_joint_ids[name] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{name}_free')
            self._obj_body_ids[name] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            self._obj_geom_ids[name] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f'{name}_geom')
        self._cabinet_joint_id = None  # removed — kept as None for compat
        self._drawer_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'drawer_joint')
        self._drawer_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'drawer_frame')

        # Robot base position (for computing facing direction)
        self._robot_base_xy = np.array([0.20, 0.0])

        # Drawer arc randomization parameters
        # Reference: robot base (0.20, 0) → default drawer (1.00, 0), radius 0.80
        self._drawer_arc_radius = 0.80
        self._drawer_arc_angle_range = np.radians(45)  # ±45° from front
        self._drawer_arc_ref_angle = 0.0  # 0 = straight ahead from robot
        self._furniture_exclusion_r = 0.40  # buffer so objects never near furniture

        # Default furniture positions (updated each reset)
        self._furniture_positions = [
            (1.00, 0.0),  # drawer default (will be overwritten)
        ]

        # Single-furniture mode: drawer only
        self._active_furniture = 'drawer'

        # Action / observation spaces
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(10,), dtype=np.float32)
        # Observation: just flat state for base env
        # Image env will override this
        obs_dim = 3 + 9 + 1 + len(OBJECT_NAMES) * 7 + 1  # ee_pos + ee_rotmat + gripper + objects(pos+quat) + drawer
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self._home_qpos = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
        self._home_ctrl = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853, 255])

        self.latest_action = None

        # Task specification for reward
        self._task_obj = None  # e.g. 'red_cube'
        self._task_target = 'drawer'  # only drawer now

        # Cache drawer_body ID for computing interior position
        self._drawer_body_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'drawer_body')

        # Material IDs for visual randomization
        self._table_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, 'table_mat')
        self._drawer_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, 'drawer_mat')

        self._configure_gripper_edge_grasp_physics()

        # Optional callback invoked after each control step (for frame recording)
        self._on_control_step = None

    def set_active_furniture(self, target):
        """Set which furniture to show (call before reset).

        Args:
            target: 'drawer' (only drawer is supported).
        """
        assert target in ('drawer', None)
        self._active_furniture = 'drawer'

    def seed(self, seed=None):
        self._rng = np.random.RandomState(seed)
        return [seed]

    def _configure_gripper_edge_grasp_physics(self):
        """Slightly widen fingertip collision pads to better support edge grasps.

        The box-geom order matches the pad collision definitions in panda.xml:
        one main center pad followed by four smaller corner/lower pads.
        """
        for body_name in ('left_finger', 'right_finger'):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            geom_ids = []
            geom_adr = self.model.body_geomadr[body_id]
            geom_num = self.model.body_geomnum[body_id]
            for geom_id in range(geom_adr, geom_adr + geom_num):
                is_collision = self.model.geom_contype[geom_id] != 0 or self.model.geom_conaffinity[geom_id] != 0
                if is_collision and self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                    geom_ids.append(geom_id)

            if len(geom_ids) != len(_GRIPPER_PAD_BOX_HALF_X):
                raise RuntimeError(f'Unexpected fingertip pad layout for {body_name}: found {len(geom_ids)} box geoms')

            for geom_id, half_x in zip(geom_ids, _GRIPPER_PAD_BOX_HALF_X):
                self.model.geom_size[geom_id][0] = half_x

    def _reset_robot(self):
        """Reset robot to home position."""
        for i in range(7):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i+1}')
            self.data.qpos[self.model.jnt_qposadr[jid]] = self._home_qpos[i]
            # Zero velocity
            self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
        # Open gripper
        for fname in ['finger_joint1', 'finger_joint2']:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, fname)
            self.data.qpos[self.model.jnt_qposadr[jid]] = 0.04
            self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
        self.data.ctrl[: len(self._home_ctrl)] = self._home_ctrl

    # Object hues to avoid (in HSV hue 0-1): red≈0, blue≈0.6, green≈0.33, yellow≈0.15, purple≈0.78
    _OBJECT_HUE_RANGES = [
        (0.0, 0.05),
        (0.95, 1.0),  # red
        (0.55, 0.7),  # blue
        (0.28, 0.42),  # green
        (0.10, 0.20),  # yellow
        (0.73, 0.85),
    ]  # purple

    def _random_furniture_color(self):
        """Sample a random RGB color that avoids object hues.

        Samples HSV with restricted saturation/value for natural furniture look,
        rejecting hues too close to any object color.
        """
        for _ in range(100):
            h = self._rng.uniform(0, 1)
            # Reject if hue falls in any object hue range
            if any(lo <= h <= hi for lo, hi in self._OBJECT_HUE_RANGES):
                continue
            s = self._rng.uniform(0.15, 0.7)  # moderate saturation (not neon)
            v = self._rng.uniform(0.25, 0.75)  # moderate brightness
            # HSV to RGB
            import colorsys

            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            return np.array([r, g, b, 1.0], dtype=np.float32)
        # Fallback: neutral brown
        return np.array([0.45, 0.35, 0.25, 1.0], dtype=np.float32)

    def _randomize_materials(self):
        """Randomize table and drawer colors independently."""
        self.model.mat_rgba[self._table_mat_id] = self._random_furniture_color()
        self.model.mat_rgba[self._drawer_mat_id] = self._random_furniture_color()

    def _randomize_furniture(self):
        """Place drawer on a circular arc (±45°) around the robot base.

        First level: sample an angle on the arc and place drawer there.
        Second level: small position/orientation perturbation on top.
        The drawer always faces toward the robot so the handle is graspable.
        """
        # Randomize table & drawer appearance before placing furniture
        self._randomize_materials()
        R = self._drawer_arc_radius
        # Sample arc angle: uniform in [-45°, +45°] from reference
        arc_angle = self._drawer_arc_ref_angle + self._rng.uniform(
            -self._drawer_arc_angle_range, self._drawer_arc_angle_range
        )
        # Position on arc (relative to robot base)
        bx = self._robot_base_xy[0] + R * np.cos(arc_angle)
        by = self._robot_base_xy[1] + R * np.sin(arc_angle)

        # Small random perturbation on top
        x = bx + self._rng.uniform(-0.03, 0.03)
        y = by + self._rng.uniform(-0.03, 0.03)

        # Clamp to table bounds (table x∈[-0.30, 1.50], y∈[-0.70, 0.70])
        # Leave 0.15 margin for the drawer body extent after rotation
        x = np.clip(x, -0.10, 1.30)
        y = np.clip(y, -0.55, 0.55)

        # Orient drawer to face robot
        dx = self._robot_base_xy[0] - x
        dy = self._robot_base_xy[1] - y
        base_angle = np.arctan2(dy, dx) - np.pi / 2
        angle = base_angle + self._rng.uniform(-np.radians(5), np.radians(5))

        self.model.body_pos[self._drawer_body_id][:2] = [x, y]
        self.model.body_quat[self._drawer_body_id] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        self._furniture_positions = [(x, y)]

    def _randomize_object_positions(self):
        """Place objects randomly within a compact circular zone, ensuring no overlap.

        Uses a full-retry approach: if any object can't be placed after many
        attempts, the entire set is re-randomized from scratch.
        """
        min_dist = 0.10  # minimum center-to-center distance between objects

        for _global_retry in range(200):
            positions = []
            success = True
            for name in OBJECT_NAMES:
                placed = False
                for attempt in range(200):
                    # Sample uniformly within circular spawn zone
                    ang = self._rng.uniform(0, 2 * np.pi)
                    r = np.sqrt(self._rng.uniform(0, 1)) * SPAWN_RADIUS
                    x = SPAWN_CENTER[0] + r * np.cos(ang)
                    y = SPAWN_CENTER[1] + r * np.sin(ang)
                    ok = True
                    # Check distance to already-placed objects
                    for px, py in positions:
                        if np.sqrt((x - px) ** 2 + (y - py) ** 2) < min_dist:
                            ok = False
                            break
                    # Check not too close to robot base (0.20, 0)
                    if ok and np.sqrt((x - 0.20) ** 2 + y**2) < 0.28:
                        ok = False
                    # Check not overlapping with furniture (dynamic positions)
                    if ok:
                        for fx, fy in self._furniture_positions:
                            if np.sqrt((x - fx) ** 2 + (y - fy) ** 2) < self._furniture_exclusion_r:
                                ok = False
                                break
                    if ok:
                        positions.append((x, y))
                        placed = True
                        break
                if not placed:
                    success = False
                    break
            if success:
                break

        # Apply positions to qpos with per-object spawn heights.
        # Orientation is fixed (identity quaternion) — cubes are axis-aligned and
        # stay that way across every episode to simplify scripted grasping.
        for i, name in enumerate(OBJECT_NAMES):
            jid = self._obj_joint_ids[name]
            qpos_adr = self.model.jnt_qposadr[jid]
            x, y = positions[i]
            z = _OBJECT_SPAWN_Z.get(name, TABLE_Z)
            self.data.qpos[qpos_adr : qpos_adr + 3] = [x, y, z]
            self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            dof_adr = self.model.jnt_dofadr[jid]
            self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    def _reset_furniture(self):
        """Close drawer."""
        drw_adr = self.model.jnt_qposadr[self._drawer_joint_id]
        self.data.qpos[drw_adr] = 0.0
        self.data.qvel[self.model.jnt_dofadr[self._drawer_joint_id]] = 0.0

    def _settle_objects(self):
        """Run physics settling with aggressive velocity damping to prevent launches."""
        mujoco.mj_forward(self.model, self.data)
        # More phases with stronger damping for robust settling
        for phase in range(6):
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)
            # Aggressively damp object velocities
            for name in OBJECT_NAMES:
                jid = self._obj_joint_ids[name]
                dof_adr = self.model.jnt_dofadr[jid]
                self.data.qvel[dof_adr : dof_adr + 6] *= 0.005

    def _all_objects_on_table(self):
        """Check all objects are on the table surface and not touching arm."""
        # Check z range
        for name in OBJECT_NAMES:
            z = self.data.xpos[self._obj_body_ids[name]][2]
            if z < 0.74 or z > 0.90:
                return False
        # Check no object-arm contacts (objects can slide onto arm during settling)
        mujoco.mj_forward(self.model, self.data)
        arm_body_names = {
            'link0',
            'link1',
            'link2',
            'link3',
            'link4',
            'link5',
            'link6',
            'link7',
            'hand',
            'left_finger',
            'right_finger',
        }
        obj_body_ids = set(self._obj_body_ids.values())
        arm_body_ids = set()
        for bn in arm_body_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            if bid >= 0:
                arm_body_ids.add(bid)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if (b1 in arm_body_ids and b2 in obj_body_ids) or (b2 in arm_body_ids and b1 in obj_body_ids):
                return False
        return True

    def reset(self, reset_to_state=None):
        mujoco.mj_resetData(self.model, self.data)
        self._reset_robot()
        self._reset_furniture()

        if reset_to_state is not None:
            self.data.qpos[:] = reset_to_state['qpos']
            self.data.qvel[:] = reset_to_state['qvel']
            self.data.ctrl[:] = reset_to_state['ctrl']
            if 'furniture_body_pos' in reset_to_state:
                self.model.body_pos[self._drawer_body_id] = reset_to_state['furniture_body_pos'][0]
                self.model.body_quat[self._drawer_body_id] = reset_to_state['furniture_body_quat'][0]
        elif self.randomize_objects:
            self._randomize_furniture()
            # Retry randomization if settling launches any objects
            for _reset_retry in range(10):
                self._randomize_object_positions()
                self._settle_objects()
                # Coast: run physics to reveal unstable contacts
                # 300 steps (0.6s) with periodic gentle damping
                for coast_step in range(300):
                    mujoco.mj_step(self.model, self.data)
                    if coast_step % 100 == 99:
                        # Gentle damping to prevent slow-building instabilities
                        for name in OBJECT_NAMES:
                            jid = self._obj_joint_ids[name]
                            dof_adr = self.model.jnt_dofadr[jid]
                            vel = self.data.qvel[dof_adr : dof_adr + 6]
                            vel *= 0.5
                if self._all_objects_on_table():
                    break
            # Re-close furniture in case settling bumped them open
            self._reset_furniture()
            mujoco.mj_forward(self.model, self.data)

        # Settle (for reset_to_state path, objects were already settled)
        if reset_to_state is not None:
            mujoco.mj_forward(self.model, self.data)
            for _ in range(200):
                mujoco.mj_step(self.model, self.data)

        self._step_count = 0
        self.latest_action = None
        # Initialize IK warm-start with home config for smooth first motion
        self.osc._last_ik_solution = self.osc.get_joint_pos().copy()
        return self._get_obs()

    def _get_obs(self):
        """Get flat state observation."""
        ee_pos = self.osc.get_ee_pos()
        ee_mat = self.osc.get_ee_mat().flatten()
        gripper_open = self._get_gripper_state()

        obj_states = []
        for name in OBJECT_NAMES:
            bid = self._obj_body_ids[name]
            pos = self.data.xpos[bid].copy()
            quat = self.data.xquat[bid].copy()
            obj_states.extend(pos.tolist() + quat.tolist())

        drw_adr = self.model.jnt_qposadr[self._drawer_joint_id]

        obs = np.concatenate([ee_pos, ee_mat, [gripper_open], obj_states, [self.data.qpos[drw_adr]]]).astype(np.float32)
        return obs

    def _get_gripper_state(self):
        """Return gripper openness in [0, 1]."""
        fj1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'finger_joint1')
        return self.data.qpos[self.model.jnt_qposadr[fj1]] / 0.04

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        self.latest_action = action.copy()

        if len(action) == 8:
            return self._step_joint(action)

        # Parse action
        delta_pos = action[:3] * self.max_delta_pos  # scale to meters
        target_rot6d = action[3:9]
        gripper_cmd = (action[9] + 1.0) / 2.0  # map [-1,1] -> [0,1]

        # Current EE state
        ee_pos = self.osc.get_ee_pos()
        target_pos = ee_pos + delta_pos

        # Clip target to workspace bounds (bigger table)
        target_pos = np.clip(
            target_pos,
            [0.10, -0.65, 0.74],  # min bounds
            [1.05, 0.65, 1.3],
        )  # max bounds

        # Check if rot6d is valid (non-zero), otherwise maintain current
        if np.linalg.norm(target_rot6d) < 0.01:
            target_rot6d = None

        # Compute target joint positions via differential IK (good for small deltas)
        q_target = self.osc.compute(target_pos, target_rot6d)
        self.osc.set_arm_ctrl(q_target)
        self.osc.set_gripper(gripper_cmd)
        for _ in range(self.steps_per_ctrl):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        if self._on_control_step:
            self._on_control_step()
        obs = self._get_obs()
        reward = self._compute_reward()
        done = False
        info = self._get_info()
        return obs, reward, done, info

    def goto(self, target_pos, gripper_cmd=1.0, n_steps=20, settle_steps=5, target_mat=None, ori_weight=0.0):
        """Move EE to absolute position via joint-space planning.

        Solves IK once for the final target, then interpolates joints.
        Returns list of 8D joint-space actions that were executed.

        Args:
            target_pos: (3,) absolute EE target position
            gripper_cmd: gripper command in [-1,1] (1=open, -1=closed)
            n_steps: number of interpolation steps
            settle_steps: extra steps to let physics settle at target
            target_mat: (3,3) desired orientation matrix, or None for position-only
            ori_weight: weight for orientation cost in IK

        Returns:
            List of 8D actions: target_joint_pos(7) + gripper_01(1).
        """
        target_pos = np.clip(
            target_pos,
            [0.10, -0.65, 0.74],
            [1.05, 0.65, 1.3],
        )
        gripper_01 = (gripper_cmd + 1.0) / 2.0

        q_start = self.osc.get_joint_pos()
        # Warm-start IK with previous solution for smooth continuous trajectories
        q_warm = self.osc._last_ik_solution
        q_goal = self.osc.solve_ik(
            target_pos,
            target_mat=target_mat,
            q_init=q_warm,
            ori_weight=ori_weight,
            maxiter=200,
        )

        actions = []
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            q_interp = q_start + alpha * (q_goal - q_start)
            self.osc.set_arm_ctrl(q_interp)
            self.osc.set_gripper(gripper_01)
            for _ in range(self.steps_per_ctrl):
                mujoco.mj_step(self.model, self.data)
            self._step_count += 1
            if self._on_control_step:
                self._on_control_step()

            act = np.zeros(8, dtype=np.float32)
            act[:7] = q_interp
            act[7] = gripper_01
            actions.append(act)

        # Settle at target
        for _ in range(settle_steps):
            self.osc.set_arm_ctrl(q_goal)
            self.osc.set_gripper(gripper_01)
            for _ in range(self.steps_per_ctrl):
                mujoco.mj_step(self.model, self.data)
            self._step_count += 1
            if self._on_control_step:
                self._on_control_step()
            act = np.zeros(8, dtype=np.float32)
            act[:7] = q_goal
            act[7] = gripper_01
            actions.append(act)

        return actions

    def _step_joint(self, action):
        """Step env with 8D joint-space action: target_joint_pos(7) + gripper_cmd(1).

        gripper_cmd: 0=closed, 1=open (already in [0,1]).
        """
        q_target = action[:7]
        gripper_cmd = np.clip(action[7], 0.0, 1.0)

        # Clip joint targets to limits
        q_target = np.clip(q_target, self.osc.q_min, self.osc.q_max)

        self.osc.set_arm_ctrl(q_target)
        self.osc.set_gripper(gripper_cmd)
        for _ in range(self.steps_per_ctrl):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        if self._on_control_step:
            self._on_control_step()
        obs = self._get_obs()
        reward = self._compute_reward()
        done = False
        info = self._get_info()
        return obs, reward, done, info

    def set_task(self, obj_name: str, target: str):
        """Set the current manipulation task for reward computation.

        Args:
            obj_name: one of OBJECT_NAMES, e.g. 'red_cube'
            target: 'drawer'
        """
        assert obj_name in OBJECT_NAMES, f'Unknown object: {obj_name}'
        assert target == 'drawer', f'Unknown target: {target}'
        self._task_obj = obj_name
        self._task_target = target

    def _obj_in_drawer(self, obj_name: str) -> bool:
        """Check if object center is inside the drawer body interior (local frame)."""
        obj_pos_world = self.data.xpos[self._obj_body_ids[obj_name]].copy()
        drw_pos = self.data.xpos[self._drawer_body_body_id].copy()
        drw_mat = self.data.xmat[self._drawer_body_body_id].reshape(3, 3)
        # Transform object position to drawer_body local frame
        local = drw_mat.T @ (obj_pos_world - drw_pos)
        # Drawer interior: x ∈ [-0.08, 0.08], y ∈ [-0.10, 0.10], z ∈ [0.01, 0.12]
        return abs(local[0]) < 0.08 and abs(local[1]) < 0.10 and 0.01 < local[2] < 0.12

    def _drawer_is_closed(self) -> bool:
        """Drawer slide < 2cm."""
        drw_adr = self.model.jnt_qposadr[self._drawer_joint_id]
        return abs(self.data.qpos[drw_adr]) < 0.02

    def _compute_reward(self):
        """Binary reward: 1.0 iff target object is inside drawer AND drawer is closed."""
        if self._task_obj is None or self._task_target is None:
            return 0.0

        obj_inside = self._obj_in_drawer(self._task_obj)
        closed = self._drawer_is_closed()

        return 1.0 if (obj_inside and closed) else 0.0

    def _get_info(self):
        ee_pos = self.osc.get_ee_pos()
        ee_rot6d = self.osc.get_ee_rot6d()
        gripper = self._get_gripper_state()

        obj_positions = {}
        for name in OBJECT_NAMES:
            bid = self._obj_body_ids[name]
            obj_positions[name] = self.data.xpos[bid].copy()

        drw_adr = self.model.jnt_qposadr[self._drawer_joint_id]

        obj_in_drawer = False
        if self._task_obj is not None:
            obj_in_drawer = self._obj_in_drawer(self._task_obj)

        drawer_handle_pos = self.data.site_xpos[self._drawer_handle_site_id].copy()
        drawer_body_pos = self.data.xpos[self._drawer_body_body_id].copy()

        return {
            'ee_pos': ee_pos,
            'ee_rot6d': ee_rot6d,
            'gripper_open': gripper,
            'obj_positions': obj_positions,
            'drawer_position': self.data.qpos[drw_adr],
            'drawer_handle_pos': drawer_handle_pos,
            'drawer_body_pos': drawer_body_pos,
            'obj_in_drawer': obj_in_drawer,
            'step': self._step_count,
            'task_obj': self._task_obj,
            'task_target': self._task_target,
            'task_success': self._compute_reward() == 1.0,
        }

    def render(self, mode='rgb_array', camera='agent_view'):
        if mode != 'rgb_array':
            raise ValueError(f'Unsupported render mode: {mode}')
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def render_cameras(self):
        """Render both agent_view and wrist_cam, return dict of images."""
        mujoco.mj_forward(self.model, self.data)
        images = {}
        for cam_name in ['agent_view', 'wrist_cam']:
            self._renderer.update_scene(self.data, camera=cam_name)
            images[cam_name] = self._renderer.render().copy()
        return images

    def get_state(self):
        return {
            'qpos': self.data.qpos.copy(),
            'qvel': self.data.qvel.copy(),
            'ctrl': self.data.ctrl.copy(),
            # Drawer placement lives in the model (not qpos), so it is saved too.
            'furniture_body_pos': [self.model.body_pos[self._drawer_body_id].copy()],
            'furniture_body_quat': [self.model.body_quat[self._drawer_body_id].copy()],
        }

    def close(self):
        pass
