"""Scripted policy for automated data collection in PandaTabletop.

Task: open drawer -> pick cube -> place inside -> close drawer.

Design notes
------------
* Objects are rotationally-symmetric cubes, so grasp yaw is free; we
  simply preserve the current joint-7 yaw during pick to avoid unnecessary
  wrist twists.
* Drawer-handle top-down grasp has 180-deg symmetry; we pick the yaw
  closest to the current joint-7 value to avoid flips between phases.
* Transits preserve the current j6 exactly, and approach phases ramp yaw
  linearly together with EE motion so j6 never snaps mid-episode.
"""

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GRIP_OPEN = 1.0
GRIP_CLOSE = -1.0
SAFE_Z = 1.05  # height that clears all objects and furniture


# ---------------------------------------------------------------------------
# Position query helpers
# ---------------------------------------------------------------------------


def _drawer_handle_pos(env):
    sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, 'drawer_handle_site')
    mujoco.mj_forward(env.model, env.data)
    return env.data.site_xpos[sid].copy()


def _obj_pos(env, name):
    return env.data.xpos[env._obj_body_ids[name]].copy()


def _ee_pos(env):
    return env.osc.get_ee_pos()


def _drw_slide(env):
    adr = env.model.jnt_qposadr[env._drawer_joint_id]
    return env.data.qpos[adr]


def _drawer_slide_dir(env):
    """Drawer slide direction in world frame (positive = opening)."""
    drw_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, 'drawer_joint')
    drw_mat = env.data.xmat[env._drawer_body_id].reshape(3, 3)
    slide = drw_mat @ env.model.jnt_axis[drw_jnt]
    return slide / (np.linalg.norm(slide) + 1e-8)


# ---------------------------------------------------------------------------
# Orientation helpers
# ---------------------------------------------------------------------------


def orient_down_mat(yaw=0.0):
    """Top-down orientation matrix. z-axis down; yaw rotates about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [c, s, 0],
            [s, -c, 0],
            [0, 0, -1],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Gripper / home
# ---------------------------------------------------------------------------


def set_gripper(env, gripper, n_steps=8):
    """Hold current arm pose and ramp gripper gradually.

    Returns list of 8D joint actions: target_joint_pos(7) + gripper_01(1).
    """
    actions = []
    q_arm = env.osc.get_joint_pos()
    current_grip = env.data.ctrl[env.osc.gripper_act_id] / 255.0  # [0,1]
    current_cmd = current_grip * 2.0 - 1.0  # [-1,1]
    for i in range(n_steps):
        alpha = (i + 1) / n_steps
        g = current_cmd + alpha * (gripper - current_cmd)
        g01 = (g + 1.0) / 2.0
        env.osc.set_arm_ctrl(q_arm)
        env.osc.set_gripper(g01)
        for _ in range(env.steps_per_ctrl):
            mujoco.mj_step(env.model, env.data)
        env._step_count += 1
        if getattr(env, '_on_control_step', None):
            env._on_control_step()
        act = np.zeros(8, dtype=np.float32)
        act[:7] = q_arm
        act[7] = g01
        actions.append(act)
    return actions


def go_home(env):
    """Return arm to home configuration with gripper open."""
    home = env._home_qpos.copy()
    actions = []
    q_start = env.osc.get_joint_pos()
    n_steps = 30
    for i in range(n_steps):
        alpha = (i + 1) / n_steps
        q_interp = q_start + alpha * (home - q_start)
        env.osc.set_arm_ctrl(q_interp)
        env.osc.set_gripper(1.0)
        for _ in range(env.steps_per_ctrl):
            mujoco.mj_step(env.model, env.data)
        env._step_count += 1
        if getattr(env, '_on_control_step', None):
            env._on_control_step()
        act = np.zeros(8, dtype=np.float32)
        act[:7] = q_interp
        act[7] = 1.0
        actions.append(act)

    # Snap joints exactly to home and settle (match reset behavior)
    for i in range(7):
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i+1}')
        env.data.qpos[env.model.jnt_qposadr[jid]] = home[i]
        env.data.qvel[env.model.jnt_dofadr[jid]] = 0.0
    for fname in ['finger_joint1', 'finger_joint2']:
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, fname)
        env.data.qpos[env.model.jnt_qposadr[jid]] = 0.04
        env.data.qvel[env.model.jnt_dofadr[jid]] = 0.0
    env.data.ctrl[: len(env._home_ctrl)] = env._home_ctrl
    mujoco.mj_forward(env.model, env.data)
    for _ in range(200):
        mujoco.mj_step(env.model, env.data)

    return actions


# ---------------------------------------------------------------------------
# Yaw helpers
# ---------------------------------------------------------------------------


def _current_yaw(env):
    """Current matrix-yaw: value y such that current EE rotation ~= orient_down_mat(y)."""
    mat = env.osc.get_ee_mat()
    return float(np.arctan2(mat[0, 1], mat[0, 0]))


def _nearest_yaw(target_yaw, current_yaw, period):
    """Shift `target_yaw` by integer multiples of `period` to minimize |target - current|."""
    delta = target_yaw - current_yaw
    delta = (delta + period / 2.0) % period - period / 2.0
    return current_yaw + delta


def _grasp_yaw_cube(env):
    """Cubes have fixed identity orientation and 90°-symmetric faces.

    Pick the grasp yaw that is (a) an integer multiple of pi/2 (so the gripper
    closes across a flat face, not a diagonal), and (b) closest to the arm's
    current yaw (so there's no wrist flip between the drawer-open phase and
    the pick phase). Period is pi/2 because the gripper is 180° symmetric and
    the cube face is 90° symmetric — combined that's a pi/2 equivalence class.
    """
    return _nearest_yaw(0.0, _current_yaw(env), np.pi / 2)


def _handle_top_yaw(env, handle_pos):
    """Top-down drawer-handle grasp yaw, closest to current j6 (180 deg period)."""
    d = handle_pos[:2] - np.array([0.20, 0.0])
    raw_yaw = np.arctan2(d[1], d[0])
    return _nearest_yaw(raw_yaw, _current_yaw(env), np.pi)


# ---------------------------------------------------------------------------
# Motion primitives
# ---------------------------------------------------------------------------


def _goto_forced_yaw(env, target_pos, grip, final_yaw, n_steps=10, settle=2):
    """Move EE to `target_pos` commanding top-down orientation with given yaw.

    High ori_weight keeps IK from drifting in the null-space.
    """
    target_mat = orient_down_mat(final_yaw)
    return env.goto(
        target_pos,
        gripper_cmd=grip,
        n_steps=n_steps,
        settle_steps=settle,
        target_mat=target_mat,
        ori_weight=1.0,
    )


def _safe_approach_yaw_ramp(env, target, grip, final_yaw, safe_z=None):
    """Two-phase approach with yaw linearly ramped across lateral waypoints."""
    if safe_z is None:
        safe_z = SAFE_Z
    actions = []
    ee = _ee_pos(env)
    initial_yaw = _current_yaw(env)

    above = target.copy()
    above[2] = max(safe_z, ee[2])
    dist = np.linalg.norm(above - ee)
    n_wp = max(4, int(dist / 0.04))
    start = ee.copy()
    for i in range(n_wp):
        alpha = (i + 1) / n_wp
        wp = start + alpha * (above - start)
        yaw = initial_yaw + alpha * (final_yaw - initial_yaw)
        actions.extend(_goto_forced_yaw(env, wp, grip, yaw, n_steps=5, settle=1))

    if abs(_ee_pos(env)[2] - target[2]) > 0.02:
        actions.extend(_goto_forced_yaw(env, target, grip, final_yaw, n_steps=20, settle=5))
    return actions


def _safe_transit_preserve(env, grip=GRIP_OPEN):
    """Raise arm to SAFE_Z preserving the current j6 exactly (no drift)."""
    actions = []
    ee = _ee_pos(env)
    up = ee.copy()
    up[2] = SAFE_Z
    actions.extend(_goto_forced_yaw(env, up, grip, _current_yaw(env), n_steps=15, settle=3))
    return actions


# ---------------------------------------------------------------------------
# Drawer open
# ---------------------------------------------------------------------------


def open_drawer(env, target_slide=0.15, yaw_override=None):
    actions = []
    handle = _drawer_handle_pos(env)
    slide_dir = _drawer_slide_dir(env)
    grasp_yaw = yaw_override if yaw_override is not None else _handle_top_yaw(env, handle)

    actions.extend(_safe_approach_yaw_ramp(env, handle, GRIP_OPEN, grasp_yaw))
    actions.extend(set_gripper(env, GRIP_CLOSE, n_steps=15))

    # Pull to exactly target_slide (joint range is bounded); overshoot would
    # spring the drawer back after release.
    pull_target = handle + slide_dir * target_slide
    actions.extend(_goto_forced_yaw(env, pull_target, GRIP_CLOSE, grasp_yaw, n_steps=80, settle=5))

    for _ in range(10):
        if _drw_slide(env) >= target_slide - 0.005:
            break
        hn = _drawer_handle_pos(env)
        sd = _drawer_slide_dir(env)
        remaining = target_slide - _drw_slide(env)
        actions.extend(
            _goto_forced_yaw(env, hn + sd * max(remaining, 0.01), GRIP_CLOSE, grasp_yaw, n_steps=10, settle=2)
        )

    actions.extend(set_gripper(env, GRIP_OPEN, n_steps=25))

    sd = _drawer_slide_dir(env)
    retreat = _ee_pos(env).copy() + sd * 0.06
    actions.extend(_goto_forced_yaw(env, retreat, GRIP_OPEN, grasp_yaw, n_steps=10, settle=2))

    up = _ee_pos(env).copy()
    up[2] = SAFE_Z
    actions.extend(_goto_forced_yaw(env, up, GRIP_OPEN, grasp_yaw, n_steps=15, settle=3))

    # Retry if the drawer didn't open enough.
    if _drw_slide(env) < target_slide * 0.6:
        handle = _drawer_handle_pos(env)
        sd = _drawer_slide_dir(env)
        g_yaw = yaw_override if yaw_override is not None else _handle_top_yaw(env, handle)
        actions.extend(_safe_approach_yaw_ramp(env, handle, GRIP_OPEN, g_yaw))
        actions.extend(set_gripper(env, GRIP_CLOSE, n_steps=15))
        pull_t = _drawer_handle_pos(env) + sd * (target_slide - _drw_slide(env))
        actions.extend(_goto_forced_yaw(env, pull_t, GRIP_CLOSE, g_yaw, n_steps=80, settle=5))
        actions.extend(set_gripper(env, GRIP_OPEN, n_steps=25))
        ret = _ee_pos(env).copy() + sd * 0.06
        actions.extend(_goto_forced_yaw(env, ret, GRIP_OPEN, g_yaw, n_steps=10, settle=2))
        up2 = _ee_pos(env).copy()
        up2[2] = SAFE_Z
        actions.extend(_goto_forced_yaw(env, up2, GRIP_OPEN, g_yaw, n_steps=15, settle=3))

    return actions


# ---------------------------------------------------------------------------
# Pick
# ---------------------------------------------------------------------------


def _pick_attempt(env, obj_name):
    actions = []
    grasp_yaw = _grasp_yaw_cube(env)
    obj = _obj_pos(env, obj_name)

    ee = _ee_pos(env)
    cur_yaw = _current_yaw(env)
    if ee[2] < SAFE_Z - 0.05:
        up = ee.copy()
        up[2] = SAFE_Z
        actions.extend(_goto_forced_yaw(env, up, GRIP_OPEN, cur_yaw, n_steps=15, settle=2))

    # Lateral move toward above-object (yaw is already = current; ramp is no-op).
    ee = _ee_pos(env)
    above = obj.copy()
    above[2] = max(SAFE_Z, ee[2])
    dist = np.linalg.norm(above - ee)
    n_wp = max(3, int(dist / 0.04))
    start = ee.copy()
    for i in range(n_wp):
        alpha = (i + 1) / n_wp
        wp = start + alpha * (above - start)
        actions.extend(_goto_forced_yaw(env, wp, GRIP_OPEN, grasp_yaw, n_steps=5, settle=1))

    # Pregrasp at +10cm above cube.
    obj = _obj_pos(env, obj_name)
    pregrasp = obj.copy()
    pregrasp[2] += 0.10
    actions.extend(_goto_forced_yaw(env, pregrasp, GRIP_OPEN, grasp_yaw, n_steps=15, settle=3))

    # Grasp pose — lower straight down to cube center.
    obj = _obj_pos(env, obj_name)
    grasp = obj.copy()
    grasp[2] -= 0.001
    actions.extend(_goto_forced_yaw(env, grasp, GRIP_OPEN, grasp_yaw, n_steps=20, settle=5))

    # Close gripper.
    actions.extend(set_gripper(env, GRIP_CLOSE, n_steps=12))

    # Lift.
    lift = _ee_pos(env).copy()
    lift[2] += 0.15
    actions.extend(_goto_forced_yaw(env, lift, GRIP_CLOSE, grasp_yaw, n_steps=15, settle=3))
    return actions


def pick_object(env, obj_name, max_attempts=3):
    all_actions = []
    for attempt in range(max_attempts):
        all_actions.extend(_pick_attempt(env, obj_name))
        if env.data.xpos[env._obj_body_ids[obj_name]][2] > 0.80:
            return all_actions
        if attempt < max_attempts - 1:
            all_actions.extend(set_gripper(env, GRIP_OPEN, n_steps=6))
            retreat = _ee_pos(env).copy()
            retreat[2] = SAFE_Z
            all_actions.extend(_goto_forced_yaw(env, retreat, GRIP_OPEN, _current_yaw(env), n_steps=15, settle=2))
    return all_actions


# ---------------------------------------------------------------------------
# Place
# ---------------------------------------------------------------------------


def place_in_drawer(env, yaw_override=None):
    actions = []
    slide = _drw_slide(env)
    slide_dir = _drawer_slide_dir(env)

    place_yaw = yaw_override if yaw_override is not None else _current_yaw(env)

    frame_edge_y = 0.115 - slide
    front_inner_y = 0.08
    target_y = np.clip((frame_edge_y + front_inner_y) / 2.0 + 0.01, 0.0, 0.08)

    drw_pos = env.data.xpos[env._drawer_body_body_id].copy()
    drw_mat = env.data.xmat[env._drawer_body_body_id].reshape(3, 3)
    interior = drw_pos + drw_mat @ np.array([0.0, target_y, 0.05])

    # Rise to SAFE_Z with yaw ramp from current -> drawer_yaw.
    ee = _ee_pos(env)
    initial_yaw = _current_yaw(env)
    n_rise = 8
    for i in range(n_rise):
        alpha = (i + 1) / n_rise
        wp_z = ee[2] + alpha * (SAFE_Z - ee[2])
        yaw = initial_yaw + alpha * (place_yaw - initial_yaw)
        wp = np.array([ee[0], ee[1], wp_z])
        actions.extend(_goto_forced_yaw(env, wp, GRIP_CLOSE, yaw, n_steps=4, settle=1))

    # Lateral transit to above interior (hold drawer yaw).
    above = interior.copy()
    above[2] = SAFE_Z
    above += slide_dir * 0.04  # clear the frame_top
    d_to = np.linalg.norm(above - _ee_pos(env))
    n_wp = max(3, int(d_to / 0.04))
    start_a = _ee_pos(env).copy()
    for i in range(n_wp):
        alpha = (i + 1) / n_wp
        wp = start_a + alpha * (above - start_a)
        actions.extend(_goto_forced_yaw(env, wp, GRIP_CLOSE, place_yaw, n_steps=5, settle=1))

    # Lower into drawer.
    actions.extend(_goto_forced_yaw(env, interior, GRIP_CLOSE, place_yaw, n_steps=25, settle=5))

    # Release.
    actions.extend(set_gripper(env, GRIP_OPEN, n_steps=8))

    # Retreat.
    retreat = _ee_pos(env).copy()
    retreat[2] = SAFE_Z
    actions.extend(_goto_forced_yaw(env, retreat, GRIP_OPEN, place_yaw, n_steps=10, settle=2))
    return actions


# ---------------------------------------------------------------------------
# Close drawer
# ---------------------------------------------------------------------------


def close_drawer(env, yaw_override=None):
    actions = []
    for _ in range(3):
        slide = _drw_slide(env)
        if abs(slide) < 0.02:
            break
        handle = _drawer_handle_pos(env)
        slide_dir = _drawer_slide_dir(env)
        grasp_yaw = yaw_override if yaw_override is not None else _handle_top_yaw(env, handle)

        actions.extend(_safe_approach_yaw_ramp(env, handle, GRIP_OPEN, grasp_yaw))
        actions.extend(set_gripper(env, GRIP_CLOSE, n_steps=15))

        push_target = handle - slide_dir * (slide + 0.03)
        actions.extend(_goto_forced_yaw(env, push_target, GRIP_CLOSE, grasp_yaw, n_steps=60, settle=5))

        actions.extend(set_gripper(env, GRIP_OPEN, n_steps=6))
        retreat = _ee_pos(env).copy()
        retreat[2] = SAFE_Z
        actions.extend(_goto_forced_yaw(env, retreat, GRIP_OPEN, grasp_yaw, n_steps=10, settle=2))
    return actions


# ---------------------------------------------------------------------------
# Full task
# ---------------------------------------------------------------------------


def execute_task(env, obj_name, target='drawer'):
    """Drawer workflow: open -> pick -> place -> close.

    Cubes are rotationally symmetric, so j6 is held at the drawer-handle
    yaw throughout the episode (no unnecessary wrist twists).
    """
    del target  # only drawer is supported
    all_actions = []

    drawer_yaw = _handle_top_yaw(env, _drawer_handle_pos(env))

    all_actions.extend(open_drawer(env, yaw_override=drawer_yaw))
    all_actions.extend(_safe_transit_preserve(env, grip=GRIP_OPEN))

    all_actions.extend(pick_object(env, obj_name))

    # Re-open if the drawer got bumped closed while picking.
    if _drw_slide(env) < 0.08:
        all_actions.extend(_safe_transit_preserve(env, grip=GRIP_CLOSE))
        all_actions.extend(open_drawer(env, yaw_override=drawer_yaw))
        all_actions.extend(_safe_transit_preserve(env, grip=GRIP_CLOSE))

    all_actions.extend(place_in_drawer(env, yaw_override=drawer_yaw))
    all_actions.extend(_safe_transit_preserve(env, grip=GRIP_OPEN))
    all_actions.extend(close_drawer(env, yaw_override=drawer_yaw))

    return all_actions
