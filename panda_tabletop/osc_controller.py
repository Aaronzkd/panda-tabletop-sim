"""Operational Space Controller (OSC) for Panda robot in MuJoCo.

Uses optimization-based IK for robust tracking with position-mode actuators.
Falls back to differential IK for small corrections.
"""

import mujoco
import numpy as np
from scipy.optimize import minimize


def rot6d_to_mat(rot6d):
    """Convert 6D rotation representation to 3x3 rotation matrix."""
    a1 = rot6d[:3]
    a2 = rot6d[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def mat_to_rot6d(mat):
    """Convert 3x3 rotation matrix to 6D rotation representation."""
    return mat[:, :2].T.flatten()


def orientation_error(desired_mat, current_mat):
    """Compute orientation error in axis-angle form."""
    R_err = desired_mat @ current_mat.T
    trace = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(trace)
    if abs(angle) < 1e-6:
        return np.zeros(3)
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]
    )
    axis = axis / (2.0 * np.sin(angle) + 1e-8)
    return axis * angle


class OSCController:
    """Operational Space Controller using differential IK + position servos."""

    def __init__(
        self,
        model,
        data,
        ee_site_name='grip_site',
        joint_names=None,
        actuator_names=None,
        kp_pos=10.0,
        kp_ori=5.0,
        kp_null=0.5,
        damping=1e-4,
        max_dq=0.5,
    ):
        self.model = model
        self.data = data
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)

        if joint_names is None:
            joint_names = [f'joint{i}' for i in range(1, 8)]
        if actuator_names is None:
            actuator_names = [f'actuator{i}' for i in range(1, 8)]

        self.joint_ids = []
        self.qpos_addrs = []
        self.dof_ids = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.joint_ids.append(jid)
            self.qpos_addrs.append(model.jnt_qposadr[jid])
            self.dof_ids.append(model.jnt_dofadr[jid])

        self.actuator_ids = []
        for name in actuator_names:
            self.actuator_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

        self.n_joints = len(self.joint_ids)
        self.dof_ids = np.array(self.dof_ids)
        self.qpos_addrs = np.array(self.qpos_addrs)

        self.kp_pos = kp_pos
        self.kp_ori = kp_ori
        self.kp_null = kp_null
        self.damping = damping
        self.max_dq = max_dq

        self.q_home = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
        self.q_min = np.array([model.jnt_range[jid, 0] for jid in self.joint_ids])
        self.q_max = np.array([model.jnt_range[jid, 1] for jid in self.joint_ids])

        self.gripper_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'actuator8')

        # Warm-start: stores last IK solution for continuous trajectory tracking
        self._last_ik_solution = None

    def get_ee_pos(self):
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_ee_mat(self):
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def get_ee_rot6d(self):
        return mat_to_rot6d(self.get_ee_mat())

    def get_joint_pos(self):
        return self.data.qpos[self.qpos_addrs].copy()

    def get_jacobian(self):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        return jacp[:, self.dof_ids], jacr[:, self.dof_ids]

    def compute(self, target_pos, target_rot6d=None, target_mat=None):
        """Compute joint position targets via differential IK."""
        ee_pos = self.get_ee_pos()
        ee_mat = self.get_ee_mat()
        q = self.get_joint_pos()

        pos_err = target_pos - ee_pos

        if target_mat is not None:
            desired_mat = target_mat
        elif target_rot6d is not None:
            desired_mat = rot6d_to_mat(target_rot6d)
        else:
            desired_mat = ee_mat
        ori_err = orientation_error(desired_mat, ee_mat)

        dx = np.concatenate([self.kp_pos * pos_err, self.kp_ori * ori_err])

        J_pos, J_ori = self.get_jacobian()
        J = np.vstack([J_pos, J_ori])

        JJT = J @ J.T + self.damping * np.eye(6)
        dq = J.T @ np.linalg.solve(JJT, dx)

        J_pinv = J.T @ np.linalg.inv(JJT)
        N = np.eye(self.n_joints) - J_pinv @ J
        dq += N @ (self.kp_null * (self.q_home - q))

        dq_norm = np.linalg.norm(dq)
        if dq_norm > self.max_dq:
            dq = dq / dq_norm * self.max_dq

        q_target = np.clip(q + dq, self.q_min, self.q_max)
        return q_target

    def solve_ik(self, target_pos, target_mat=None, q_init=None, reg=0.001, ori_weight=0.0, maxiter=300):
        """Solve IK using scipy optimization with warm-starting.

        When q_init (warm-start) is provided, uses it as the primary seed with
        only a few backup restarts — this gives continuous IK solutions along
        trajectories. Without warm-start, does a broader multi-start search.

        Args:
            target_pos: (3,) desired EE position.
            target_mat: (3,3) desired EE rotation matrix. Only used if ori_weight > 0.
            q_init: warm-start joint config (e.g., previous IK solution).
            reg: joint regularization weight (toward home config).
            ori_weight: weight for orientation error term.
            maxiter: max optimizer iterations.
        """
        q_home = self.q_home
        q_current = self.get_joint_pos()

        # Use a temporary data copy to avoid modifying the live simulation
        data_tmp = mujoco.MjData(self.model)
        bounds = list(zip(self.q_min + 0.05, self.q_max - 0.05))

        def make_cost(ow):
            def cost(q_flat):
                for i, addr in enumerate(self.qpos_addrs):
                    data_tmp.qpos[addr] = q_flat[i]
                mujoco.mj_forward(self.model, data_tmp)
                ee = data_tmp.site_xpos[self.ee_site_id].copy()
                pos_err = np.sum((ee - target_pos) ** 2)
                joint_reg = reg * np.sum((q_flat - q_home) ** 2)
                c = pos_err + joint_reg
                if ow > 0 and target_mat is not None:
                    ee_mat = data_tmp.site_xmat[self.ee_site_id].reshape(3, 3)
                    # Penalize z-axis deviation (controls approach direction)
                    # and y-axis deviation (controls gripper opening direction / yaw)
                    z_err = np.sum((ee_mat[:, 2] - target_mat[:, 2]) ** 2)
                    y_err = np.sum((ee_mat[:, 1] - target_mat[:, 1]) ** 2)
                    c += ow * z_err + 0.3 * ow * y_err
                return c

            return cost

        # Build initial guesses: warm-start first, then current, home, random
        has_warm = q_init is not None
        inits = []
        if has_warm:
            inits.append(q_init)
        inits.append(q_current)
        if not has_warm:
            inits.append(q_home)
        # Only add random restarts if we don't have a good warm-start
        n_random = 3 if has_warm else 12
        rng = np.random.RandomState(42)
        for _ in range(n_random):
            inits.append(rng.uniform(self.q_min + 0.1, self.q_max - 0.1))

        # Phase 1: position-only IK
        cost_pos = make_cost(0.0)
        best_q = None
        best_cost = np.inf
        for q0 in inits:
            result = minimize(
                cost_pos, q0, method='L-BFGS-B', bounds=bounds, options={'maxiter': maxiter, 'ftol': 1e-12}
            )
            if result.fun < best_cost:
                best_cost = result.fun
                best_q = result.x.copy()
            # Early exit if warm-start gives excellent result
            if has_warm and best_cost < 1e-8:
                break

        # Phase 2: refine with orientation starting from best position solution
        if ori_weight > 0 and target_mat is not None:
            cost_full = make_cost(ori_weight)
            result = minimize(
                cost_full, best_q, method='L-BFGS-B', bounds=bounds, options={'maxiter': maxiter, 'ftol': 1e-12}
            )
            best_q = result.x

        # Store for next warm-start
        self._last_ik_solution = best_q.copy()
        return best_q

    def set_arm_ctrl(self, q_target):
        for i, act_id in enumerate(self.actuator_ids):
            self.data.ctrl[act_id] = q_target[i]

    def set_gripper(self, gripper_cmd):
        """gripper_cmd: 0=closed, 1=fully open."""
        self.data.ctrl[self.gripper_act_id] = np.clip(gripper_cmd, 0, 1) * 255.0
