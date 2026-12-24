"""Smoke test: the env loads, renders, and the scripted expert solves the task.

If the last test fails with "simulation is unstable" warnings, check the
installed MuJoCo version against the one pinned in pyproject.toml.
"""

import numpy as np

from panda_tabletop import PandaTabletopFixedColorEnv, PandaTabletopImageEnv, execute_task


def test_obs_and_step():
    env = PandaTabletopImageEnv(render_size=96, seed=0)
    obs = env.reset()
    assert obs['agent_view'].shape == (3, 96, 96)
    assert obs['wrist_cam'].shape == (3, 96, 96)
    assert obs['joint_pos'].shape == (7,)
    assert obs['gripper'].shape == (1,)
    assert obs['agent_view'].max() > 0  # not a black frame

    action = np.zeros(10, dtype=np.float32)
    action[9] = 1.0  # keep gripper open; zero rot6d = hold orientation
    obs, reward, done, info = env.step(action)
    assert reward == 0.0 and not done
    assert np.all(np.isfinite(env.data.qpos))


def test_state_roundtrip():
    env = PandaTabletopImageEnv(render_size=96, seed=1)
    env.reset()
    state = env.get_state()
    drawer_xy = env.model.body_pos[env._drawer_body_id][:2].copy()
    env.seed(2)
    env.reset()
    env.reset(reset_to_state=state)
    assert np.allclose(env.model.body_pos[env._drawer_body_id][:2], drawer_xy)


def test_scripted_expert_solves_task():
    env = PandaTabletopFixedColorEnv(render_size=96)
    successes = 0
    for seed in range(4):
        env.seed(seed)
        env.reset()
        env.set_task('red_cube', 'drawer')
        execute_task(env, 'red_cube', 'drawer')
        successes += env._compute_reward() == 1.0
    assert successes >= 2, f"scripted expert only solved {successes}/4 episodes"
