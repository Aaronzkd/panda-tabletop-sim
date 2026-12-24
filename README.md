# panda-tabletop-sim

A Franka Panda tabletop manipulation environment in MuJoCo, extracted from the
Atomic Policy codebase as a small standalone package.

**Task:** open the drawer, pick the requested colored cube off the table, place
it inside the drawer, then close the drawer.

![Third-person and wrist camera views at the start and middle of an episode](docs/preview.png)

*Left: `agent_view`. Right: `wrist_cam`. Top: after reset. Bottom: placing the cube.*

## Install

Requires Python 3.9 – 3.11.

```bash
git clone https://github.com/Aaronzkd/panda-tabletop-sim.git
cd panda-tabletop-sim
pip install -e ".[dev]"
python -m panda_tabletop.download_assets
```

The last command downloads the Franka Panda meshes (67 files, 33 MB) from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at a
pinned commit. It can be re-run to resume an interrupted download.

> **MuJoCo is pinned to 2.3.7 on purpose.** With MuJoCo 4.2.0 the gripper goes
> numerically unstable ("Nan, Inf or huge value in QACC") and the scripted
> expert solved 0 of 5 episodes; with 2.3.7 it solved 9 of 10. Do not upgrade
> MuJoCo without re-tuning the scene.

## Check that it works

```bash
pytest
python examples/run_scripted_demo.py -n 10 --video_dir videos
```

Expected: 3 tests pass, and the scripted expert succeeds on roughly 9 of 10
seeds (it is not perfect; failed seeds are simply skipped when collecting
data). One episode takes 5 – 7 s on a laptop CPU.

Rendering is offscreen. On Linux the package defaults to `MUJOCO_GL=egl`
(set `MUJOCO_GL=osmesa` yourself if there is no GPU); on macOS no setting is
needed.

## Usage

```python
import numpy as np
from panda_tabletop import PandaTabletopFixedColorEnv, execute_task

env = PandaTabletopFixedColorEnv(render_size=224)
env.seed(0)
obs = env.reset()                      # dict: agent_view, wrist_cam, joint_pos, gripper
env.set_task('red_cube', 'drawer')     # which cube must end up in the drawer

# Option A: step with your own policy
action = np.zeros(10, dtype=np.float32)
action[9] = 1.0                        # gripper open
obs, reward, done, info = env.step(action)

# Option B: run the scripted expert (returns the 8-D joint actions it executed)
actions = execute_task(env, 'red_cube', 'drawer')
print('success:', env._compute_reward() == 1.0)
```

The API follows the **classic gym convention**: `reset()` returns only `obs`,
`step()` returns `(obs, reward, done, info)`, and seeding is `env.seed(n)`
before `reset()`. `done` is always `False`; impose your own step limit.

## Environment definition

### Scene (`panda_tabletop/assets/tabletop_scene.xml`)

| Element | Definition |
|---|---|
| Table | 1.8 m × 1.4 m, top surface at z = 0.74 m |
| Robot | Franka Panda with parallel gripper, base at (0.20, 0) on the table |
| Drawer | Sliding joint, travel 0 – 0.20 m, vertical bar handle |
| Objects | 5 cubes, 6 cm edge, 80 g: red, blue, green, yellow, purple |
| Cameras | `agent_view` (fixed third-person), `wrist_cam` (mounted on the hand) |
| Physics | 500 Hz, `implicitfast` integrator, elliptic friction cones |

### Randomization on `reset()`

- **Drawer:** placed on an arc of radius 0.80 m around the robot base, angle
  uniform in ±45°, plus ±3 cm position and ±5° yaw noise. It always faces the
  robot.
- **Cubes:** x/y sampled uniformly in a disc of radius 0.17 m centered at
  (0.50, 0), at least 10 cm apart, at least 28 cm from the robot base and
  40 cm from the drawer. Orientation is fixed (axis-aligned).
- **Colors:** `PandaTabletopEnv` / `PandaTabletopImageEnv` randomize the table
  and drawer colors (avoiding the cube hues). `PandaTabletopFixedColorEnv`
  uses a fixed beige table and charcoal drawer; this is the variant used for
  data collection.

After placement the scene is stepped until the cubes settle, and the layout is
resampled if any cube left the table or touches the arm.

### Observations

| Class | Observation |
|---|---|
| `PandaTabletopEnv` | flat 49-D state: EE position (3), EE rotation matrix (9), gripper (1), 5 × cube pose (7), drawer slide (1) |
| `PandaTabletopImageEnv`, `PandaTabletopFixedColorEnv` | `agent_view` and `wrist_cam` as float32 `(3, H, W)` in [0, 1]; `joint_pos` (7); `gripper` (1) in [0, 1] |

### Actions

`step()` accepts either form, at 10 Hz control:

| Shape | Meaning |
|---|---|
| 10-D | `[0:3]` EE position delta in [-1, 1], scaled by 2 cm; `[3:9]` target orientation as rot6D (all zeros = hold current orientation); `[9]` gripper in [-1, 1], 1 = open |
| 8-D | `[0:7]` target joint positions (rad); `[7]` gripper in [0, 1], 1 = open |

The 10-D form runs differential IK (`osc_controller.py`); both drive
position-controlled joint actuators. The scripted expert produces 8-D actions.

### Reward and success

Binary: `1.0` if and only if the task cube's center is inside the drawer
interior **and** the drawer slide is below 2 cm. `info['task_success']`
reports the same condition.

### Scripted expert (`panda_tabletop/scripted_policy.py`)

`execute_task(env, obj_name)` runs open drawer → pick → place → close drawer
using joint-space IK, and returns the list of 8-D actions. Set
`env._on_control_step = callback` to record frames or states once per control
step (see `examples/run_scripted_demo.py`).

### Save and restore

`state = env.get_state()` and `env.reset(reset_to_state=state)` restore joint
positions, velocities, controls and the drawer placement.

## Files

```
panda_tabletop/
  assets/tabletop_scene.xml        scene: table, drawer, cubes, camera, contacts
  assets/panda.xml                 Panda model (adds grip_site and wrist_cam)
  panda_tabletop_env.py            base env: reset, randomization, step, reward
  panda_tabletop_image_env.py      image observations
  panda_tabletop_fixedcolor_env.py fixed table / drawer colors
  osc_controller.py                differential IK and scipy IK solver
  scripted_policy.py               scripted expert
  download_assets.py               fetches the Panda meshes
examples/run_scripted_demo.py      run the expert, optionally save videos
tests/test_smoke.py                load, step, state round-trip, expert success
```

## Notes for coding agents

If you are setting this up on someone's behalf:

1. Use Python 3.9 – 3.11 and install with `pip install -e ".[dev]"`. Keep
   `mujoco==2.3.7`; do not let another package upgrade it.
2. Run `python -m panda_tabletop.download_assets` before creating an env.
   A missing-mesh `FileNotFoundError` means this step was skipped.
3. Run `pytest`. If `test_scripted_expert_solves_task` fails with
   "simulation is unstable" warnings, the MuJoCo version is wrong.
4. On a headless Linux machine, rendering needs EGL (GPU) or
   `MUJOCO_GL=osmesa`. The variable must be set before `mujoco` is imported.
5. Do not change friction, `solref` / `solimp`, contact exclusions, actuator
   gains or the fingertip pad widening in `panda_tabletop_env.py` when only
   reproducing the task: the scripted expert depends on them.

## License and attribution

Code in this repository is MIT licensed. `assets/panda.xml` is adapted from the
Franka Emika Panda model in MuJoCo Menagerie, and the downloaded meshes come
from the same source; both are under the Apache-2.0 license.
