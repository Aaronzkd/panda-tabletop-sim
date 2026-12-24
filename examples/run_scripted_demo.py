"""Run the scripted expert on the tabletop task and (optionally) save videos.

Each episode: open the drawer, pick the requested cube, place it in the
drawer, close the drawer. Success = cube inside drawer AND drawer closed.

Usage:
    python examples/run_scripted_demo.py                 # 5 episodes
    python examples/run_scripted_demo.py -n 20 --video_dir videos
"""

import argparse
import os
import time

import numpy as np

from panda_tabletop import OBJECT_LABELS, OBJECT_NAMES, PandaTabletopFixedColorEnv, execute_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', '--num_episodes', type=int, default=5)
    ap.add_argument('--start_seed', type=int, default=0)
    ap.add_argument('--render_size', type=int, default=256)
    ap.add_argument('--video_dir', default=None, help='If set, save one mp4 per episode here')
    args = ap.parse_args()

    env = PandaTabletopFixedColorEnv(render_size=args.render_size)
    if args.video_dir:
        import imageio

        os.makedirs(args.video_dir, exist_ok=True)

    n_success = 0
    for seed in range(args.start_seed, args.start_seed + args.num_episodes):
        obj_name = np.random.RandomState(seed).choice(OBJECT_NAMES)
        env.seed(seed)
        env.reset()
        env.set_task(obj_name, 'drawer')

        frames = []
        if args.video_dir:
            # Called once per 10 Hz control step.
            env._on_control_step = lambda: frames.append(
                np.concatenate(list(env.render_cameras().values()), axis=1)
            )

        t0 = time.time()
        actions = execute_task(env, obj_name, 'drawer')
        env._on_control_step = None
        success = env._compute_reward() == 1.0
        n_success += success
        print(
            f'seed={seed} put the {OBJECT_LABELS[obj_name]} into the drawer: '
            f'{"SUCCESS" if success else "FAIL"} ({len(actions)} steps, {time.time() - t0:.1f}s)'
        )

        if args.video_dir:
            path = os.path.join(args.video_dir, f'{seed:04d}_{obj_name}.mp4')
            imageio.mimwrite(path, frames, fps=env.control_hz)
            print(f'  video: {path}')

    print(f'Scripted expert success: {n_success}/{args.num_episodes}')


if __name__ == '__main__':
    main()
