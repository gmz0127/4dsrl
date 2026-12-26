import irsim
from pathlib import Path
import os
import numpy as np
import torch
import sys
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import DopplerLidar.doppler_lidar as dp

# Get the directory of 4DSRL
ROOT_PATH = Path(__file__).resolve().parent.parent.parent.parent

# Env parameters
#ENV_PATH = ROOT_PATH / 'scenarios' / 'doppler_test'/ 'env.yaml'
ENV_PATH = ROOT_PATH / 'scenarios' / 'cross_geometry'/ 'env.yaml'
MAX_STEP = 50000
SEED = None
DPNetHORIZON = 10
DPNetDT = 0.02


def draw_obstacle_trajectories(env, trajectories, colors=None, linestyle='--', linewidth=1.5, clear_previous=True):
    if getattr(env, "_env_plot", None) is None:
        return

    ax = env._env_plot.ax

    if clear_previous:
        for line in list(ax.lines):
            if getattr(line, '_is_obs_traj', False):
                line.remove()

    if trajectories is None or len(trajectories) == 0:
        return

    traj_list = []
    for obs_traj in trajectories:
        if obs_traj is None:
            continue
        points = []
        for step_tensor in obs_traj:
            if isinstance(step_tensor, torch.Tensor):
                step_np = step_tensor.detach().cpu().numpy()
            else:
                step_np = np.asarray(step_tensor)

            if step_np.size >= 4:
                points.append([step_np[0], step_np[3]])

        if len(points) >= 2:
            traj_list.append(np.array(points))

    if len(traj_list) == 0:
        return

    for i, traj in enumerate(traj_list):
        xs, ys = traj[:, 0], traj[:, 1]
        c = 'cyan' if colors is None else (colors if isinstance(colors, str) else colors[i])

        line, = ax.plot(xs, ys, linestyle=linestyle, color=c, linewidth=linewidth, marker='.', markersize=5, zorder=10)
        line._is_obs_traj = True

    ax.figure.canvas.draw_idle()


def check_env_path(env_path) -> Path:
    if env_path is None:
        raise ValueError("env_path is None")

    try:
        env_yaml = Path(env_path).expanduser().resolve()
    except TypeError:
        raise TypeError(f"env_path type is illegel: {type(env_path)!r}，should be str or Path")

    if not env_yaml.exists():
        raise FileNotFoundError(f"env yaml is not exist:{env_yaml}")

    if not env_yaml.is_file():
        raise IsADirectoryError(f"env yaml is not a file:{env_yaml}")

    if env_yaml.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"env yaml:{env_yaml.suffix}, should be: .yaml or .yml")

    return env_yaml


def create_env_sim(env_yaml):
    # Cheack the file of env_yaml
    env_yaml = check_env_path(env_yaml)

    # Create simulate world
    if SEED is not None:
        env = irsim.make(env_yaml, seed=SEED)
    else:
        env = irsim.make(env_yaml)

    # Check the irsim env
    if env is not None:
        return env
    else:
        raise ValueError("Simulation environment creation failed")


def DP_run(env, dplidar):
    try:
        for i in range(MAX_STEP):
            env.step()
            tra = dplidar.dpkalmannet_pre(robot=env.robot, obstacles_list=env.obstacle_list, lidar_msg=env.get_lidar_scan())

            # Draw the current world
            env.render(mode='dynamic')
            # Draw predicted trajectors of obstacles
            draw_obstacle_trajectories(env, dplidar.predicted_tra, linestyle=':', linewidth=2.0)

            if env.done():
                break

    except KeyboardInterrupt:
        print("User Interrupted process")
    finally:
        env.end()


if __name__ == "__main__":
    env = create_env_sim(ENV_PATH)
    dplidar = dp.DPLIDAR(env.robot, DPNetHORIZON, DPNetDT)
    DP_run(env, dplidar)