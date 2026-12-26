"""Visualize a trained PPO policy on the multi-robot scenario.

Loads a saved policy checkpoint and runs episodes with display enabled.
Arrived robots stop and wait until all robots reach their goals.
By default, loads the latest checkpoint from the checkpoint directory.

Usage:
    python -m srl_mpc.training.script.policy_eval
    python -m srl_mpc.training.script.policy_eval --model path/to/policy.pt
    python -m srl_mpc.training.script.policy_eval --best
    python -m srl_mpc.training.script.policy_eval --episodes 5 --max-steps 300
    python -m srl_mpc.training.script.policy_eval -s case2           # use case2 scenario
    python -m srl_mpc.training.script.policy_eval -s heterogeneous -a  # save animation
    python -m srl_mpc.training.script.policy_eval --seed 200          # different RNG seed
"""

import argparse
import math
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from tensordict import TensorDict
from torchrl.data import Bounded
from torchrl.envs.utils import ExplorationType, set_exploration_type
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, MofNCompleteColumn, TimeRemainingColumn

import irsim
from srl_mpc.configure import Project_Root
from srl_mpc.srl_mpc import SRL_MPC
from srl_mpc.training.script.benchmark_protocol import (
    BENCHMARK_GOAL_THRESHOLD,
    BENCHMARK_PROTOCOL_VERSION,
)
from srl_mpc.training.script.kinematics_utils import (
    action_speed,
    align_mpc_arrival_thresholds,
    has_arrived,
)
from srl_mpc.training.script.policy import make_policy_and_critic
from srl_mpc.training.script.scene_randomizer import (
    episode_scene_seed,
    reset_episode_scene,
)

# Default paths
DEFAULT_ENV_YAML = str(Project_Root / "training" / "config" / "env.yaml")
DEFAULT_CONTROLLER_YAML = str(Project_Root / "training" / "config" / "controller.yaml")
DEFAULT_TRAIN_YAML = str(Project_Root / "training" / "config" / "train.yaml")
DEFAULT_CKPT_BASE = Project_Root.parent / "checkpoints"
SCENARIOS_DIR = Project_Root.parent / "scenarios"
SEED_STRATEGIES = ("episode", "training")
PAPER_EVALUATION_PROTOCOL = "paper-20260507"
EVALUATION_PROTOCOLS = (BENCHMARK_PROTOCOL_VERSION, PAPER_EVALUATION_PROTOCOL)


def policy_observation_speed(robot, *, paper_protocol: bool) -> float:
    """Return the policy's velocity feature under the selected protocol."""
    if paper_protocol:
        return float(robot.cur_vel_array[0, 0])
    return action_speed(robot.object, robot.cur_vel_array[:, 0])


def _live_markdown_path(
    env_yaml: str,
    override: str | Path | None = None,
) -> Path | None:
    """Resolve an explicit live path (``--live-report``); None disables it."""
    if override is not None:
        return Path(override).expanduser().resolve()
    return None


def _write_live_markdown(
    path: Path | None,
    *,
    env_yaml: str,
    controller_yaml: str,
    model_path: str,
    seed: int,
    seed_strategy: str,
    evaluation_protocol: str,
    target_episodes: int,
    max_steps: int,
    deterministic: bool,
    results: list,
    cum_success: int,
    cum_collision: int,
    cum_timeout: int,
    all_nav_steps: list[int],
    all_avg_speeds: list[float],
    all_path_lengths: list[float],
    episode_rows: list[tuple],
) -> None:
    if path is None:
        return

    completed = len(results)
    resolved_env = Path(env_yaml).resolve()
    resolved_controller = Path(controller_yaml).resolve()
    benchmark_yaml = resolved_env.parent / "benchmark.yaml"

    def mean_sd(values, scale: float = 1.0, decimals: int = 2) -> str:
        if not values:
            return "—"
        mean = float(np.mean(values)) * scale
        sd = float(np.std(values)) * scale
        return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"

    if deterministic:
        inference_label = "Deterministic distribution mode"
    elif seed_strategy == "episode":
        inference_label = "Episode-seeded stochastic sampling"
    else:
        inference_label = "Training-matched stateful stochastic sampling"

    lines = [
        "# Live SRL-MPC Evaluation",
        "",
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Method | `srl_mpc` |",
        f"| Scenario | `{Path(env_yaml).resolve().parent.name}` |",
        f"| Progress | **{completed}/{target_episodes} episodes** |",
        f"| Seed | {seed} |",
        f"| Seed strategy | `{seed_strategy}` |",
        f"| Maximum steps | {max_steps} |",
        f"| Protocol | `{evaluation_protocol}` |",
        f"| Arrival threshold | "
        f"{'checkpoint controller/YAML' if evaluation_protocol == PAPER_EVALUATION_PROTOCOL else f'{BENCHMARK_GOAL_THRESHOLD:.1f} m'} |",
        f"| Policy inference | {inference_label} |",
        "| Adaptive parameters | `ws_pos`, `wu`, and `safety_distance` persist "
        "across episode resets (paper stateful protocol) |",
        f"| Model | `{model_path}` |",
        f"| Environment config | `{resolved_env}` |",
        f"| Controller config | `{resolved_controller}` |",
        f"| Benchmark config | `{benchmark_yaml}` |",
        "",
        "## Cumulative metrics",
        "",
        "| Success ↑ | Nav time ↓ (s) | Speed ↑ (m/s) | Path len ↓ (m) |",
        "|---:|---:|---:|---:|",
        f"| {100.0 * cum_success / completed:.1f}% "
        f"| {mean_sd(all_nav_steps, 0.1, 2)} "
        f"| {mean_sd(all_avg_speeds, 1.0, 3)} "
        f"| {mean_sd(all_path_lengths, 1.0, 2)} |",
        "",
        "| Completed | Success | Collision | Timeout |",
        "|---:|---:|---:|---:|",
        f"| {completed} | {cum_success} | {cum_collision} | {cum_timeout} |",
        "",
        "## Episode history",
        "",
        "| Episode | Outcome | Steps | Collision | Timeout | Cumulative success |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for episode, outcome, steps, _arrived, _collided, _timeout, success_rate in episode_rows:
        collision_episode = int(outcome == "collision")
        timeout_episode = int(outcome == "timeout")
        lines.append(
            f"| {episode} | {outcome} | {steps} | {collision_episode} "
            f"| {timeout_episode} | {success_rate:.1f}% |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def _override_robot_count(env_yaml_path: str, num_robots: int) -> str:
    """Load env yaml, override robot[0].number, write to a temp yaml file and return its path.

    Used to run eval on a different robot count than the scenario file specifies,
    without creating a new scenario yaml. Temp file is left on disk (OS cleans it up).
    """
    import tempfile
    with open(env_yaml_path) as f:
        cfg = yaml.safe_load(f)
    if cfg.get("robot"):
        cfg["robot"][0]["number"] = int(num_robots)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    return tmp.name

def _override_obstacle_count(env_yaml_path: str, num_obstacles: int) -> str:
    """Load env yaml, override robot[0].number, write to a temp yaml file and return its path.

    Used to run eval on a different robot count than the scenario file specifies,
    without creating a new scenario yaml. Temp file is left on disk (OS cleans it up).
    """
    import tempfile
    with open(env_yaml_path) as f:
        cfg = yaml.safe_load(f)
    if cfg.get("obstacle"):
        cfg["obstacle"][0]["number"] = int(num_obstacles)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    return tmp.name

def find_latest_run(ckpt_base: Path) -> Path | None:
    """Find the latest timestamped run folder in ckpt_base."""
    if not ckpt_base.exists():
        return None
    run_dirs = sorted(
        [d for d in ckpt_base.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )
    return run_dirs[-1] if run_dirs else None


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    """Find the latest batch checkpoint by number in a run folder."""
    batch_files = sorted(
        run_dir.glob("ppo_batch_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    return batch_files[-1] if batch_files else None


def resolve_model_path(args, ckpt_base: Path) -> tuple[str | None, Path | None]:
    """Resolve which model to load based on CLI args.

    `--ckpt-dir` is DWIM: accepts either a base folder holding multiple
    timestamped runs (picks the latest), or a specific run folder (uses it
    directly). Detection: if the path itself contains `ppo_*.pt` files it's
    treated as a run folder.

    Returns:
        (model_path, run_dir) tuple. run_dir is the specific run folder
        (contains config/ with saved controller.yaml and env.yaml).
    """
    if args.model:
        # Infer run_dir from model path (parent directory)
        model_p = Path(args.model)
        run_dir = model_p.parent
        return args.model, run_dir

    # Is ckpt_base itself a run folder (has ppo_*.pt files)?
    if ckpt_base.exists() and any(ckpt_base.glob("ppo_*.pt")):
        run_dir = ckpt_base
        print(f"Using run (direct): {run_dir}")
    else:
        run_dir = find_latest_run(ckpt_base)
        if run_dir is None:
            return None, None
        print(f"Using run (latest under {ckpt_base}): {run_dir.name}")

    if args.best:
        best = run_dir / "ppo_best.pt"
        if best.exists():
            return str(best), run_dir
        print(f"WARNING: {best.name} not found, falling back to latest checkpoint")

    # `--batch N` shortcut: resolve to a specific batch number's checkpoint.
    # Two filenames can match `N`:
    #   - `ppo_best_b{N}.pt`  — best-policy snapshot if the eval-best peaked at N
    #   - `ppo_batch_{N}.pt`  — periodic save at batch N (every save_interval)
    # The best snapshot is more interesting (peak performance vs arbitrary
    # snapshot), so try it first; fall back to the periodic save.
    if getattr(args, "batch", None) is not None:
        n = int(args.batch)
        best_snap = run_dir / f"ppo_best_b{n}.pt"
        periodic = run_dir / f"ppo_batch_{n}.pt"
        if best_snap.exists():
            print(f"--batch {n}: loading {best_snap.name} (eval-best snapshot from batch {n})")
            return str(best_snap), run_dir
        if periodic.exists():
            print(f"--batch {n}: loading {periodic.name} (periodic save at batch {n})")
            return str(periodic), run_dir
        # Neither exists — list what IS available so the user can pick.
        candidates = sorted(
            [p.name for p in run_dir.glob("ppo_best_b*.pt")]
            + [p.name for p in run_dir.glob("ppo_batch_*.pt")]
        )
        cand_str = ", ".join(candidates) if candidates else "(none)"
        print(
            f"ERROR: --batch {n} resolved no checkpoint in {run_dir}.\n"
            f"  tried: {best_snap.name}, {periodic.name}\n"
            f"  available batch-tagged checkpoints: {cand_str}"
        )
        return None, run_dir

    latest = find_latest_checkpoint(run_dir)
    return (str(latest) if latest else None), run_dir


def run_eval(model_path: str, n_episodes: int, max_steps: int,
             env_yaml: str = DEFAULT_ENV_YAML, controller_yaml: str = DEFAULT_CONTROLLER_YAML,
             save_animation: bool = False, no_display: bool = False, quiet: bool = False,
             seed: int = 0, deterministic: bool = False,
             seed_strategy: str = "episode",
             evaluation_protocol: str = BENCHMARK_PROTOCOL_VERSION,
             first_success_animation_dir: str | None = None,
             live_report: str | Path | None = None,
             controller_cls: type[SRL_MPC] = SRL_MPC):
    if seed_strategy not in SEED_STRATEGIES:
        raise ValueError(
            f"seed_strategy must be one of {SEED_STRATEGIES}, got {seed_strategy!r}"
        )
    if evaluation_protocol not in EVALUATION_PROTOCOLS:
        raise ValueError(
            "evaluation_protocol must be one of "
            f"{EVALUATION_PROTOCOLS}, got {evaluation_protocol!r}"
        )
    paper_protocol = evaluation_protocol == PAPER_EVALUATION_PROTOCOL
    if paper_protocol and seed_strategy != "training":
        raise ValueError(
            f"{PAPER_EVALUATION_PROTOCOL} requires seed_strategy='training'"
        )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Seed everything for reproducible runs (same seed → same random resets,
    # same policy samples, same ir-sim physics RNG).
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("=" * 55)
    print("PPO Policy Evaluation")
    print("=" * 55)
    print(f"model: {model_path}")
    print(f"device: {dev}")
    print(f"episodes: {n_episodes}, max_steps: {max_steps}")
    print(f"seed: {seed}")
    print(f"seed strategy: {seed_strategy}")
    print(f"evaluation protocol: {evaluation_protocol}")
    print("adaptive parameters: ws_pos/wu/safety_distance persist across episode resets")
    print(f"sampling: {'DETERMINISTIC (mode of distribution)' if deterministic else 'STOCHASTIC (samples from distribution)'}")
    print()

    # Create display env and controller
    display = not no_display
    capture_first_success = first_success_animation_dir is not None
    ir_env = irsim.make(
        env_yaml,
        display=display,
        save_ani=save_animation or capture_first_success,
        seed=seed,
    )
    animation_dir = None
    animation_frames = None
    animation_saved = False
    if capture_first_success:
        from irsim.config.path_param import path_manager as pm

        animation_dir = Path(first_success_animation_dir).expanduser().resolve()
        animation_dir.mkdir(parents=True, exist_ok=True)
        animation_frames = Path(
            tempfile.mkdtemp(prefix=".srl_mpc_frames_", dir=animation_dir)
        )
        pm.ani_buffer_path = str(animation_frames)
        pm.ani_path = str(animation_dir)
    # Include kinematic obstacles (e.g. wander_obstacles scenario) as additional
    # SRL_MPC peers so the controller "sees" them in its avoidance computation.
    # `target_roles: obstacle` on the obstacle behaviors gives one-way
    # avoidance: robots dodge the obstacles, obstacles ignore the robots.
    n_robots = len(ir_env.robot_list)
    obstacles = [
        o for o in getattr(ir_env, "obstacle_list", [])
        if getattr(o, "kinematics", None)
    ]
    n_obstacles = len(obstacles)
    peers = list(ir_env.robot_list) + obstacles
    controller = controller_cls.init_from_yaml(peers, controller_yaml)
    if not paper_protocol:
        align_mpc_arrival_thresholds(controller, peers)
    if n_obstacles:
        print(f"  +{n_obstacles} kinematic obstacle(s) attached as SRL_MPC peers (one-way avoidance)")

    # Fix ws_theta — heading-tracking weight is held small so MPC can turn freely.
    WS_THETA_FIXED = 0.01
    for i in range(n_robots):
        controller.set_adjust_params(i, ws_theta=WS_THETA_FIXED)

    # Build policy from controller dimensions (no dummy env needed).
    # context_dim=4 matches env.py self_obs layout:
    #   [lin_vel, ws_pos, wu, safety_distance]
    # Goal direction is delegated to SRL_MPC's QP via the reference path;
    # angular velocity, dist_to_goal, v_goal, and min_dist are all either
    # redundant with ν or recoverable from inter-step state changes.
    _r = controller.robots[0]
    mu_dim = 3 * _r.neighbor_num * _r.T
    context_dim = 4
    obs_dim = mu_dim + context_dim

    # Create a lightweight namespace for make_policy_and_critic
    class _EnvSpec:
        pass
    env_spec = _EnvSpec()
    env_spec._obs_dim = obs_dim
    env_spec._mu_dim = mu_dim
    env_spec._context_dim = context_dim
    env_spec.neighbor_num = _r.neighbor_num
    env_spec.T = _r.T
    env_spec.device = dev
    act_dim = 3
    # Action bounds — must match env.py _make_spec exactly.
    # [Δws_pos, Δwu, Δsafety_distance]
    env_spec.action_spec = Bounded(
        low=torch.tensor([[-0.5, -0.5, -0.1]]).expand(n_robots, act_dim),
        high=torch.tensor([[0.5,  0.5,  0.1]]).expand(n_robots, act_dim),
        shape=(n_robots, act_dim), dtype=torch.float32,
    )

    policy, _ = make_policy_and_critic(env_spec, device=dev)

    # Load checkpoint
    state_dict = torch.load(model_path, map_location=dev, weights_only=True)
    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"ERROR: Cannot load checkpoint — architecture mismatch.\n"
              f"The saved model was likely trained with a different network.\n"
              f"Please retrain with the current architecture first.\n\n{e}")
        ir_env.close()
        return
    policy.eval()

    # Parameter clamps and per-step delta range — must match env.py exactly.
    # action[i, 0..1] ∈ [-2.0, 2.0]   — Δws_pos, Δwu
    # action[i, 2]    ∈ [-0.1, 0.1]   — Δsafety_distance
    WS_MIN, WS_MAX = 0.01, 1.0
    WU_MIN, WU_MAX = 0.1, 10.0
    SD_MIN, SD_MAX = 0.2, 1.0    # safety_distance range — matches env.py for
                                 # train/eval parity. Reverted to 0.2 (was 0.15)
                                 # because PPO training with the lower clamp
                                 # collapsed into the freeze trap; see env.py
                                 # comment for the full diagnosis.

    def get_obs():
        """Build observation tensor for all robots. Must mirror IRSimEnv._get_obs."""
        rows = []
        for i in range(n_robots):
            robot = controller.robots[i]
            mu_dir = robot.sort_mu                       # (2, neighbor_num * T)
            mu_dist = robot.sort_dist_all                # (neighbor_num * T,)
            mu = np.vstack([mu_dir, mu_dist.reshape(1, -1)]).flatten()

            # The paper checkpoint was trained and evaluated with the signed
            # differential-drive forward velocity.  Keep that exact feature in
            # paper mode; ``action_speed`` is retained for the newer mixed-
            # kinematics benchmark protocol where speed is a magnitude.
            lin_vel = policy_observation_speed(
                robot, paper_protocol=paper_protocol
            )

            self_obs = np.array([
                lin_vel,                    # 0 lin_vel            (m/s)
                robot.ws_pos,               # 1 ws_pos             (weight)
                robot.wu,                   # 2 wu                 (weight)
                robot.safety_distance,      # 3 safety_distance    (m, RL-tuned)
            ])
            rows.append(np.concatenate([self_obs, mu]))
        return torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)

    results = []
    # Accumulators for per-robot metrics aggregated across all episodes.
    #   all_nav_steps: arrival-step count, one entry per arrived robot
    #   all_avg_speeds: per-robot mean linear speed (|v|), one entry per robot per episode
    all_nav_steps: list[int] = []
    all_avg_speeds: list[float] = []
    # Per-arrived-robot path length (m) ≡ Σ |v| · step_time integrated over the
    # robot's active lifetime up to the arrival step. Captures *trajectory*
    # efficiency (shorter = more direct routing), independent of cruise speed.
    # Combined with `avg robot speed`, lets you separate fluency (speed) from
    # efficiency (path length / nav time).
    all_path_lengths: list[float] = []
    console = Console()
    # Episode-level outcome counters (each episode is exactly one of these):
    cum_success = 0       # episode where all robots arrived
    cum_collision_ep = 0  # episode that ended due to any collision
    cum_timeout_ep = 0    # episode that hit max_steps without collision or full success
    # Per-failure-bucket episode IDs (1-based) for reproducibility. Re-running
    # the eval with the same seed and strategy will reproduce the sequence, so
    # these IDs let you target a specific failure (e.g. with --start-ep K).
    collision_episodes: list[int] = []
    timeout_episodes:   list[int] = []
    live_path = _live_markdown_path(env_yaml, live_report)
    live_episode_rows: list[tuple] = []

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        TextColumn("{task.fields[stats]}"),
        console=console,
    )

    # The paper evaluation samples from the learned distribution. Deterministic
    # mode remains available as an explicit diagnostic option.
    explore_type = ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
    with torch.no_grad(), set_exploration_type(explore_type), progress:
        task = progress.add_task("Evaluating", total=n_episodes, stats="")
        for ep in range(n_episodes):
            if seed_strategy == "training":
                # Match IRSimEnv training: seed once when the process/env is
                # created, then consume one continuous RNG stream across
                # resets and stochastic policy samples.
                ir_env.reset(random=True)
            else:
                reset_episode_scene(ir_env, env_yaml, seed, ep)
            if not deterministic and seed_strategy == "episode":
                # Keep stochastic inference reproducible and independent of
                # how many steps the preceding episode needed.
                torch.manual_seed(episode_scene_seed(seed, ep))
            # Refresh obstacle handles (ir-sim recreates objects on
            # `random=True`, invalidating cached references).
            obstacles_now = [
                o for o in getattr(ir_env, "obstacle_list", [])
                if getattr(o, "kinematics", None)
            ]
            peers_now = list(ir_env.robot_list) + obstacles_now
            controller.reset(peers_now)
            if not paper_protocol:
                align_mpc_arrival_thresholds(controller, peers_now)
            # Match the paper: policy-controlled parameters persist across
            # episodes; only the fixed heading weight is re-applied.
            for i in range(n_robots):
                controller.set_adjust_params(i, ws_theta=WS_THETA_FIXED)

            # Warm-up so sort_mu is populated for all peers (robots first).
            states = (
                [r.state for r in ir_env.robot_list]
                + [o.state for o in obstacles_now]
            )
            controller(states)

            arrived = [False] * n_robots
            collided = [False] * n_robots
            arrival_step: list[int | None] = [None] * n_robots  # step at which each robot arrived
            speed_sum = [0.0] * n_robots                         # running Σ|v| while active
            speed_count = [0] * n_robots                         # step count while active
            action_history = []

            for step in range(max_steps):
                # Get policy actions
                obs = get_obs()
                td_in = TensorDict(
                    {"observation": obs},
                    batch_size=[n_robots],
                    device=dev,
                )
                td_out = policy(td_in)
                action = td_out["action"]  # (n_robots, 3): (Δws_pos, Δwu, Δsafety_distance)
                action_history.append(action.cpu())

                # Apply delta actions only to active robots (mirrors env.py).
                for i in range(n_robots):
                    if arrived[i] or collided[i]:
                        continue
                    robot = controller.robots[i]
                    ws_pos = float(np.clip(robot.ws_pos + action[i, 0].item(), WS_MIN, WS_MAX))
                    wu = float(np.clip(robot.wu + action[i, 1].item(), WU_MIN, WU_MAX))
                    sd = float(np.clip(robot.safety_distance + action[i, 2].item(),
                                       SD_MIN, SD_MAX))
                    controller.set_adjust_params(i, ws_pos=ws_pos, wu=wu, safety_distance=sd)

                # Run check_arrive + update_ipath; pass states for ALL peers
                # so SRL_MPC's avoidance sees the wandering obstacles too.
                states = (
                    [r.state for r in ir_env.robot_list]
                    + [o.state for o in obstacles_now]
                )
                controller.robots.check_arrive(states)
                if controller.update_ipath:
                    controller.update_robots_ipath_from_current_state()

                # Run solver
                receding_state_list, receding_action_list = controller.solver(states)
                # Trim to main-robot actions for ir_env.step (obstacles are
                # auto-driven by their behavior).
                actions_mpc = [a[:, 0:1] for a in receding_action_list[:n_robots]]
                info = {
                    'robots_states': receding_state_list[:n_robots],
                    'robots_actions': actions_mpc,
                    'arrive': (
                        [robot.arrive for robot in controller.robots[:n_robots]]
                        if paper_protocol
                        else [
                            has_arrived(robot)
                            for robot in ir_env.robot_list[:n_robots]
                        ]
                    ),
                }

                # Zero out actions for arrived/collided robots; accumulate
                # linear-speed samples for still-active robots so we can report
                # a per-robot mean speed over its own active lifetime.
                for i in range(n_robots):
                    if arrived[i] or collided[i]:
                        actions_mpc[i] = np.zeros_like(actions_mpc[i])
                    else:
                        speed_sum[i] += action_speed(
                            ir_env.robot_list[i],
                            controller.robots[i].cur_vel_array[:, 0],
                        )
                        speed_count[i] += 1

                # Render BEFORE ir_env.step so both the robot sprite and the
                # state_k-anchored ref path are drawn at state_k. Stepping
                # first would advance the robot to state_{k+1} while ref_s
                # still points to state_k, producing a one-frame visual lag.
                # Display: find stalled robot (or first active) and show its params
                if display:
                    # Find first stalled robot, or first active robot
                    focus_idx = None
                    for i in range(n_robots):
                        if arrived[i] or collided[i]:
                            continue
                        vel = action_speed(
                            ir_env.robot_list[i],
                            controller.robots[i].cur_vel_array[:, 0],
                        )
                        if vel < 0.1:
                            focus_idx = i
                            break
                    if focus_idx is None:
                        # No stalled robot, show first active
                        for i in range(n_robots):
                            if not arrived[i] and not collided[i]:
                                focus_idx = i
                                break

                    if focus_idx is not None:
                        r = controller.robots[focus_idx]
                        ir_env.set_title(
                            f"R{focus_idx}: wp={r.ws_pos:.2f} wu={r.wu:.1f} "
                            f"sd={r.safety_distance:.2f}"
                        )

                    # Plot focused robot's ref path and MPC path
                    ax = ir_env._env_plot.ax if hasattr(ir_env, '_env_plot') else None
                    if ax is not None:
                        # Remove previous markers
                        for attr in ['_ref_path_line', '_mpc_path_line']:
                            obj = getattr(ir_env, attr, None)
                            if obj is not None:
                                obj.remove()
                                setattr(ir_env, attr, None)

                        if focus_idx is not None:
                            fr = controller.robots[focus_idx]

                            # Reference path (green dashed)
                            ref_path = fr.ref_s[:2, :]  # (2, T+1)
                            ir_env._ref_path_line = ax.plot(
                                ref_path[0], ref_path[1], 'g--', linewidth=1.5, zorder=9
                            )[0]

                            # MPC predicted path (red solid)
                            mpc_path = fr.nom_s[:2, :]  # (2, T+1)
                            ir_env._mpc_path_line = ax.plot(
                                mpc_path[0], mpc_path[1], 'r-', linewidth=1.5, zorder=9
                            )[0]

                ir_env.render()

                # Advance the simulator AFTER rendering so the drawn robot
                # matches the ref path (both at state_k). Collision flags
                # are populated during this step and read immediately below.
                ir_env.step(actions_mpc)

                # Re-check arrival on POST-step states. Without this, a robot
                # that transitions "not arrived" → "arrived" during ir_env.step
                # is still absent from the pre-step metrics. If such a robot
                # incidentally brushes a neighbor
                # on the same step, ir-sim sets collision_flag=True and we'd
                # mis-classify the arrival as a collision.
                post_states = (
                    [r.state for r in ir_env.robot_list]
                    + [o.state for o in obstacles_now]
                )
                controller.robots.check_arrive(post_states)
                # Only the first n_robots peers are main robots; obstacles
                # are auto-driven and not measured for arrival.
                post_arrive = (
                    [robot.arrive for robot in controller.robots[:n_robots]]
                    if paper_protocol
                    else [
                        has_arrived(robot)
                        for robot in ir_env.robot_list[:n_robots]
                    ]
                )

                # Check arrivals and collisions (arrival takes precedence — a
                # robot that arrived this step is counted as arrival even if
                # it incidentally registered a collision flag).
                new_collision_this_step = False
                for i in range(n_robots):
                    if arrived[i] or collided[i]:
                        continue
                    if post_arrive[i]:
                        arrived[i] = True
                        arrival_step[i] = step + 1
                        if not quiet:
                            print(f"  [step {step+1}] Robot {i} arrived")
                    elif ir_env.robot_list[i].collision:
                        collided[i] = True
                        new_collision_this_step = True
                        if not quiet:
                            # Diagnostic: which neighbor caused the collision
                            # and the geometric distance between them. Useful
                            # to debug "I didn't see a collision but it's
                            # reported" — typically a brief tangent overlap
                            # in the post-step state that wasn't rendered.
                            ego = ir_env.robot_list[i]
                            other_names = [o.name for o in getattr(ego, "collision_obj", [])]
                            ego_pos = ego.state[:2, 0]
                            dist_strs = []
                            for o in getattr(ego, "collision_obj", []):
                                op = o.state[:2, 0]
                                d = float(np.linalg.norm(ego_pos - op))
                                dist_strs.append(f"{o.name}@{d:.3f}m")
                            print(f"  [step {step+1}] Robot {i} collided "
                                  f"with {other_names} (center-dist: {', '.join(dist_strs)})")

                # If any collision fired this step, render the POST-step state
                # so the user actually sees the collision before the episode
                # breaks. Without this, the last rendered frame is state_k
                # (pre-step, no overlap) and the colliding state_{k+1} is
                # invisible — easy to mistake for a false-positive.
                if display and new_collision_this_step:
                    try:
                        ir_env.render()
                    except Exception:
                        pass

                # End episode: all arrived, or any collision
                if any(collided) or all(a or c for a, c in zip(arrived, collided)):
                    break

            ep_steps = step + 1

            # Flush per-robot metrics for this episode into global accumulators.
            # Path length integrates |v|·step_time over the robot's active steps,
            # so for arrived robots `speed_sum[i] * step_time` IS the trajectory
            # length to the goal (active accumulation stops on arrival).
            step_time = 0.1  # matches env.yaml world.step_time
            for i in range(n_robots):
                if arrival_step[i] is not None:
                    all_nav_steps.append(arrival_step[i])
                    all_path_lengths.append(speed_sum[i] * step_time)
                if speed_count[i] > 0:
                    all_avg_speeds.append(speed_sum[i] / speed_count[i])

            # Compute action statistics (only from steps before each robot was done)
            actions_t = torch.stack(action_history)  # (steps, n_robots, 4)
            wsp_mean = actions_t[..., 0].mean(dim=0)
            wsp_std = actions_t[..., 0].std(dim=0)
            wu_mean = actions_t[..., 1].mean(dim=0)
            wu_std = actions_t[..., 1].std(dim=0)

            # Build status list and collect final parameter values
            statuses = []
            final_wsp = []
            final_wu = []
            for i in range(n_robots):
                if arrived[i]:
                    statuses.append("arrived")
                elif collided[i]:
                    statuses.append("collided")
                else:
                    statuses.append("timeout")
                r = controller.robots[i]
                final_wsp.append(r.ws_pos)
                final_wu.append(r.wu)

            n_arrived = sum(arrived)
            n_collided = sum(collided)
            n_timeout = sum(1 for s in statuses if s == "timeout")
            nav_time = ep_steps * 0.1  # step_time = 0.1s
            results.append((ep_steps, n_arrived, n_collided, n_timeout, statuses))

            # Episode-level outcome: each episode is exactly one of success / collision / timeout.
            # Collision trumps timeout because the loop breaks on first collision.
            ep_id = ep + 1   # 1-based for human-readable reporting
            if n_arrived == n_robots:
                cum_success += 1
                outcome = "success"
            elif n_collided > 0:
                cum_collision_ep += 1
                collision_episodes.append(ep_id)
                outcome = "collision"
            else:
                cum_timeout_ep += 1
                timeout_episodes.append(ep_id)
                outcome = "timeout"
            cum_rate = cum_success / len(results)
            avg_nav = sum(r[0] for r in results) * 0.1 / len(results)
            live_episode_rows.append(
                (
                    ep_id,
                    outcome,
                    ep_steps,
                    n_arrived,
                    n_collided,
                    n_timeout,
                    100.0 * cum_rate,
                )
            )
            _write_live_markdown(
                live_path,
                env_yaml=env_yaml,
                controller_yaml=controller_yaml,
                model_path=model_path,
                seed=seed,
                seed_strategy=seed_strategy,
                evaluation_protocol=evaluation_protocol,
                target_episodes=n_episodes,
                max_steps=max_steps,
                deterministic=deterministic,
                results=results,
                cum_success=cum_success,
                cum_collision=cum_collision_ep,
                cum_timeout=cum_timeout_ep,
                all_nav_steps=all_nav_steps,
                all_avg_speeds=all_avg_speeds,
                all_path_lengths=all_path_lengths,
                episode_rows=live_episode_rows,
            )
            if capture_first_success and not animation_saved:
                assert animation_dir is not None
                assert animation_frames is not None
                if outcome == "success" or "collision":
                    from srl_mpc.training.script.policy_eval_animation import (
                        _compose_mp4_from_pngs,
                    )

                    scenario_name = Path(env_yaml).resolve().parent.name
                    animation_path = (
                        animation_dir
                        / f"4dsrl_mpc_{scenario_name}_seed{seed}_nr_{n_robots}_nobs_{n_obstacles}_{outcome}.mp4"
                    )
                    try:
                        _compose_mp4_from_pngs(
                            animation_frames,
                            animation_path,
                            fps=10,
                        )
                    except Exception as exc:
                        progress.console.print(
                            f"  WARNING: could not save first-success animation: {exc}"
                        )
                    else:
                        animation_saved = True
                        ir_env.save_ani = False
                        progress.console.print(
                            f"  first successful episode animation: {animation_path}"
                        )

                shutil.rmtree(animation_frames, ignore_errors=True)
                if not animation_saved:
                    animation_frames.mkdir(parents=True, exist_ok=True)

            # Update progress bar — all three counts are episode-level so
            # success + col + tout == total episodes run.
            progress.update(task, advance=1,
                stats=f"success={cum_success}/{len(results)}({cum_rate:.0%}) col={cum_collision_ep} tout={cum_timeout_ep} nav={avg_nav:.1f}s")

            if not quiet:
                progress.console.print(
                    f"  ep {ep+1}: steps={ep_steps} t={nav_time:.1f}s "
                    f"arr={n_arrived} col={n_collided} tout={n_timeout}")

                # Per-robot table
                col_w = 14
                sep = "  " + "─" * (col_w * n_robots + n_robots - 1)
                progress.console.print(sep)
                progress.console.print("  " + " | ".join(f"{'Robot '+str(r):>{col_w-3}s}" for r in range(n_robots)))
                progress.console.print(sep)
                progress.console.print(f"  {'ws_pos':>8s}  " + " | ".join(f"{final_wsp[r]:.3f}".rjust(col_w - 3) for r in range(n_robots)))
                progress.console.print(f"  {'wu':>8s}  " + " | ".join(f"{final_wu[r]:.3f}".rjust(col_w - 3) for r in range(n_robots)))
                progress.console.print(f"  {'status':>8s}  " + " | ".join(f"{s:>{col_w-3}s}" for s in statuses))
                progress.console.print(sep)

    if animation_frames is not None:
        shutil.rmtree(animation_frames, ignore_errors=True)
    ir_env.close()

    # Summary across all episodes.
    # Two levels of reporting:
    #   - Episode-level: each episode is exactly one of {success, collision, timeout}
    #     cum_success + cum_collision_ep + cum_timeout_ep == n_episodes.
    #   - Robot-level: sum across all episodes × robots (each robot ends one of
    #     arrived / collided / timeout per episode). Gives finer granularity for
    #     "how safe are the robots that didn't crash entire episodes".
    total_robots = n_robots * n_episodes
    avg_steps = sum(r[0] for r in results) / len(results)
    avg_nav_time = avg_steps * 0.1

    success_rate = cum_success / n_episodes

    # Robot-level totals (each episode contributed n_arrived, n_collided, n_timeout).
    robots_arrived = sum(r[1] for r in results)
    robots_collided = sum(r[2] for r in results)
    robots_timeout = sum(r[3] for r in results)

    # Per-robot averages (not status counts — these are means of times/speeds).
    # `sd_*` reports population standard deviation across the underlying
    # samples, so the user can read each metric as `mean ± sd`. Empty samples
    # → sd = 0.
    step_time = 0.1  # matches env.yaml world.step_time
    if all_nav_steps:
        avg_robot_nav_steps = float(np.mean(all_nav_steps))
        avg_robot_nav_time = avg_robot_nav_steps * step_time
        sd_robot_nav_time = float(np.std(all_nav_steps)) * step_time
    else:
        avg_robot_nav_steps = 0.0
        avg_robot_nav_time = 0.0
        sd_robot_nav_time = 0.0
    avg_robot_speed = float(np.mean(all_avg_speeds)) if all_avg_speeds else 0.0
    sd_robot_speed = float(np.std(all_avg_speeds)) if all_avg_speeds else 0.0
    avg_path_length = float(np.mean(all_path_lengths)) if all_path_lengths else 0.0
    sd_path_length = float(np.std(all_path_lengths)) if all_path_lengths else 0.0
    # Per-episode length spread (across the n_episodes runs).
    ep_step_list = [r[0] for r in results]
    sd_ep_steps = float(np.std(ep_step_list)) if ep_step_list else 0.0
    sd_ep_time = sd_ep_steps * step_time

    L = 36  # label column width for key-metric block
    print()
    print("=" * 55)
    print("Evaluation Summary")
    print("=" * 55)
    print(f"  method:          policy_eval (PPO-tuned 4DSRL_MPC)")
    print(f"  env yaml:        {env_yaml}")
    print(f"  controller yaml: {controller_yaml}")
    print(f"  model:           {model_path}")
    print(f"  seed: {seed}")
    print(f"  seed strategy: {seed_strategy}")
    print(f"  evaluation protocol: {evaluation_protocol}")
    print(f"  episodes: {n_episodes}, robots/episode: {n_robots}, obstacles/episode: {n_obstacles}")
    print(f"  {'success rate (episode-level):':<{L}} {success_rate:.1%} "
          f"({cum_success}/{n_episodes})")
    print(f"  {'avg robot nav time (arrived only):':<{L}} "
          f"{avg_robot_nav_time:.2f} ± {sd_robot_nav_time:.2f} s "
          f"(n={len(all_nav_steps)})")
    print(f"  {'avg robot speed (all robots):':<{L}} "
          f"{avg_robot_speed:.3f} ± {sd_robot_speed:.3f} m/s "
          f"(n={len(all_avg_speeds)})")
    print(f"  {'avg path length (arrived only):':<{L}} "
          f"{avg_path_length:.2f} ± {sd_path_length:.2f} m "
          f"(n={len(all_path_lengths)})")
    print(f"  {'avg episode length:':<{L}} "
          f"{avg_nav_time:.1f} ± {sd_ep_time:.1f} s "
          f"(n={n_episodes})")
    print(f"  episode outcomes (sum = {n_episodes}):")
    print(f"    success:   {cum_success:>4} ({success_rate:.1%})")
    print(f"    collision: {cum_collision_ep:>4} ({cum_collision_ep/n_episodes:.1%})")
    print(f"    timeout:   {cum_timeout_ep:>4} ({cum_timeout_ep/n_episodes:.1%})")
    print(f"  robot outcomes (sum = {total_robots}):")
    print(f"    arrived:   {robots_arrived:>4} ({robots_arrived/total_robots:.1%})")
    print(f"    collided:  {robots_collided:>4} ({robots_collided/total_robots:.1%})")
    print(f"    timeout:   {robots_timeout:>4} ({robots_timeout/total_robots:.1%})")

    # Failure episode IDs (1-based) — the same seed and strategy reproduce the
    # same sequence, so the IDs can target a specific failing episode.
    if collision_episodes or timeout_episodes:
        print(
            "  failure episode IDs "
            f"(seed={seed}, strategy={seed_strategy}, reproducible together):"
        )
        if collision_episodes:
            print(f"    collision ({len(collision_episodes)}): "
                  + ", ".join(str(e) for e in collision_episodes))
        if timeout_episodes:
            print(f"    timeout   ({len(timeout_episodes)}): "
                  + ", ".join(str(e) for e in timeout_episodes))

        # Rebuttal runs already preserve these IDs in their raw per-cell logs.
        if live_path is None:
            try:
                failures_path = Path(model_path).parent / "failures.txt"
                with open(failures_path, "w") as f:
                    f.write(f"# Failure episodes from policy_eval\n")
                    f.write(f"# model:   {model_path}\n")
                    f.write(f"# seed:    {seed}\n")
                    f.write(f"# seed strategy: {seed_strategy}\n")
                    f.write(f"# episodes: {n_episodes}, max_steps: {max_steps}\n")
                    f.write(
                        "# Re-run with the same --seed, --seed-strategy, and "
                        "--episodes to reproduce.\n\n"
                    )
                    f.write(f"collision_episodes: {collision_episodes}\n")
                    f.write(f"timeout_episodes:   {timeout_episodes}\n")
                print(f"  failure IDs saved to: {failures_path}")
            except Exception as e:
                print(f"  (could not save failures.txt: {e})")

    if live_path is not None:
        print("=" * 55)
        return

    # --- Append eval result to checkpoint dir's note.md (markdown table) ---
    # Multiple evals on the same checkpoint dir accumulate as separate sections,
    # so you can compare runs (different seeds, scenarios, etc.)
    # at a glance without parsing console history.
    try:
        from datetime import datetime
        note_path = Path(model_path).parent / "note.md"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_new = not note_path.exists()
        with open(note_path, "a") as f:
            if is_new:
                f.write(f"# Evaluation Notes — {Path(model_path).parent.name}\n\n")
                f.write("Each section below is one `policy_eval` run on a checkpoint in this directory.\n\n")
                f.write("---\n\n")
            f.write(f"## {ts} — `{Path(model_path).name}`\n\n")
            f.write(f"| Field | Value |\n")
            f.write(f"|---|---|\n")
            f.write(f"| model | `{model_path}` |\n")
            f.write(f"| env yaml | `{env_yaml}` |\n")
            f.write(f"| controller yaml | `{controller_yaml}` |\n")
            f.write(f"| seed | `{seed}` |\n")
            f.write(f"| seed strategy | `{seed_strategy}` |\n")
            f.write(f"| evaluation protocol | `{evaluation_protocol}` |\n")
            f.write(f"| episodes | `{n_episodes}` |\n")
            f.write(f"| robots/episode | `{n_robots}` |\n")
            f.write(f"| obstacles/episode | `{n_obstacles}` |\n")
            f.write(f"| max_steps | `{max_steps}` |\n\n")
            f.write(f"### Headline metrics\n\n")
            f.write(f"| Metric | Value |\n")
            f.write(f"|---|---:|\n")
            f.write(f"| method | `4DSRL_MPC` |\n")
            f.write(f"| **Success rate (episode-level)** | **{success_rate:.1%}** ({cum_success}/{n_episodes}) |\n")
            f.write(f"| Avg robot nav time (arrived only) | {avg_robot_nav_time:.2f} ± {sd_robot_nav_time:.2f} s (n={len(all_nav_steps)}) |\n")
            f.write(f"| Avg robot speed (all robots)      | {avg_robot_speed:.3f} ± {sd_robot_speed:.3f} m/s (n={len(all_avg_speeds)}) |\n")
            f.write(f"| Avg path length (arrived only)    | {avg_path_length:.2f} ± {sd_path_length:.2f} m (n={len(all_path_lengths)}) |\n")
            f.write(f"| Avg episode length                | {avg_nav_time:.1f} ± {sd_ep_time:.1f} s (n={n_episodes}) |\n\n")
            f.write(f"### Outcome breakdown\n\n")
            f.write(f"| Level | Success | Collision | Timeout |\n")
            f.write(f"|---|---:|---:|---:|\n")
            f.write(f"| Episode (sum={n_episodes}) | {cum_success} ({success_rate:.1%}) | "
                    f"{cum_collision_ep} ({cum_collision_ep/n_episodes:.1%}) | "
                    f"{cum_timeout_ep} ({cum_timeout_ep/n_episodes:.1%}) |\n")
            f.write(f"| Robot (sum={total_robots}) | {robots_arrived} ({robots_arrived/total_robots:.1%}) | "
                    f"{robots_collided} ({robots_collided/total_robots:.1%}) | "
                    f"{robots_timeout} ({robots_timeout/total_robots:.1%}) |\n\n")
            if collision_episodes or timeout_episodes:
                f.write(
                    "### Failure episode IDs (1-based, reproducible with "
                    f"`--seed {seed} --seed-strategy {seed_strategy}`)\n\n"
                )
                if collision_episodes:
                    f.write(f"- **collision** ({len(collision_episodes)}): "
                            + ", ".join(f"`{e}`" for e in collision_episodes) + "\n")
                if timeout_episodes:
                    f.write(f"- **timeout** ({len(timeout_episodes)}): "
                            + ", ".join(f"`{e}`" for e in timeout_episodes) + "\n")
                f.write("\n")
            f.write("---\n\n")
        print(f"  note appended to: {note_path}")
    except Exception as e:
        print(f"  (could not write note.md: {e})")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained PPO policy")
    parser.add_argument("--model", type=str, default=None, help="Path to a specific .pt file")
    parser.add_argument("--best", action="store_true", help="Load the best model (ppo_best.pt)")
    parser.add_argument("--batch", type=int, default=None,
                        help="Load a specific batch's checkpoint by number. Tries "
                             "`ppo_best_b{N}.pt` first (eval-best snapshot if the "
                             "best peaked at batch N), falls back to `ppo_batch_{N}.pt` "
                             "(periodic save at batch N). Errors with the list of "
                             "available batch-tagged files if neither exists. "
                             "Mutually exclusive with --model / --best (both override).")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to run")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per episode (default: 500, matches train.yaml max_steps "
                             "so train/eval episode horizon is identical)")
    parser.add_argument("-c", "--ckpt-dir", type=str, default=None, help="Checkpoint base directory")
    parser.add_argument("-s", "--scenario", type=str, default=None,
                        help="Scenario name (e.g. case2, heterogeneous). Uses scenarios/<name>/env.yaml and controller.yaml")
    parser.add_argument(
        "--controller-yaml",
        type=str,
        default=None,
        help=(
            "Explicit SRL-MPC controller override for a labeled ablation. "
            "The default remains the checkpoint's locked controller snapshot."
        ),
    )
    parser.add_argument("-a", "--save-animation", action="store_true", help="Save animation")
    parser.add_argument(
        "--save-first-success-animation",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Capture the exact first successful episode from this evaluation "
            "and save it as an MP4 under DIR."
        ),
    )
    parser.add_argument("--no-display", action="store_true", help="No display (headless)")
    parser.add_argument(
        "--live-report",
        type=Path,
        default=None,
        help=(
            "Explicit live Markdown path. This isolates concurrent benchmark "
            "cells instead of using the shared live_srl_mpc.md."
        ),
    )
    parser.add_argument("-n", "--num-robots", type=int, default=None,
                        help="Override the robot count from env.yaml (writes a temp env yaml with "
                             "robot[0].number=N). Useful for density sweeps without creating new "
                             "scenario files. Default: use env.yaml's value.")
    parser.add_argument("-obs", "--num-obstacles", type=int, default=None,
                        help="Override the robot count from env.yaml (writes a temp env yaml with "
                             "robot[0].number=N). Useful for density sweeps without creating new "
                             "scenario files. Default: use env.yaml's value.")

    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet mode (one line per episode, no per-robot table)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use ExplorationType.DETERMINISTIC (mode of policy distribution) "
                             "instead of the paper evaluation's stochastic samples. "
                             "Diagnostic option.")
    parser.add_argument("--seed", type=int, default=100,
                        help="Seed for reproducibility (ir-sim RNG + torch + numpy). Default: 100 "
                             "(deliberately offset from training seeds 0..9 to avoid test-on-train "
                             "scenario overlap — ir-sim's RNG starts from state(seed), so seed=0 at "
                             "eval draws exactly the same first-N scenarios as training with seed=0)")
    parser.add_argument(
        "--seed-strategy",
        choices=SEED_STRATEGIES,
        default=None,
        help=(
            "episode: independently reseed every episode for paired "
            "benchmark cases; training: seed once and consume continuous IR-SIM "
            "and Torch RNG streams, matching IRSimEnv training and the paper-era "
            "evaluator for scenarios without benchmark.yaml. Defaults to training "
            "for paper-20260507 and episode otherwise."
        ),
    )
    parser.add_argument(
        "--evaluation-protocol",
        choices=EVALUATION_PROTOCOLS,
        default=BENCHMARK_PROTOCOL_VERSION,
        help=(
            "fair-v3 uses the current shared benchmark arrival rule; "
            "paper-20260507 restores the checkpoint-era SRL_MPC arrival rule and "
            "requires the training/stateful seed strategy."
        ),
    )
    args = parser.parse_args()
    if args.seed_strategy is None:
        args.seed_strategy = (
            "training"
            if args.evaluation_protocol == PAPER_EVALUATION_PROTOCOL
            else "episode"
        )

    ckpt_base = Path(args.ckpt_dir) if args.ckpt_dir else DEFAULT_CKPT_BASE
    model_path, run_dir = resolve_model_path(args, ckpt_base)

    # Resolve config paths.
    #
    # With -s <scenario>:
    #   env.yaml        → scenarios/<name>/env.yaml  (test scenario)
    #   controller.yaml → checkpoint's snapshot      (match training-time
    #                                                  weights, debug flags,
    #                                                  neighbor_num, etc.)
    # Rationale: the policy was trained under specific controller settings
    # (ws_theta=0.01, cbf flags, adjust params). Using a scenario's
    # controller.yaml would change those and put the policy out-of-distribution.
    # Only env.yaml — the test-time world — should come from the scenario.
    #
    # Without -s: both yamls come from the checkpoint snapshot as before.
    if args.scenario:
        scenario_dir = SCENARIOS_DIR / args.scenario
        env_yaml = str(scenario_dir / "env.yaml")
        print(f"Using scenario env: {args.scenario}")

        ckpt_controller = run_dir / "config" / "controller.yaml" if run_dir is not None else None
        if ckpt_controller is not None and ckpt_controller.exists():
            controller_yaml = str(ckpt_controller)
            print(f"Using checkpoint controller: {ckpt_controller}")
        else:
            scenario_ctrl = scenario_dir / "controller.yaml"
            if scenario_ctrl.exists():
                controller_yaml = str(scenario_ctrl)
                print(f"WARNING: no checkpoint controller — falling back to scenario's: {scenario_ctrl}")
            else:
                controller_yaml = DEFAULT_CONTROLLER_YAML
                print(f"WARNING: no checkpoint controller — falling back to training default: {DEFAULT_CONTROLLER_YAML}")
    elif run_dir is not None:
        ckpt_controller = run_dir / "config" / "controller.yaml"
        ckpt_env = run_dir / "config" / "env.yaml"
        if ckpt_controller.exists() and ckpt_env.exists():
            controller_yaml = str(ckpt_controller)
            env_yaml = str(ckpt_env)
            print(f"Using checkpoint config: {run_dir / 'config'}")
        else:
            env_yaml = DEFAULT_ENV_YAML
            controller_yaml = DEFAULT_CONTROLLER_YAML
    else:
        env_yaml = DEFAULT_ENV_YAML
        controller_yaml = DEFAULT_CONTROLLER_YAML

    if args.controller_yaml is not None:
        controller_override = Path(args.controller_yaml).expanduser().resolve()
        if not controller_override.is_file():
            parser.error(
                f"--controller-yaml does not exist: {controller_override}"
            )
        controller_yaml = str(controller_override)
        print(f"Using explicit controller override: {controller_override}")

    # -n override: write a temp env.yaml with robot[0].number = args.num_robots
    if args.num_robots is not None:
        env_yaml = _override_robot_count(env_yaml, args.num_robots)
        print(f"Robot count override: n={args.num_robots} (temp env yaml: {env_yaml})")

    if args.num_obstacles is not None:
        env_yaml = _override_obstacle_count(env_yaml, args.num_obstacles)
        print(f"Robot count override: n={args.num_robots} (temp env yaml: {env_yaml})")

    if model_path is None:
        print(f"ERROR: No checkpoints found in {ckpt_base}/")
        print("Run training first: python -m srl_mpc.training.run_train")
    else:
        run_eval(model_path, args.episodes, args.max_steps,
                 env_yaml=env_yaml, controller_yaml=controller_yaml,
                 save_animation=args.save_animation, no_display=args.no_display,
                 quiet=args.quiet, seed=args.seed,
                 deterministic=args.deterministic,
                 seed_strategy=args.seed_strategy,
                 evaluation_protocol=args.evaluation_protocol,
                 first_success_animation_dir=args.save_first_success_animation,
                 live_report=args.live_report)
