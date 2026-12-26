"""Generate high-res MP4 animations of trained PPO policy for N episodes.

Mirrors `policy_eval.py`'s episode-runner exactly (load checkpoint → SRL_MPC
controller + PPO actor → SRL_MPC ego solve per step → ir-sim step) but turns on
`save_ani=True` and exports MP4 instead of streaming to a window.

Default: 2 episodes, 1920×1920 px frames at dpi=200, MP4 at 10 fps. Output
layout:

    scenario_animations/<timestamp>/
        episode_1/animation.mp4
        episode_2/animation.mp4

Usage:
    python -m srl_mpc.training.script.policy_eval_animation
    python -m srl_mpc.training.script.policy_eval_animation --episodes 4 --base-seed 200
    python -m srl_mpc.training.script.policy_eval_animation --best -s random_polygon
    python -m srl_mpc.training.script.policy_eval_animation --width 2560 --height 2560 --dpi 250 --fps 20

Knobs:
    --episodes N       : how many episodes to render (default 2).
    --base-seed S      : episode k uses seed S+k (default 100). Seed flows through to
                         irsim.make so the geometry rerolls per episode.
    --best             : load `ppo_best.pt` instead of the latest periodic snapshot.
    --model PATH       : override checkpoint path explicitly.
    --ckpt-dir DIR     : override the checkpoint dir lookup.
    -s SCENARIO        : use scenarios/<name>/env.yaml + the checkpoint's controller.
    --width / --height : MP4 frame pixel dimensions (default 1920×1920 — square fits
                         the 10×10 m random_polygon arena).
    --dpi N            : matplotlib dpi (default 200; combined with figure_pixels this
                         drives effective resolution and font crispness).
    --fps N            : MP4 frames per second (default 10; matches ir-sim's
                         step_time=0.1 s so playback is real-time).
    --max-steps N      : cap per-episode step count (default 500).
    --deterministic    : sample policy mode (TanhNormal mean) instead of stochastic
                         action samples — produces visually identical trajectories
                         across runs at fixed seed.
"""

import argparse
import math
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from tensordict import TensorDict
from torchrl.data import Bounded
from torchrl.envs.utils import ExplorationType, set_exploration_type

import irsim
from irsim.config.path_param import path_manager as pm

from srl_mpc.configure import Project_Root
from srl_mpc.srl_mpc import SRL_MPC
from srl_mpc.training.script.kinematics_utils import (
    align_mpc_arrival_thresholds,
    has_arrived,
)
from srl_mpc.training.script.policy import make_policy_and_critic

# Mirror the action-space clamps from env.py exactly.
WS_MIN, WS_MAX = 0.01, 1.0
WU_MIN, WU_MAX = 0.1, 10.0
SD_MIN, SD_MAX = 0.2, 1.0
WS_THETA_FIXED = 0.01

DEFAULT_ENV_YAML = str(Project_Root / "training" / "config" / "env.yaml")
DEFAULT_CONTROLLER_YAML = str(Project_Root / "training" / "config" / "controller.yaml")
SCENARIOS_DIR = Project_Root.parent / "scenarios"


def _hires_env_yaml(src_yaml: str, width: int, height: int, dpi: int,
                    num_robots: int | None = None) -> str:
    """Write a temp env.yaml with overrides for:
      - high-res frame capture: `world.plot.figure_pixels` + `saved_figure.dpi`
      - **fixed view**: disable `tight_layout` AND `bbox_inches='tight'` so
        every saved PNG has identical pixel dimensions and the world view
        doesn't drift step-to-step. Without this, ir-sim's default
        `bbox_inches='tight'` (env_plot.py:55) crops each frame to its
        visible-artist bbox; that bbox shifts as trajectories grow and
        robot text labels move, producing the "view drift" the user sees
        in dense scenarios.
      - density: `robot[0].number = num_robots` (if provided)

    ir-sim's EnvPlot reads these overrides at constructor time (env_plot.py
    `__init__` and `_init_plot`), so injecting via YAML is the cleanest path.
    """
    with open(src_yaml) as f:
        cfg = yaml.safe_load(f) or {}
    world = cfg.setdefault("world", {})
    plot = world.setdefault("plot", {})
    plot["figure_pixels"] = [int(width), int(height)]
    plot["tight"] = False                # disable fig.tight_layout() at init
    saved = plot.setdefault("saved_figure", {})
    saved["dpi"] = int(dpi)
    saved["bbox_inches"] = None          # ← the key fix; was implicit 'tight'
    if num_robots is not None and cfg.get("robot"):
        cfg["robot"][0]["number"] = int(num_robots)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    return tmp.name


# --------------------------------------------------------------------------- #
# Per-frame title overlay (mirrors policy_eval.py's focus-robot title)
# --------------------------------------------------------------------------- #
def _draw_title_overlay(ir_env, controller, n_robots, arrived, collided,
                        step: int, step_time: float):
    """Set the figure title to: 'R{i}: t={sim_time}s  wp=… wu=… sd=…'

    Picks `focus_idx` the same way `policy_eval.py` does — first stalled
    moving robot (|v| < 0.1), else first not-yet-done robot. Adds the
    simulation time `t = step · step_time` so each frame shows when in the
    episode it was captured.
    """
    focus_idx = None
    for i in range(n_robots):
        if arrived[i] or collided[i]:
            continue
        if abs(controller.robots[i].cur_vel_array[0, 0]) < 0.1:
            focus_idx = i
            break
    if focus_idx is None:
        for i in range(n_robots):
            if not arrived[i] and not collided[i]:
                focus_idx = i
                break

    sim_time = step * step_time
    n_arrived = sum(arrived)
    if focus_idx is not None:
        r = controller.robots[focus_idx]
        ir_env.set_title(
            f"R{focus_idx}: t={sim_time:.1f}s  "
            f"wp={r.ws_pos:.2f} wu={r.wu:.1f} sd={r.safety_distance:.2f}  "
            f"({n_arrived}/{n_robots} arrived)"
        )
    else:
        ir_env.set_title(
            f"t={sim_time:.1f}s  ({n_arrived}/{n_robots} arrived)"
        )


def _compose_mp4_from_pngs(frames_dir: Path, mp4_path: Path, fps: int) -> None:
    """Build an MP4 from the per-step PNGs ir-sim flushed to `frames_dir`.

    Why this exists instead of `ir_env.end(suffix='.mp4', ...)`:
    matplotlib + tight_layout produces frames of slightly different pixel
    dimensions when title text length changes between steps (e.g. "R0:..."
    vs "R12: ..." or "(0/25 arrived)" vs "(15/25 arrived)"). ir-sim's
    save_animate streams the raw PNGs to imageio's ffmpeg writer, which
    rejects mixed sizes ("All images in a movie should have same size").

    Fix: read all PNGs, find the max (W, H), round up to the next
    multiple of 16 (codec compatibility), then pad each frame to that
    common size with white pixels (top-left aligned). All writer.append_data
    calls now see identically-shaped arrays.
    """
    pngs = sorted(frames_dir.glob("*.png"))
    if not pngs:
        raise RuntimeError(f"no PNGs found under {frames_dir}")

    max_h = max_w = 0
    for p in pngs:
        arr = imageio.imread(str(p))
        h, w = arr.shape[:2]
        max_h = max(max_h, h)
        max_w = max(max_w, w)

    # Round up to the next multiple of 16 so libx264 / yuv420p don't
    # silently resize a single frame and re-introduce the mismatch.
    target_h = ((max_h + 15) // 16) * 16
    target_w = ((max_w + 15) // 16) * 16

    with imageio.get_writer(
        str(mp4_path), fps=fps, macro_block_size=1
    ) as writer:
        for p in pngs:
            arr = imageio.imread(str(p))
            h, w = arr.shape[:2]
            pad_h = target_h - h
            pad_w = target_w - w
            if pad_h > 0 or pad_w > 0:
                if arr.ndim == 3:
                    pad_spec = ((0, pad_h), (0, pad_w), (0, 0))
                else:
                    pad_spec = ((0, pad_h), (0, pad_w))
                arr = np.pad(arr, pad_spec, constant_values=255)
            writer.append_data(arr)


def _build_policy(controller, n_robots, dev):
    """Construct the actor network with dims derived from the controller —
    must match env.py's IRSimEnv shape exactly."""
    _r = controller.robots[0]
    mu_dim = 3 * _r.neighbor_num * _r.T
    context_dim = 4   # [lin_vel, ws_pos, wu, safety_distance]
    obs_dim = mu_dim + context_dim
    act_dim = 3       # (Δws_pos, Δwu, Δsafety_distance)

    class _Spec:
        pass

    spec = _Spec()
    spec._obs_dim = obs_dim
    spec._mu_dim = mu_dim
    spec._context_dim = context_dim
    spec.neighbor_num = _r.neighbor_num
    spec.T = _r.T
    spec.device = dev
    spec.action_spec = Bounded(
        low=torch.tensor([[-0.5, -0.5, -0.1]]).expand(n_robots, act_dim),
        high=torch.tensor([[0.5, 0.5, 0.1]]).expand(n_robots, act_dim),
        shape=(n_robots, act_dim),
        dtype=torch.float32,
    )
    policy, _ = make_policy_and_critic(spec, device=dev)
    return policy


def _get_obs(controller, n_robots, dev):
    """Mirror IRSimEnv._get_obs / policy_eval.get_obs exactly. 4-dim self_obs
    + 75-dim ν per robot."""
    rows = []
    for i in range(n_robots):
        robot = controller.robots[i]
        mu_dir = robot.sort_mu                       # (2, K*T)
        mu_dist = robot.sort_dist_all                # (K*T,)
        mu = np.vstack([mu_dir, mu_dist.reshape(1, -1)]).flatten()  # (3*K*T,)

        lin_vel = float(robot.cur_vel_array[0, 0])
        self_obs = np.array([
            lin_vel,
            robot.ws_pos,
            robot.wu,
            robot.safety_distance,
        ])
        rows.append(np.concatenate([self_obs, mu]))
    return torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)


def _resolve_checkpoint(model: str | None, ckpt_dir: str | None,
                        use_best: bool) -> Path:
    """Pick which .pt to load. Mirrors policy_eval.py's resolution order:
    --model > --ckpt-dir > newest run under saved_checkpoints > newest under checkpoints.
    """
    if model:
        p = Path(model).expanduser().resolve()
        if not p.exists():
            sys.exit(f"ERROR: --model not found: {p}")
        return p

    if ckpt_dir:
        d = Path(ckpt_dir).expanduser().resolve()
    else:
        # Look for newest run under saved_checkpoints, fall back to checkpoints.
        for parent in ("saved_checkpoints", "checkpoints"):
            base = Project_Root.parent / parent
            if not base.exists():
                continue
            runs = [p for p in base.iterdir() if p.is_dir()]
            if runs:
                d = max(runs, key=lambda p: p.stat().st_mtime)
                break
        else:
            sys.exit("ERROR: no checkpoint dir found under saved_checkpoints/ or checkpoints/")

    if use_best:
        for name in ("ppo_best.pt", "ppo_final.pt"):
            p = d / name
            if p.exists():
                return p
        sys.exit(f"ERROR: --best requested but no ppo_best.pt or ppo_final.pt under {d}")

    # Otherwise pick the newest periodic snapshot.
    candidates = sorted(d.glob("ppo_batch_*.pt"),
                        key=lambda p: int(p.stem.split("_")[-1]))
    if not candidates:
        for name in ("ppo_final.pt", "ppo_best.pt"):
            p = d / name
            if p.exists():
                return p
        sys.exit(f"ERROR: no ppo_batch_*.pt / ppo_final.pt / ppo_best.pt under {d}")
    return candidates[-1]


def _resolve_controller_yaml(scenario: str | None, ckpt_dir: Path | None) -> str:
    """Same convention as policy_eval.py: with -s, env.yaml comes from the
    scenario but controller.yaml comes from the checkpoint's snapshot
    (preserves the controller config the policy was trained with)."""
    if ckpt_dir is not None:
        ck_ctrl = ckpt_dir / "config" / "controller.yaml"
        if ck_ctrl.exists():
            return str(ck_ctrl)
    if scenario is not None:
        scn = SCENARIOS_DIR / scenario / "controller.yaml"
        if scn.exists():
            return str(scn)
    return DEFAULT_CONTROLLER_YAML


def _resolve_env_yaml(scenario: str | None) -> str:
    if scenario is None:
        return DEFAULT_ENV_YAML
    p = SCENARIOS_DIR / scenario / "env.yaml"
    if not p.exists():
        sys.exit(f"ERROR: scenario env.yaml not found: {p}")
    return str(p)


# --------------------------------------------------------------------------- #
# Episode runner — mirrors policy_eval.py's per-step loop, plus save_ani.
# --------------------------------------------------------------------------- #
def _run_one_episode(
    ep_idx: int, num_robots: int, seed: int,
    *,
    out_dir: Path,
    env_yaml: str,
    controller_yaml: str,
    model_path: str,
    max_steps: int,
    deterministic: bool,
    display: bool,
    fps: int,
    quiet: bool,
):
    """Run one episode under save_ani=True, then export MP4 via env.end().

    The MP4 lands at `out_dir/ani_srl_mpc_ep{ep_idx+1}_num{num_robots}.mp4`.
    Per-frame PNGs are buffered in a per-episode subdir and cleaned up
    after the MP4 encoder runs.
    """
    ep_tag = f"ep{ep_idx + 1}_num{num_robots}"
    frames_dir = out_dir / f"frames_{ep_tag}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n=== ep {ep_idx + 1}, n_robots={num_robots}, seed={seed} ===")
    print(f"  frame buffer : {frames_dir}")

    # `save_ani=True` flushes a PNG per render() call independently of
    # `display` (env_base.render() — display only controls plt.pause()).
    # Default display=False for headless / batch rendering. Pass
    # --show-window to bring up the live figure during recording.
    ir_env = irsim.make(env_yaml, display=display, save_ani=True, seed=seed)

    # Override ir-sim's animation paths AFTER irsim.make rebuilds PathManager.
    # See generate_scenario_figures.py for the same trap (mutating before
    # bind() is wiped). `pm` proxy routes to the env's bound singleton.
    # Frames go to a per-episode subdir; the final MP4 lands in `out_dir`
    # with the `ani_srl_mpc_ep{N}_num{M}.mp4` naming pattern via env.end's
    # `ani_name=...` arg below.
    pm.ani_buffer_path = str(frames_dir)
    pm.ani_path = str(out_dir)

    # Lock the axes to the world's [0, W] × [0, H] range. _init_plot does
    # this once at construction time, but make it explicit here so the
    # view stays fixed even if ir-sim changes its render-time logic.
    # Combined with bbox_inches=None (set in _hires_env_yaml), this keeps
    # the world view fixed and every PNG at identical pixel dimensions.
    ep = ir_env._env_plot
    ep.ax.set_xlim(ir_env._world.x_range)
    ep.ax.set_ylim(ir_env._world.y_range)
    ep.ax.set_aspect("equal")

    n_robots = len(ir_env.robot_list)
    step_time = float(ir_env._world.step_time)  # seconds per simulator tick
    obstacles = [
        o for o in getattr(ir_env, "obstacle_list", [])
        if getattr(o, "kinematics", None)
    ]
    peers = list(ir_env.robot_list) + obstacles
    controller = SRL_MPC.init_from_yaml(peers, controller_yaml)
    align_mpc_arrival_thresholds(controller, peers)
    for i in range(n_robots):
        controller.set_adjust_params(i, ws_theta=WS_THETA_FIXED)

    dev = torch.device("cpu")
    policy = _build_policy(controller, n_robots, dev)
    state_dict = torch.load(model_path, map_location=dev, weights_only=True)
    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as e:
        print(
            "ERROR: cannot load checkpoint — architecture mismatch.\n"
            "The saved model was likely trained with a different network "
            "(different context_dim, mu_feat_dim, hidden_dim, or action_dim).\n"
            f"\n{e}"
        )
        ir_env.close()
        return False
    policy.eval()

    # Warm-up solve so sort_mu / sort_dist_all are populated for the first obs.
    states = [r.state for r in ir_env.robot_list] + [o.state for o in obstacles]
    controller(states)

    arrived = [False] * n_robots
    collided = [False] * n_robots
    explore_type = ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM

    with torch.no_grad(), set_exploration_type(explore_type):
        for step in range(max_steps):
            obs = _get_obs(controller, n_robots, dev)
            td_in = TensorDict({"observation": obs}, batch_size=[n_robots], device=dev)
            td_out = policy(td_in)
            action = td_out["action"]   # (n_robots, 3)

            for i in range(n_robots):
                if arrived[i] or collided[i]:
                    continue
                robot = controller.robots[i]
                ws_pos = float(np.clip(robot.ws_pos + action[i, 0].item(), WS_MIN, WS_MAX))
                wu = float(np.clip(robot.wu + action[i, 1].item(), WU_MIN, WU_MAX))
                sd = float(np.clip(
                    robot.safety_distance + action[i, 2].item(), SD_MIN, SD_MAX
                ))
                controller.set_adjust_params(i, ws_pos=ws_pos, wu=wu, safety_distance=sd)

            states = [r.state for r in ir_env.robot_list] + [o.state for o in obstacles]
            controller.robots.check_arrive(states)
            if controller.update_ipath:
                controller.update_robots_ipath_from_current_state()

            _, receding_action_list = controller.solver(states)
            actions_mpc = [a[:, 0:1] for a in receding_action_list[:n_robots]]

            for i in range(n_robots):
                if arrived[i] or collided[i]:
                    actions_mpc[i] = np.zeros_like(actions_mpc[i])

            # Set title before render so the saved frame carries the overlay.
            _draw_title_overlay(ir_env, controller, n_robots,
                                arrived, collided, step, step_time)

            # Render BEFORE step so each saved frame matches the state used for
            # planning. save_ani=True flushes a PNG to pm.ani_buffer_path.
            ir_env.render()
            ir_env.step(actions_mpc)

            post_states = [r.state for r in ir_env.robot_list] + [o.state for o in obstacles]
            controller.robots.check_arrive(post_states)
            post_arrive = [
                has_arrived(robot) for robot in ir_env.robot_list
            ]

            new_collision_this_step = False
            for i in range(n_robots):
                if arrived[i] or collided[i]:
                    continue
                if post_arrive[i]:
                    arrived[i] = True
                    if not quiet:
                        print(f"  [step {step+1}] Robot {i} arrived")
                elif ir_env.robot_list[i].collision:
                    collided[i] = True
                    new_collision_this_step = True
                    if not quiet:
                        print(f"  [step {step+1}] Robot {i} collided")

            # Render the post-step state if a collision just fired so the MP4
            # captures the contact frame (not the frame just before).
            if new_collision_this_step:
                try:
                    ir_env.render()
                except Exception:
                    pass

            if any(collided) or all(a or c for a, c in zip(arrived, collided)):
                break

    n_arrived = sum(arrived)
    n_collided = sum(collided)
    n_timeout = n_robots - n_arrived - n_collided
    print(
        f"  → done in {step + 1} steps: "
        f"{n_arrived}/{n_robots} arrived, "
        f"{n_collided} collided, {n_timeout} timeout"
    )

    # Export MP4 ourselves (don't trust ir-sim's save_animate). matplotlib
    # produces frames of slightly different pixel sizes when title text
    # length changes step-to-step, and ir-sim streams those raw to ffmpeg
    # which rejects mixed sizes. _compose_mp4_from_pngs pads every frame
    # to a common (W, H) rounded to the next multiple of 16.
    ani_name = f"ani_srl_mpc_{ep_tag}"   # → ani_srl_mpc_ep1_num15.mp4 etc.
    mp4_path = out_dir / f"{ani_name}.mp4"
    try:
        _compose_mp4_from_pngs(frames_dir, mp4_path, fps=fps)
    except Exception as e:
        print(f"  WARNING: MP4 composition failed: {e}")

    # Tear down ir-sim's plot/keyboard state without re-running save_animate.
    ir_env.save_ani = False
    ir_env.end(rm_fig_path=False, ending_time=0.0)

    # Clean up the per-frame PNG buffer ourselves.
    if frames_dir.exists():
        shutil.rmtree(frames_dir, ignore_errors=True)

    if mp4_path.exists():
        size_mb = mp4_path.stat().st_size / (1024 * 1024)
        print(f"  saved MP4 → {mp4_path}  ({size_mb:.1f} MB)")
    else:
        print(f"  WARNING: expected {mp4_path} but it was not produced")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Render PPO policy rollouts to high-res MP4 animations."
    )
    parser.add_argument("--episodes", type=int, default=2,
                        help="Episodes per density (default: 2). With "
                             "--num-robots [10, 15, 20, 25] this gives "
                             "4 × 2 = 8 MP4s by default.")
    parser.add_argument("--num-robots", "-n", type=int, nargs="+",
                        default=[10, 15, 20, 25],
                        help="Robot-count grid (default: 10 15 20 25). "
                             "One MP4 per (num_robots × episode) pair.")
    parser.add_argument("--base-seed", type=int, default=100,
                        help="Within each density, episode k uses "
                             "seed=base_seed + k (default: 100). Geometry "
                             "rerolls per episode via irsim.make's seed.")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Per-episode step cap (default: 500).")
    parser.add_argument("-s", "--scenario", type=str, default=None,
                        help="Scenario name → uses scenarios/<name>/env.yaml + "
                             "the checkpoint's controller.yaml snapshot.")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to a specific .pt checkpoint to load.")
    parser.add_argument("--ckpt-dir", type=str, default=None,
                        help="Specific run dir under saved_checkpoints/ or "
                             "checkpoints/. Default: newest run.")
    parser.add_argument("--best", action="store_true",
                        help="Load ppo_best.pt instead of newest periodic.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use TanhNormal mode (most-likely action) instead "
                             "of stochastic samples.")
    parser.add_argument("-o", "--out-dir", type=str, default=None,
                        help="Output dir (default: scenario_animations/<timestamp>/).")
    parser.add_argument("--width", type=int, default=1920,
                        help="Frame width in pixels (default: 1920).")
    parser.add_argument("--height", type=int, default=1920,
                        help="Frame height in pixels (default: 1920 — square "
                             "matches the 10×10 m random_polygon arena).")
    parser.add_argument("--dpi", type=int, default=200,
                        help="matplotlib DPI (default: 200). Higher = crisper "
                             "fonts and lines but bigger files.")
    parser.add_argument("--fps", type=int, default=10,
                        help="MP4 frames per second (default: 10 — matches "
                             "ir-sim's step_time=0.1 s for real-time playback).")
    parser.add_argument("--show-window", action="store_true",
                        help="Show the live matplotlib window during recording. "
                             "Default: headless (display=False). Frames are "
                             "saved either way; the window only adds plt.pause() "
                             "calls so you can watch playback in real time.")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()

    # Resolve checkpoint + matching controller / env YAMLs.
    model_path = _resolve_checkpoint(args.model, args.ckpt_dir, args.best)
    ckpt_run_dir = model_path.parent
    controller_yaml = _resolve_controller_yaml(args.scenario, ckpt_run_dir)
    env_yaml_src = _resolve_env_yaml(args.scenario)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir).expanduser().resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Project_Root.parent / "scenario_animations" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    total_runs = len(args.num_robots) * args.episodes
    print("=" * 55)
    print("PPO Policy → high-res MP4 animation")
    print("=" * 55)
    print(f"  model            : {model_path}")
    print(f"  controller yaml  : {controller_yaml}")
    print(f"  env yaml (src)   : {env_yaml_src}")
    print(f"  num-robots grid  : {args.num_robots}")
    print(f"  episodes/density : {args.episodes}  (total {total_runs} MP4s)")
    print(f"  base-seed        : {args.base_seed}  "
          f"(seed=base_seed + episode_idx within each density)")
    print(f"  resolution       : {args.width} × {args.height} px @ dpi={args.dpi}")
    print(f"  fps              : {args.fps}")
    print(f"  output dir       : {out_dir}")
    print(f"  exploration mode : "
          f"{'DETERMINISTIC (mode of TanhNormal)' if args.deterministic else 'STOCHASTIC (sample)'}")
    print(f"  display window   : "
          f"{'YES (--show-window)' if args.show_window else 'NO (headless, default)'}")
    print("=" * 55)

    n_done = 0
    for n_robots in args.num_robots:
        # Each density needs its own temp env.yaml (high-res overrides +
        # robot[0].number = n_robots). Created once per density and reused
        # across that density's episodes.
        env_yaml = _hires_env_yaml(
            env_yaml_src, args.width, args.height, args.dpi,
            num_robots=n_robots,
        )
        for k in range(args.episodes):
            ok = _run_one_episode(
                ep_idx=k, num_robots=n_robots,
                seed=args.base_seed + k,
                out_dir=out_dir,
                env_yaml=env_yaml,
                controller_yaml=controller_yaml,
                model_path=str(model_path),
                max_steps=args.max_steps,
                deterministic=args.deterministic,
                display=args.show_window,
                fps=args.fps,
                quiet=args.quiet,
            )
            if ok:
                n_done += 1

    print(f"\nDone. {n_done}/{total_runs} animations saved under {out_dir}")


if __name__ == "__main__":
    main()
