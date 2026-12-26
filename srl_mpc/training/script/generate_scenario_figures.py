"""Generate per-frame scenario images for paper figures.

Loads a saved RL-MPC checkpoint and runs N episodes (default: 2) with
different seeds — the env's `random` distribution rerolls between seeds
so each episode draws a fresh start/goal layout. For each episode, the
script saves:

  - Per-frame PNG renders (one per simulator step) under
    `<out_dir>/episode_<i>/frames/`.
  - The compiled GIF animation at `<out_dir>/episode_<i>/animation.gif`.

The script reuses the same model/scenario resolution logic as
`policy_eval.py` (`--model`, `--best`, `--ckpt-dir`, `-s scenario`), and
the same per-step controller / policy / render flow as `policy_eval.py`'s
inner loop, so figures are visually identical to what `policy_eval.py`
would render — just persisted on disk rather than streamed to a window.

Usage:
    python -m srl_mpc.training.script.generate_scenario_figures
    python -m srl_mpc.training.script.generate_scenario_figures --best
    python -m srl_mpc.training.script.generate_scenario_figures --model checkpoints/<run>/ppo_best.pt
    python -m srl_mpc.training.script.generate_scenario_figures -s random_polygon
    python -m srl_mpc.training.script.generate_scenario_figures --episodes 2 --max-steps 300
    python -m srl_mpc.training.script.generate_scenario_figures --base-seed 200 --out-dir paper_figures/
"""

import argparse
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Bounded
from torchrl.envs.utils import ExplorationType, set_exploration_type

import irsim
# IMPORTANT: import the proxy *instance* (`path_manager`), not the module.
# `env_plot.py` does `from irsim.config.path_param import path_manager as pm`
# and reads `pm.ani_buffer_path` at frame-write time via that proxy. Mutating
# attributes on the module object would have no effect on what the renderer
# sees — they have to be set on the proxy so `__setattr__` updates the
# current PathManager singleton.
from irsim.config.path_param import path_manager as pm

from srl_mpc.configure import Project_Root
from srl_mpc.srl_mpc import SRL_MPC
from srl_mpc.training.script.policy import make_policy_and_critic

# Reuse policy_eval's checkpoint / scenario resolution helpers so this
# script follows the exact same conventions for picking a model and
# matching it with its training-time controller.yaml.
from srl_mpc.training.script.policy_eval import (
    DEFAULT_CKPT_BASE,
    DEFAULT_CONTROLLER_YAML,
    DEFAULT_ENV_YAML,
    SCENARIOS_DIR,
    resolve_model_path,
)

# Parameter clamps — must match env.py and policy_eval.py exactly so the
# same delta semantics apply at figure-generation time.
WS_MIN, WS_MAX = 0.01, 1.0
WU_MIN, WU_MAX = 0.1, 10.0
SD_MIN, SD_MAX = 0.2, 1.0
WS_THETA_FIXED = 0.01


def _build_policy(controller, n_robots, dev):
    """Construct the actor network with dims derived from the controller."""
    _r = controller.robots[0]
    mu_dim = 3 * _r.neighbor_num * _r.T
    context_dim = 4   # MUST match env.py: [lin_vel, ws_pos, wu, safety_distance]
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


def _draw_focus_overlay(ir_env, controller, n_robots, arrived, collided):
    """Replicate policy_eval's per-frame overlay: title with focused robot's
    weights, plus its reference path (green dashed) and MPC nominal path
    (red solid). Visual parity with `policy_eval.py --no-display=False`."""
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

    if focus_idx is not None:
        r = controller.robots[focus_idx]
        ir_env.set_title(
            f"R{focus_idx}: wp={r.ws_pos:.2f} wu={r.wu:.1f} "
            f"sd={r.safety_distance:.2f}"
        )

    ax = ir_env._env_plot.ax if hasattr(ir_env, "_env_plot") else None
    if ax is None:
        return

    # Wipe previous overlay artists so they don't accumulate across frames.
    for attr in ("_ref_path_line", "_mpc_path_line"):
        obj = getattr(ir_env, attr, None)
        if obj is not None:
            obj.remove()
            setattr(ir_env, attr, None)

    if focus_idx is not None:
        fr = controller.robots[focus_idx]
        ref_path = fr.ref_s[:2, :]
        ir_env._ref_path_line = ax.plot(
            ref_path[0], ref_path[1], "g--", linewidth=1.5, zorder=9
        )[0]
        mpc_path = fr.nom_s[:2, :]
        ir_env._mpc_path_line = ax.plot(
            mpc_path[0], mpc_path[1], "r-", linewidth=1.5, zorder=9
        )[0]


def run_one_episode(
    *,
    ep_idx: int,
    seed: int,
    out_dir: Path,
    env_yaml: str,
    controller_yaml: str,
    model_path: str,
    max_steps: int,
    deterministic: bool,
    quiet: bool,
    display: bool = False,
    highlight: list[int] | None = None,
    highlight_color: str | list[str] = "red",
):
    """Run a single episode with frames + GIF written under
    `out_dir / "episode_{ep_idx}/"`. The geometry is randomized by
    `seed` (forwarded to `irsim.make`)."""
    ep_dir = out_dir / f"episode_{ep_idx}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Per-episode reseed so PyTorch / NumPy RNG also reroll. `irsim.make(seed=...)`
    # handles ir-sim's own RNG.
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n=== Episode {ep_idx + 1} (seed={seed}) ===")
    print(f"  output dir : {ep_dir}")

    # Default headless: `save_ani=True` flushes a PNG to ani_buffer_path on
    # every render() call regardless of `display`, so the figure pipeline
    # is unaffected. `display=True` only adds plt.pause() between frames,
    # which slows rendering and pops a window on macOS. Pass --show-window
    # to opt back in if you want to watch live.
    ir_env = irsim.make(env_yaml, display=display, save_ani=True, seed=seed)

    # Optional: paint specific robots so they stand out in the rendered
    # frames (e.g. for paper figures showing a stuck pair). This must land
    # BEFORE the first render() / step() call so the patch is initialized
    # with the new color. `highlight_color` can be a single string (applied
    # to every highlighted robot) or a list with one color per highlight
    # index; shorter lists cycle.
    if highlight:
        if isinstance(highlight_color, str):
            colors = [highlight_color] * len(highlight)
        else:
            colors = [highlight_color[k % len(highlight_color)]
                      for k in range(len(highlight))]
        for ridx, col in zip(highlight, colors):
            if 0 <= ridx < len(ir_env.robot_list):
                r = ir_env.robot_list[ridx]
                r.color = col
                # ir-sim's `EnvPlot._init_plot` (called inside irsim.make)
                # already created `object_patch` with the pre-override
                # color, so the FIRST saved frame would still show green
                # for the highlighted robot. Force the existing patch's
                # facecolor here too — subsequent steps reuse this color
                # via `r.color`, but the very first frame needs an explicit
                # patch update.
                patch = getattr(r, "object_patch", None)
                if patch is not None and hasattr(patch, "set_facecolor"):
                    patch.set_facecolor(col)

    # Override ir-sim's animation paths AFTER `irsim.make` — `EnvBase.__init__`
    # constructs a fresh `PathManager()` and calls `path_param.bind(...)` to
    # replace the proxy's `_current`, wiping any pre-make mutations. The
    # mutation has to land AFTER bind() but BEFORE the first render() call
    # writes a PNG to the buffer dir. `pm` here is the proxy → routes to
    # the env's freshly-bound PathManager singleton.
    pm.ani_buffer_path = str(ep_dir / "frames")
    pm.ani_path = str(ep_dir)
    n_robots = len(ir_env.robot_list)
    obstacles = [
        o for o in getattr(ir_env, "obstacle_list", [])
        if getattr(o, "kinematics", None)
    ]
    n_obstacles = len(obstacles)
    peers = list(ir_env.robot_list) + obstacles
    controller = SRL_MPC.init_from_yaml(peers, controller_yaml)
    if n_obstacles:
        print(f"  +{n_obstacles} kinematic obstacle(s) attached as SRL_MPC peers")

    for i in range(n_robots):
        controller.set_adjust_params(i, ws_theta=WS_THETA_FIXED)

    dev = torch.device("cpu")
    policy = _build_policy(controller, n_robots, dev)
    state_dict = torch.load(model_path, map_location=dev, weights_only=True)
    try:
        policy.load_state_dict(state_dict)
    except RuntimeError as e:
        print(
            "ERROR: Cannot load checkpoint — architecture mismatch.\n"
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

    # Per-step adaptive-parameter log: one row per (step, robot) so the
    # downstream plot/analysis can see how each robot's (ws_pos, wu,
    # safety_distance) is being tuned by the policy across the episode.
    # Long format keeps it pandas-friendly. The `status` column captures
    # whether the robot was actively being driven that step or already
    # arrived/collided (the params are still readable but unchanged).
    params_log: list[tuple] = []

    with torch.no_grad(), set_exploration_type(explore_type):
        for step in range(max_steps):
            obs = _get_obs(controller, n_robots, dev)
            td_in = TensorDict({"observation": obs}, batch_size=[n_robots], device=dev)
            td_out = policy(td_in)
            action = td_out["action"]   # (n_robots, 3)

            # Apply policy deltas to active robots.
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

            # Log post-update params for ALL robots — this is the snapshot
            # the QP will solve against this step. We also pull each robot's
            # current (x, y) and forward speed so downstream analysis can
            # detect stuck-pair / close-proximity events without re-running
            # the rollout.
            for i in range(n_robots):
                r = controller.robots[i]
                if arrived[i]:
                    status = "arrived"
                elif collided[i]:
                    status = "collided"
                else:
                    status = "active"
                rb = ir_env.robot_list[i]
                st = np.asarray(rb.state).flatten()
                px, py = float(st[0]), float(st[1])
                v_lin = float(rb.cur_vel_array[0, 0]) if hasattr(rb, "cur_vel_array") else 0.0
                params_log.append(
                    (step, i, r.ws_pos, r.wu, r.safety_distance, px, py, v_lin, status)
                )

            # Pre-step controller bookkeeping + solve (mirrors policy_eval.py).
            states = [r.state for r in ir_env.robot_list] + [o.state for o in obstacles]
            controller.robots.check_arrive(states)
            if controller.update_ipath:
                controller.update_robots_ipath_from_current_state()

            _, receding_action_list = controller.solver(states)
            actions_mpc = [a[:, 0:1] for a in receding_action_list[:n_robots]]

            for i in range(n_robots):
                if arrived[i] or collided[i]:
                    actions_mpc[i] = np.zeros_like(actions_mpc[i])

            # Render BEFORE step so the drawn robot and ref path are
            # consistent (both at state_k). save_ani=True flushes a PNG
            # to pm.ani_buffer_path on every render() call.
            _draw_focus_overlay(ir_env, controller, n_robots, arrived, collided)
            ir_env.render()
            ir_env.step(actions_mpc)

            # Post-step arrival re-check (avoids brief-tangent-misclassification
            # at the arrival moment — see policy_eval.py for full rationale).
            post_states = [r.state for r in ir_env.robot_list] + [o.state for o in obstacles]
            controller.robots.check_arrive(post_states)
            post_arrive = [r.arrive for r in controller.robots[:n_robots]]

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

            # If a collision just fired, render the post-step frame so the
            # last saved PNG actually shows the contact (otherwise the GIF
            # ends one frame before the visible overlap).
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

    # Build GIF and KEEP the per-frame PNG buffer (rm_fig_path=False).
    # `ending_time=0.5` shortens the trailing display pause so multi-episode
    # runs aren't bottlenecked on the last-frame hold.
    ir_env.end(rm_fig_path=False, ani_name="animation", ending_time=0.5)

    # Save the adaptive-parameter log as TSV (pandas: read_csv(p, sep='\t')).
    params_path = ep_dir / "params.tsv"
    with open(params_path, "w") as f:
        f.write("step\trobot\tws_pos\twu\tsafety_distance\tx\ty\tv_lin\tstatus\n")
        for st, ri, ws, wu, sd, px, py, vl, status in params_log:
            f.write(
                f"{st}\t{ri}\t{ws:.6f}\t{wu:.6f}\t{sd:.6f}\t"
                f"{px:.6f}\t{py:.6f}\t{vl:.6f}\t{status}\n"
            )

    n_frames = sum(1 for _ in (ep_dir / "frames").glob("*.png")) \
        if (ep_dir / "frames").exists() else 0
    print(f"  saved: {n_frames} frame(s) → {ep_dir/'frames'}")
    print(f"         GIF                → {ep_dir/'animation.gif'}")
    print(f"         params             → {params_path}  ({len(params_log)} rows)")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate per-frame scenario figures by running a saved "
                    "RL-MPC policy for N episodes."
    )
    parser.add_argument("--model", type=str, default=None,
                        help="Path to a specific .pt checkpoint")
    parser.add_argument("--best", action="store_true",
                        help="Use ppo_best.pt under the resolved run dir "
                             "(otherwise picks the latest ppo_batch_*.pt / ppo_final.pt)")
    parser.add_argument("-c", "--ckpt-dir", type=str, default=None,
                        help="Checkpoint base directory (default: <repo>/checkpoints/). "
                             "Accepts either a base of timestamped runs or a specific run folder.")
    parser.add_argument("-s", "--scenario", type=str, default=None,
                        help="Scenario name under scenarios/. If unset, uses the "
                             "checkpoint's own snapshot config (env.yaml + controller.yaml).")
    parser.add_argument("--episodes", type=int, default=2,
                        help="Number of episodes to render (default: 2). Each uses a "
                             "different seed so geometry rerolls.")
    parser.add_argument("--base-seed", type=int, default=100,
                        help="Seed for episode 0; episode k uses base_seed + k.")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max simulator steps per episode (default: 500).")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use the mode of TanhNormal instead of sampling.")
    parser.add_argument("-n", "--num-robots", type=int, default=None,
                        help="Override env.yaml's robot[0].number for density studies.")
    parser.add_argument("-o", "--out-dir", type=str, default=None,
                        help="Output directory (default: <repo>/scenario_figures/<timestamp>/).")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress per-step arrival/collision logs.")
    parser.add_argument("--show-window", action="store_true",
                        help="Show the live matplotlib window during rendering. "
                             "Default is headless — frames + GIF + params.tsv "
                             "are saved either way; the window only adds "
                             "plt.pause() calls so you can watch playback.")
    parser.add_argument("--highlight", type=int, nargs="+", default=None,
                        help="Robot indices to paint in --highlight-color "
                             "(red by default). Useful for paper figures that "
                             "track a specific pair (e.g. --highlight 6 16).")
    parser.add_argument("--highlight-color", type=str, nargs="+", default=["red"],
                        help="matplotlib color name(s) for --highlight robots. "
                             "Pass one color (applied to all) or one per robot "
                             "(e.g. --highlight 6 16 --highlight-color red blue). "
                             "Default: red.")
    args = parser.parse_args()

    # Resolve checkpoint.
    ckpt_base = Path(args.ckpt_dir) if args.ckpt_dir else DEFAULT_CKPT_BASE
    model_path, run_dir = resolve_model_path(args, ckpt_base)
    if model_path is None:
        print(f"ERROR: No checkpoints found in {ckpt_base}/ "
              f"(also tried `{ckpt_base}/<latest_run>/ppo_*.pt`)")
        return 1

    # Resolve env / controller YAML, mirroring policy_eval.py's priority:
    #  -s scenario : env from scenarios/<name>/, controller from checkpoint snapshot
    #  no -s       : both from checkpoint snapshot
    #  fallback    : training/config defaults.
    if args.scenario:
        scen = SCENARIOS_DIR / args.scenario
        env_yaml = str(scen / "env.yaml")
        ckpt_ctrl = run_dir / "config" / "controller.yaml" if run_dir is not None else None
        if ckpt_ctrl and ckpt_ctrl.exists():
            controller_yaml = str(ckpt_ctrl)
        else:
            scen_ctrl = scen / "controller.yaml"
            controller_yaml = str(scen_ctrl) if scen_ctrl.exists() else DEFAULT_CONTROLLER_YAML
        print(f"Scenario: {args.scenario}")
    elif run_dir is not None:
        ckpt_env = run_dir / "config" / "env.yaml"
        ckpt_ctrl = run_dir / "config" / "controller.yaml"
        if ckpt_env.exists() and ckpt_ctrl.exists():
            env_yaml = str(ckpt_env)
            controller_yaml = str(ckpt_ctrl)
            print(f"Using checkpoint config snapshot: {run_dir/'config'}")
        else:
            env_yaml = DEFAULT_ENV_YAML
            controller_yaml = DEFAULT_CONTROLLER_YAML
    else:
        env_yaml = DEFAULT_ENV_YAML
        controller_yaml = DEFAULT_CONTROLLER_YAML

    # `-n` override: write a temp env.yaml with robot[0].number = N.
    if args.num_robots is not None:
        # Lazy import to avoid pulling tempfile/yaml unless needed.
        import tempfile
        import yaml
        with open(env_yaml) as f:
            cfg = yaml.safe_load(f)
        if cfg.get("robot"):
            cfg["robot"][0]["number"] = int(args.num_robots)
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        yaml.safe_dump(cfg, tmp)
        tmp.close()
        env_yaml = tmp.name
        print(f"Robot count override: n={args.num_robots} (temp env: {env_yaml})")

    # Resolve output directory.
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Project_Root.parent / "scenario_figures" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    # Banner.
    print("=" * 60)
    print("Scenario figure generator")
    print("=" * 60)
    print(f"model           : {model_path}")
    print(f"env yaml        : {env_yaml}")
    print(f"controller yaml : {controller_yaml}")
    print(f"episodes        : {args.episodes}  (base seed: {args.base_seed})")
    print(f"max_steps       : {args.max_steps}")
    print(f"deterministic   : {args.deterministic}")
    print(f"output          : {out_dir}")

    # Per-episode runs. Different seeds re-roll the env's `random` distribution
    # so each episode draws independent start/goal layouts (and shapes for
    # random-shape scenarios).
    n_ok = 0
    for ep in range(args.episodes):
        ok = run_one_episode(
            ep_idx=ep,
            seed=args.base_seed + ep,
            out_dir=out_dir,
            env_yaml=env_yaml,
            controller_yaml=controller_yaml,
            model_path=model_path,
            max_steps=args.max_steps,
            deterministic=args.deterministic,
            quiet=args.quiet,
            display=args.show_window,
            highlight=args.highlight,
            highlight_color=args.highlight_color,
        )
        if ok:
            n_ok += 1

    print()
    print("=" * 60)
    print(f"Done: {n_ok}/{args.episodes} episode(s) saved to {out_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
