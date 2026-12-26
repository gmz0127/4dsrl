"""TorchRL EnvBase wrapper around IR-SIM + SRL_MPC controller.

All robots share one neural policy that adaptively tunes SRL_MPC weights.

  observation : (n_robots, obs_dim=79)  — self_obs(4) + sort_mu(75)
  action      : (n_robots, 3)           — per-robot (Δws_pos, Δwu, Δsafety_distance)
  reward      : (n_robots, 1)           — per-robot reward
  done        : (n_robots, 1)           — per-robot (arrive or collision → terminated; timeout → truncated)

self_obs (4):
  [0] lin_vel             (m/s, body-frame forward speed)
  [1] ws_pos              (current MPC position weight, RL-tuned — needed for delta inference)
  [2] wu                  (current MPC control-effort weight, RL-tuned — needed for delta inference)
  [3] safety_distance     (current MPC avoidance margin, RL-tuned — needed for delta inference)

Linear velocity is exposed explicitly even though it leaks into ν via
relative closing rates — the policy benefits from a clean "am I moving
or stopped" signal for stall-vs-cruise decisions.

Removed from earlier layouts:
  - `dist_to_goal`: orphan of the disabled `progress` reward.
  - `v_goal = lin_vel·cos(rel_angle)`: strictly redundant.
  - `min_dist`: already inside ν's d-channel; CNN MaxPool extracts it.
  - `ang_vel`: yaw rate is recoverable from inter-step state changes.
  - `cos(rel_angle)`, `sin(rel_angle)`: goal direction is consumed by
    SRL_MPC's QP via the reference path; the policy adapts weights based on
    local geometry (ν), the ego's speed (lin_vel), and current MPC
    params. The (cos α, sin α) features were briefly added then dropped
    — the policy never outputs a direction so the feature has no matching
    action lever, and SRL_MPC already handles goal-tracking via the QP.

`ws_theta` is fixed at WS_THETA_FIXED (0.01) and not part of the action; the
heading-tracking weight is kept permanently small so MPC can turn freely
during collision avoidance.

Each robot terminates independently when it arrives or collides.
Other robots continue running. The episode ends when all robots
are done or max_steps is reached (truncation).
"""

import math
from collections import deque
from pathlib import Path

from srl_mpc.configure import device

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Composite, Unbounded
from torchrl.envs import EnvBase

import matplotlib.pyplot as plt
import irsim
from srl_mpc.srl_mpc import SRL_MPC
import yaml


# Reward configuration: set True/False to enable/disable each component
# sign: +1 for reward (bonus), -1 for penalty
REWARD_CONFIG = {
    "state_cost":    {"enabled": False,  "weight": 0.01,  "sign": -1, "desc": "path deviation penalty"},
    "goal_velocity": {"enabled": False,   "weight": 0.05,   "sign": +1, "desc": "v · cos(subgoal, final_goal); 0 when no subgoal is active"},
    # progress weight raised 0.1 → 0.3 for stronger goal-pull signal.
    # 50-step approach now contributes +1.5 (vs +0.5 before), comparable to
    # other dense terms.
    "progress":      {"enabled": True,    "weight": 0.3,    "sign": +1, "desc": "(prev_dist - curr_dist) to final goal: rewards net approach, allows detours"},
    # speed_cost DISABLED — it punishes intelligent slowing (e.g., robot
    # legitimately drops from 1.0 to 0.3 m/s for a tight pass would pay
    # -0.07/step here), which actively prevents the "slow and safe" basin
    # PPO needs to find for high-density scenarios.
    "speed_cost":    {"enabled": False,  "weight": 0.1,   "sign": -1, "desc": "linear speed deviation penalty"},
    #"backward":      {"enabled": True,  "weight": 2.0,   "sign": -1, "desc": "backward motion penalty"},
    "backward":      {"enabled": True,  "weight": 4.0,   "sign": -1, "desc": "backward motion penalty"},
    # stall lowered 1.0 → 0.2 so a full-episode timeout (200 stall steps =
    # -40) doesn't strictly dominate a single-step crash (-40). Previously
    # stall × 200 = -200 << -40, making the policy prefer crashing over
    # freezing. Now they're comparable and the policy can find a slow basin.
    "stall":         {"enabled": False,   "weight": 0.2,   "sign": -1, "desc": "stall penalty (|v| < 0.1)"},
    "step_penalty":  {"enabled": False,   "weight": 0.1,  "sign": -1, "desc": "per-step time penalty (small; nudges policy toward shorter trips → tighter paths)"},
    "oscillation":   {"enabled": False,  "weight": 2.0,   "sign": -1, "desc": "direction reversal penalty"},
    # safety: LOG-BARRIER penalty on observed min_dist, COUPLED to the
    # policy's CURRENT sd choice as the trigger threshold:
    #   penalty = w · log(sd / min_dist) / log(SD_MAX / SD_MIN)   when min_dist < sd
    #           = 0                                                otherwise
    # min_dist is clipped at 0.01 m for numerical safety (NOT at SD_MIN), so
    # the penalty keeps growing as min_dist → 0 even when the policy declares
    # low sd. The outer [0, 1] clamp bounds the per-step magnitude at weight.
    # Per-step magnitudes at weight=1.0 (SD_MIN=0.2, SD_MAX=1.0, log(5)≈1.609):
    #   sd=1.0,  min_dist=1.00 → 0
    #   sd=1.0,  min_dist=0.50 → −0.431
    #   sd=1.0,  min_dist=0.30 → −0.748
    #   sd=1.0,  min_dist=0.20 → −1.000  (clamped at floor)
    #   sd=0.5,  min_dist=0.50 → 0
    #   sd=0.5,  min_dist=0.30 → −0.317
    #   sd=0.5,  min_dist=0.20 → −0.569
    #   sd=0.2,  min_dist=0.10 → −0.431
    "safety":        {"enabled": True,    "weight": 1.0,   "sign": -1, "desc": "log-barrier on min_dist coupled to current sd: penalty when min_dist<sd"},
    "param_smooth":  {"enabled": False,   "weight": 0.1,   "sign": -1, "desc": "penalize large parameter deltas"},
    # detour_when_stalled: DEPRECATED — required dx/dy actions which were
    # removed from the action space. Kept disabled in the config dict only
    # so older configs that reference it don't crash on lookup.
    "detour_when_stalled": {"enabled": False, "weight": 0.2, "sign": +1, "desc": "DEPRECATED — dx/dy removed from action space"},
    # safety_distance_penalty: LOG-BARRIER penalty for LOW safety_distance.
    # Per-step penalty = w · log(SD_MAX / sd) / log(SD_MAX / SD_MIN), in [0, w].
    # Counters the failure mode where Δsafety_distance lets the policy
    # collapse sd to the minimum 0.2 m (which makes MPC plan tighter
    # trajectories → more collisions).
    # Log shape: GENTLE in the middle of [SD_MIN, SD_MAX] so the policy can
    # freely modulate sd, but SHARPLY rising as sd → SD_MIN — a true barrier.
    # Slope at sd=SD_MAX is 1/log(5)≈0.62; slope at sd=SD_MIN is 5× steeper.
    # Per-step magnitudes at weight=0.2 (sign=-1) with [SD_MIN, SD_MAX]=[0.2, 1.0]:
    #   sd=0.2 (min)  → −0.200/step  ← max penalty
    #   sd=0.3        → −0.127/step
    #   sd=0.5        → −0.073/step
    #   sd=0.7        → −0.038/step
    #   sd=1.0 (max)  → 0
    # Max penalty is intentionally *less than* the stall penalty so the policy
    # still has stronger pressure to keep moving than to over-inflate sd.
    "safety_distance_penalty": {"enabled": False,  "weight": 0.2, "sign": -1, "desc": "log-barrier penalty for low safety_distance (max −w at sd=SD_MIN, 0 at sd=SD_MAX)"},
    # progress_velocity: rewards forward motion TOWARD goal at any speed.
    # Reward = +w · max(0, lin_vel · cos(rel_angle))   — the v_goal feature
    # already in self_obs[5]. Creates a "slow basin" that PPO needs to find
    # high-density behavior: a robot moving 0.3 m/s toward goal still gets
    # a positive signal (+0.06/step at default w=0.2), so slowing is no
    # longer pure cost. Different from `goal_velocity` (subgoal-based,
    # disabled above) — this fires whenever the robot is moving forward
    # relative to the FINAL goal direction, no subgoal required.
    # Per-step magnitudes at default w=0.2:
    #   v=1.0 m/s, perfectly aligned (cos=1) → +0.20
    #   v=0.5 m/s, perfectly aligned         → +0.10
    #   v=0.3 m/s, perfectly aligned         → +0.06
    #   v at 60°  away from goal             → +0.10·cos(60°) = +0.05
    #   v moving AWAY from goal              → 0 (clamped at max(0, ·))
    "progress_velocity": {"enabled": False, "weight": 0.1, "sign": +1, "desc": "rewards forward motion toward goal at any speed (creates slow-and-safe basin)"},
    # With eval-style "arrive and wait" dynamics, each robot arrives at most
    # once per episode. Arrival raised from 20 → 40 so the single-shot signal
    # still dominates dense costs. Collision stays at 80 (crashing remains 2×
    # worse than arriving at the per-event level).
    "arrival":       {"enabled": True,   "weight": 40.0,  "sign": +1, "desc": "goal arrival bonus (one-shot — robot then parks at goal)"},
    "collision":     {"enabled": True,   "weight": 80.0,  "sign": -1, "desc": "collision penalty (silent reset continues)"},
    # timeout: one-shot penalty when a robot exits the episode WITHOUT
    # arriving and WITHOUT colliding. Two triggers:
    #   1. Stall-timeout (per-robot): |v|<0.1 for STALL_TIMEOUT_THRESHOLD
    #      consecutive steps → robot is silently reset, with this penalty
    #      applied on the reset step.
    #   2. Episode max_steps: any robot that hasn't arrived and isn't being
    #      reset on this step pays the penalty on the closing step.
    # Without this, a "freeze and ride out the clock" strategy would only
    # accumulate the small per-step `stall` penalty (-0.2 × N steps), which
    # is much cheaper than `collision` (-80). Adding -10 narrows the gap
    # so stalling under uncertainty is no longer the obvious safe choice.
    "timeout":       {"enabled": False,   "weight": 10.0,  "sign": -1, "desc": "one-shot penalty: stall_timeout reset OR episode max_steps without arrival"},
}


class IRSimEnv(EnvBase):
    """TorchRL environment wrapping IR-SIM + SRL_MPC for adaptive parameter tuning.

    batch_size=(n_robots,) so each robot is a separate batch element.
    Each robot has independent done signals: a robot that arrives at its
    goal or collides is marked terminated while others keep running.
    """

    batch_locked = True

    def __init__(
        self,
        env_yaml: str,
        controller_yaml: str,
        train_yaml: str | None = None,
        display: bool | None = None,
    ):
        super().__init__(device=device, batch_size=[])

        self.train_config = yaml.safe_load(open(train_yaml)) if train_yaml is not None else dict()

        self.max_steps: int = self.train_config.get("max_steps", 500)
        if display is None:
            display = self.train_config.get("display", True)
        seed = self.train_config.get("seed", 0)
        # Optional specialist-training mode for scenarios whose starts/goals are
        # defined by a sibling benchmark.yaml (for example cross_geometry and
        # circular_polygon).  It is deliberately opt-in so the frozen paper
        # training protocol and ordinary random-polygon runs remain unchanged.
        self._structured_scenes = bool(
            self.train_config.get("structured_scenes", False)
        )
        self._terminate_scene_on_failure = bool(
            self.train_config.get("terminate_scene_on_failure", False)
        )
        self._training_seed = int(seed)
        if self._structured_scenes:
            benchmark_yaml = Path(env_yaml).resolve().parent / "benchmark.yaml"
            if not benchmark_yaml.is_file():
                raise FileNotFoundError(
                    "structured_scenes=true requires benchmark.yaml beside "
                    f"the environment YAML: {benchmark_yaml}"
                )

        # Create IR-SIM env; suppress verbose info messages during training
        import logging
        logging.getLogger("irsim").setLevel(logging.WARNING)
        self._env_yaml = env_yaml
        self._controller_yaml = controller_yaml
        self._display = display
        self.ir_env = irsim.make(env_yaml, display=display, seed=seed)
        self._obstacles = [
            o for o in self.ir_env.obstacle_list
            if getattr(o, "kinematics", None) is not None
        ]
        peers = list(self.ir_env.robot_list) + self._obstacles
        self.controller = SRL_MPC.init_from_yaml(peers, controller_yaml)
        self._display_closed = False

        # Policy batch = robots only; obstacles are SRL-MPC peers.
        self.n_robots = len(self.ir_env.robot_list)
        self.batch_size = torch.Size([self.n_robots])

        # Fix ws_theta at a small constant — heading cost is kept low so MPC can
        # turn freely during collision avoidance; only ws_pos/wu are learned.
        for i in range(self.n_robots):
            self.controller.set_adjust_params(i, ws_theta=self.WS_THETA_FIXED)

        # All robots share the same neighbor_num and T (homogeneous config)
        _r = self.controller.robots[0]
        self._mu_dim = 3 * _r.neighbor_num * _r.T  # sort_mu(2) + sort_dist(1) per neighbor per timestep

        # self_obs layout (context_dim = 4):
        #   0: lin_vel          (m/s, body-frame forward speed)
        #   1: ws_pos           (MPC position weight, RL-tuned — needed for delta inference)
        #   2: wu               (MPC control-effort weight, RL-tuned)
        #   3: safety_distance  (MPC avoidance margin, RL-tuned)
        # Removed (all justified individually — see module docstring):
        #   - dist_to_goal, v_goal, min_dist, ang_vel,
        #   - cos(rel_angle), sin(rel_angle).
        self._context_dim = 4
        self._obs_dim = self._mu_dim + self._context_dim

        # Initial safety_distance retained for backwards-compat callers (e.g.
        # other scripts that read it for diagnostic clamps); no longer used in
        # the obs path now that `min_dist` was dropped from self_obs.
        self._safety_distance = float(_r.safety_distance)

        self._step_count = 0
        self._robot_done = [False] * self.n_robots   # per-robot done tracking
        self._permanently_arrived = [False] * self.n_robots  # eval-style: arrived robots stop and wait for all others
        self._prev_lin_vel = [0.0] * self.n_robots  # per-robot previous linear velocity
        self._sub_goals = [None] * self.n_robots     # per-robot subgoal position (np.array shape (2,) or None)
        self._prev_dist_to_goal = [None] * self.n_robots  # per-robot previous distance to final goal (for progress reward)
        self._episode_reward = np.zeros(self.n_robots)  # per-robot cumulative episode reward
        self.last_episode_reward = None  # set when episode ends, read by trainer
        self._episode_count = 0
        self._arrive_count = [0] * self.n_robots   # per-robot arrival count in episode
        self._collide_count = [0] * self.n_robots  # per-robot collision count in episode
        self._stall_steps = [0] * self.n_robots    # consecutive stall steps per robot
        self._stall_timeout_count = [0] * self.n_robots  # stall timeout count per robot
        self._stall_timeout_threshold = 50  # consecutive stall steps before timeout
        # Track persistent collision while permanently_arrived (two arrived
        # robots whose goals are close enough that their polygon boundaries
        # overlap → ir-sim re-flags them every step). `_overlap_seen` records
        # whether the current overlap event has already been counted (so we
        # don't inflate the collide_count); `_overlap_steps` counts how many
        # consecutive steps the overlap has persisted, and once it crosses
        # ARRIVED_OVERLAP_RESET_THRESHOLD we forcibly un-arrive the robot and
        # reset it to a fresh random start/goal — gets it out of the deadlock.
        self._arrived_overlap_seen = [False] * self.n_robots
        self._arrived_overlap_steps = [0] * self.n_robots
        self.ARRIVED_OVERLAP_RESET_THRESHOLD = 5
        self.last_episode_arrive_count = None
        self.last_episode_collide_count = None
        self.last_episode_stall_count = None
        self.last_episode_permanently_arrived = None
        # Eval-aligned 3-way outcome classification for the last completed episode.
        # Matches policy_eval.py's episode-level partition:
        #   success   = all robots permanently arrived, zero collisions, zero stalls
        #   collision = at least one collision event (overrides other labels)
        #   timeout   = otherwise (some robot didn't arrive, or stall-only events)
        self.last_episode_outcome = None  # one of: "success", "collision", "timeout"
        # Running counts across all completed episodes (for training-wide rates)
        self._total_episodes = 0
        self._total_success = 0
        self._total_collision = 0
        self._total_timeout = 0
        # Complete episode records are retained for optional live experiment
        # reports.  This is lightweight (one small dict per episode) and avoids
        # losing episodes when several finish inside a single PPO batch.
        self._episode_history: list[dict] = []
        # Optional experiment hook.  The ordinary/paper training path leaves
        # this unset; specialist runners can attach a lightweight callback to
        # append each completed episode to a live report immediately.
        self._episode_callback = None
        # Sliding window of recent episode outcomes. With typically 1-2
        # episodes per batch the per-batch success rate is too noisy
        # (σ ≈ 35 pp at N=2) to read as a signal; the window smooths over
        # the last N episodes so the displayed rate is statistically
        # meaningful (σ ≈ 7 pp at N=50).
        self.RECENT_WINDOW = 50
        self._recent_outcomes: deque[str] = deque(maxlen=self.RECENT_WINDOW)

        self._make_spec()
        self._set_seed(seed)

    def from_config(cls, env_config):

        env_yaml = env_config["irsim_env"]
        controller_yaml = env_config["controller"]

        max_steps = env_config.get("max_steps", 500)
        display = env_config.get("display", True)
        device = env_config.get("device", 'cpu')

        return cls(env_yaml, controller_yaml, max_steps=max_steps, display=display, device=device)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> torch.Tensor:
        """Stack self_obs + sort_mu for all robots → (n_robots, obs_dim)."""
        rows = []
        for i in range(self.n_robots):
            robot = self.controller.robots[i]
            # mu direction (2 * N * T) + distance (N * T) → interleaved as (3, N, T)
            mu_dir = robot.sort_mu  # (2, neighbor_num * T)
            mu_dist = robot.sort_dist_all  # (neighbor_num * T,)
            mu = np.vstack([mu_dir, mu_dist.reshape(1, -1)]).flatten()  # (3 * neighbor_num * T,)

            # Self observation: linear speed + the current MPC parameter
            # values the policy delta-tunes. Goal direction is delegated to
            # SRL_MPC's QP (reference path); see module docstring for the full
            # removal rationale.
            lin_vel = float(robot.cur_vel_array[0, 0])

            self_observations = np.array([
                lin_vel,                # 0: lin_vel            (m/s)
                robot.ws_pos,           # 1: ws_pos             (weight, RL-tuned)
                robot.wu,               # 2: wu                 (weight, RL-tuned)
                robot.safety_distance,  # 3: safety_distance    (m, RL-tuned)
            ])  # (4,)

            row = np.concatenate([self_observations, mu])
            rows.append(row)

        obs = np.stack(rows, axis=0)  # (n_robots, obs_dim)
        return torch.tensor(obs, dtype=torch.float32, device=self.device)

    def _peer_states(self):
        """States for every SRL-MPC peer: robots first, then obstacles."""
        return (
            [r.state for r in self.ir_env.robot_list]
            + [o.state for o in self._obstacles]
        )

    def _compute_reward(self, info: dict, action: torch.Tensor | None = None) -> torch.Tensor:
        """Per-robot dense reward based on MPC cost terms.

        Dense components (every step):
          - progress:      (prev_dist - curr_dist) to final goal — rewards net approach
                           without constraining path shape; subgoal detours allowed
          - goal_velocity: v · cos(subgoal_dir, final_goal_dir) — deprecated in favor
                           of `progress` (disabled by default); conflicts by forcing dy≈0
          - state_cost:    position deviation from reference trajectory
          - speed_cost:    velocity deviation from reference velocity
          - step_penalty:  constant per-step penalty to incentivize faster arrival
          - safety:        log-distance to nearest neighbor (NavRL-inspired)
          - param_smooth:  penalize large parameter deltas

        Sparse components (terminal):
          - arrival bonus
          - collision penalty
        """
        rewards = []
        rc = REWARD_CONFIG

        for i, robot in enumerate(self.controller.robots[: self.n_robots]):
            if self._robot_done[i]:
                rewards.append(0.0)
                continue

            # Already arrived in a previous step — robot is parked at goal waiting
            # for others. Arrival bonus was paid once on the transition step;
            # don't accumulate stall/speed_cost for sitting still.
            # (On the step the robot first arrives, _permanently_arrived is still
            # False here since the done-loop flips it AFTER _compute_reward, so
            # the arrival bonus from info["arrive"][i] still fires.)
            if self._permanently_arrived[i]:
                rewards.append(0.0)
                continue

            r = 0.0
            lin_vel = robot.cur_vel_array[0, 0]

            # --- Dense rewards ---
            if rc["goal_velocity"]["enabled"]:
                # Reward forward motion × subgoal-to-final-goal alignment.
                # Only active when the policy has set a subgoal this step; otherwise
                # the term contributes nothing.
                sub = self._sub_goals[i]
                if sub is not None:
                    pos = robot.state.flatten()[:2]
                    goal = robot.object.goal.flatten()[:2]
                    diff_goal = goal - pos
                    diff_sub = sub - pos
                    goal_dir = diff_goal / max(np.linalg.norm(diff_goal), 1e-6)
                    sub_dir = diff_sub / max(np.linalg.norm(diff_sub), 1e-6)
                    reward_val = lin_vel * np.dot(sub_dir, goal_dir)
                    r += rc["goal_velocity"]["sign"] * reward_val * rc["goal_velocity"]["weight"]

            # Progress reward: rewards net approach toward the final goal without
            # constraining the path shape, so subgoal detours are allowed as long
            # as they make forward progress overall.
            if rc["progress"]["enabled"]:
                pos = robot.state.flatten()[:2]
                goal = robot.object.goal.flatten()[:2]
                curr_dist = float(np.linalg.norm(goal - pos))
                prev_dist = self._prev_dist_to_goal[i]
                if prev_dist is not None:
                    progress = prev_dist - curr_dist
                    r += rc["progress"]["sign"] * progress * rc["progress"]["weight"]
                self._prev_dist_to_goal[i] = curr_dist

            # progress_velocity: SYMMETRIC reward on goal-aligned velocity.
            # +w·v_goal when moving toward goal, −w·v_goal when moving away.
            # Symmetry is critical: the previous max(0, v_goal) clamp let the
            # policy oscillate forward/backward to milk only the positive half
            # while evading the |v|<0.1 stall detector — net +0.05/step for
            # zero progress. With symmetric reward, an oscillation cycle nets
            # to ~0 (forward and backward cancel), so the policy can no longer
            # game it. Slow-and-safe basin still works: a robot creeping at
            # 0.3 m/s aligned still gets +0.03/step at w=0.1.
            if rc.get("progress_velocity", {}).get("enabled"):
                state = robot.state.flatten()
                pos, theta = state[:2], state[2]
                goal_xy = robot.object.goal.flatten()[:2]
                diff = goal_xy - pos
                dgoal = float(np.linalg.norm(diff))
                if dgoal > 1e-6:
                    rel_angle = float(np.arctan2(diff[1], diff[0]) - theta)
                    v_goal = float(lin_vel) * float(np.cos(rel_angle))
                    r += (rc["progress_velocity"]["sign"]
                          * rc["progress_velocity"]["weight"]
                          * v_goal)

            if rc["state_cost"]["enabled"]:
                state_cost = np.linalg.norm(robot.nom_s[:2, 1:] - robot.ref_s[:2, 1:])
                r += rc["state_cost"]["sign"] * state_cost * rc["state_cost"]["weight"]

            if rc["speed_cost"]["enabled"]:
                lin_speed_cost = np.linalg.norm(robot.ref_us - robot.cur_vel_array[0])
                r += rc["speed_cost"]["sign"] * lin_speed_cost * rc["speed_cost"]["weight"]

            if rc["backward"]["enabled"] and lin_vel < 0:
                r += rc["backward"]["sign"] * abs(lin_vel) * rc["backward"]["weight"]

            if rc["stall"]["enabled"] and abs(lin_vel) < 0.1:
                r += rc["stall"]["sign"] * rc["stall"]["weight"]

            if rc["step_penalty"]["enabled"]:
                r += rc["step_penalty"]["sign"] * rc["step_penalty"]["weight"]

            if rc["oscillation"]["enabled"]:
                prev_vel = self._prev_lin_vel[i]
                if prev_vel * lin_vel < 0:
                    r += rc["oscillation"]["sign"] * rc["oscillation"]["weight"]
            self._prev_lin_vel[i] = lin_vel

            if rc["safety"]["enabled"]:
                min_dist = robot.min_distance
                sd = float(robot.safety_distance)  # current policy-chosen sd
                # Log-barrier on min_dist using the policy's CURRENT sd as the
                # trigger threshold (instead of a fixed bound). Penalty fires
                # only when min_dist < sd — i.e., when the robot's actual
                # clearance is below what the policy is asking for. Normalized
                # by the global span `log(SD_MAX/SD_MIN)` so the penalty depth
                # depends on how aggressively the policy declared sd:
                #
                #   penalty = w · log(sd / min_dist) / log(SD_MAX / SD_MIN)
                #
                # Coupling effect:
                #   * Policy declares high sd (e.g. 1.0) → if it doesn't keep
                #     distance, big penalty (the policy is "asking" for
                #     clearance and not getting it).
                #   * Policy declares low sd (e.g. 0.15) → less safety penalty
                #     when min_dist is low, BUT `safety_distance_penalty`
                #     fires hard for choosing low sd. Net: policy must keep
                #     sd high AND actually maintain that distance.
                if np.isfinite(min_dist) and min_dist < sd:
                    # Clip min_dist with a small numerical floor (NOT SD_MIN) so
                    # the log barrier still fires when the policy declares low sd
                    # but the robot drifts even closer than that. Previously the
                    # `max(min_dist, SD_MIN)` clamp made `log(sd / md_clip) = 0`
                    # whenever `sd = SD_MIN`, giving the policy a way to dodge
                    # the safety penalty entirely by declaring minimal margin.
                    # The [0, 1] outer clamp still bounds the per-step penalty.
                    md_clip = max(min_dist, 0.01)
                    deficit = float(np.log(sd / md_clip)
                                    / np.log(self.SD_MAX / self.SD_MIN))
                    deficit = max(0.0, min(1.0, deficit))
                    r += rc["safety"]["sign"] * rc["safety"]["weight"] * deficit

            # safety_distance_penalty — LOG-BARRIER penalty for LOW safety_distance.
            # Penalty = w * log(SD_MAX / sd) / log(SD_MAX / SD_MIN), normalized to [0, w].
            # Gentle in middle of [SD_MIN, SD_MAX], sharp as sd → SD_MIN.
            if rc.get("safety_distance_penalty", {}).get("enabled"):
                sd = float(robot.safety_distance)
                # Clip sd ≥ SD_MIN before log (sd should already be in
                # [SD_MIN, SD_MAX] by env._step's clip, but defensive against
                # any numeric drift inside the controller).
                sd_clip = max(sd, self.SD_MIN)
                deficit = float(np.log(self.SD_MAX / sd_clip)
                                / np.log(self.SD_MAX / self.SD_MIN))
                deficit = max(0.0, min(1.0, deficit))
                r += rc["safety_distance_penalty"]["sign"] * \
                     rc["safety_distance_penalty"]["weight"] * deficit

            if rc["param_smooth"]["enabled"] and action is not None:
                act_norm = float(torch.norm(action[i]).item())
                r += rc["param_smooth"]["sign"] * act_norm * rc["param_smooth"]["weight"]

            # --- Sparse rewards ---
            if rc["arrival"]["enabled"] and info["arrive"][i]:
                r += rc["arrival"]["sign"] * rc["arrival"]["weight"]

            if rc["collision"]["enabled"] and self.ir_env.robot_list[i].collision:
                r += rc["collision"]["sign"] * rc["collision"]["weight"]

            rewards.append(r)

        return torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(-1)

    # ------------------------------------------------------------------
    # EnvBase interface
    # ------------------------------------------------------------------

    def _reset(self, tensordict: TensorDictBase, **kwargs) -> TensorDictBase:
        # Save completed episode reward before resetting
        if self._step_count > 0:
            self.last_episode_reward = self._episode_reward.copy()
            self.last_episode_arrive_count = self._arrive_count.copy()
            self.last_episode_collide_count = self._collide_count.copy()
            self.last_episode_stall_count = self._stall_timeout_count.copy()
            self.last_episode_permanently_arrived = self._permanently_arrived.copy()

            # Eval-aligned outcome classification for the episode we're closing.
            # Matches policy_eval.py's logic (collision trumps timeout, success
            # requires all-arrived + no-failures).
            total_col = sum(self._collide_count)
            total_stall = sum(self._stall_timeout_count)
            all_arrived = all(self._permanently_arrived)
            if total_col > 0:
                outcome = "collision"
            elif all_arrived and total_stall == 0:
                outcome = "success"
            else:
                outcome = "timeout"
            self.last_episode_outcome = outcome

            # Update running counters (cumulative across the training run)
            self._total_episodes += 1
            if outcome == "success":
                self._total_success += 1
            elif outcome == "collision":
                self._total_collision += 1
            else:
                self._total_timeout += 1
            self._recent_outcomes.append(outcome)
            episode_record = {
                "episode": self._total_episodes,
                "outcome": outcome,
                "steps": self._step_count,
                "robot_collision_events": total_col,
                "robot_stall_events": total_stall,
                "all_arrived": all_arrived,
                "cumulative_success": self._total_success,
                "cumulative_collision": self._total_collision,
                "cumulative_timeout": self._total_timeout,
                "cumulative_success_rate": (
                    self._total_success / self._total_episodes
                ),
            }
            self._episode_history.append(episode_record)
            if self._episode_callback is not None:
                self._episode_callback(episode_record)

        episode_index = self._episode_count
        self._episode_count += 1

        if self._structured_scenes:
            # Match fair-v3 evaluation: independently rebuild random shapes and
            # apply the benchmark layout from (training_seed, episode_index).
            # This must happen before controller.reset() so SRL_MPC sees the new
            # structured states/goals rather than the YAML's native layout.
            from srl_mpc.training.script.scene_randomizer import reset_episode_scene

            applied = reset_episode_scene(
                self.ir_env,
                self._env_yaml,
                self._training_seed,
                episode_index,
            )
            if not applied:
                raise RuntimeError(
                    "structured_scenes=true but no benchmark layout was applied "
                    f"for {self._env_yaml}"
                )
        else:
            self.ir_env.reset(random=True)

        # reset(random=True) may recreate objects; refresh peer references.
        self._obstacles = [
            o for o in self.ir_env.obstacle_list
            if getattr(o, "kinematics", None) is not None
        ]
        peers = list(self.ir_env.robot_list) + self._obstacles
        self.controller.reset(peers)
        # Match the paper's stateful controller protocol: the policy-controlled
        # ws_pos/wu/safety_distance values persist across resets.  Only the
        # separately fixed heading weight is re-applied.
        for i in range(self.n_robots):
            self.controller.set_adjust_params(i, ws_theta=self.WS_THETA_FIXED)
        self._step_count = 0
        self._robot_done = [False] * self.n_robots
        self._permanently_arrived = [False] * self.n_robots
        self._prev_lin_vel = [0.0] * self.n_robots
        self._sub_goals = [None] * self.n_robots
        self._episode_reward = np.zeros(self.n_robots)
        self._arrive_count = [0] * self.n_robots
        self._collide_count = [0] * self.n_robots
        self._stall_steps = [0] * self.n_robots
        self._stall_timeout_count = [0] * self.n_robots
        self._arrived_overlap_seen = [False] * self.n_robots
        self._arrived_overlap_steps = [0] * self.n_robots

        # Seed prev distances from current positions so the first progress
        # reward reflects one step of motion, not the full start-goal distance.
        self._prev_dist_to_goal = [
            float(np.linalg.norm(
                robot.object.goal.flatten()[:2] - robot.state.flatten()[:2]
            ))
            for robot in self.controller.robots[: self.n_robots]
        ]

        # Warm-up controller call so sort_mu is populated (not zeros)
        states = self._peer_states()
        self.controller(states)

        return TensorDict(
            {"observation": self._get_obs()},
            batch_size=[self.n_robots],
            device=self.device,
        )

    # Clamp bounds for the policy-controlled MPC weights (delta actions).
    # ws_pos ∈ [0.01, 1.0] — goal-tracking range; floor at 0.01 lets the policy
    #                       effectively soft-disable the position term when needed.
    # wu     ∈ [0.1, 10.0] — control-effort range; ceiling raised so the
    #                       policy can heavily penalize control to enforce
    #                       very smooth/slow motion in dense scenes.
    WS_MIN, WS_MAX = 0.01, 1.0
    WU_MIN, WU_MAX = 0.1, 10.0
    SD_MIN, SD_MAX = 0.2, 1.0      # safety_distance range. Reverted to 0.2 lower bound
                                   # (was 0.15) because PPO training with clamp [0.15, 1.0]
                                   # falls into the freeze trap: at training-init weights
                                   # (ws_pos=1.0, wu=1.0) the QP is aggressive, sd ∈ [0.15,
                                   # 0.20) gives a 30-50% per-episode collision rate,
                                   # the value network collapses, and the policy collapses
                                   # to "always increase sd" → robots freeze. With clamp
                                   # [0.2, 1.0] the dangerous low-sd region is eliminated
                                   # from the action space and PPO can find the good
                                   # operating point without getting trapped.
    WS_THETA_FIXED = 0.01          # heading-tracking weight is held at this constant

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        # Apply delta actions to active robots.
        # action layout: (n_robots, 3) — [Δws_pos, Δwu, Δsafety_distance]
        #   Δws_pos, Δwu ∈ [-2, 2] are ADDED to current ws_pos / wu and clipped
        #     to [WS_MIN, WS_MAX] / [WU_MIN, WU_MAX].
        #   Δsafety_distance ∈ [-0.1, 0.1] is ADDED to current safety_distance,
        #     clipped to [SD_MIN, SD_MAX] = [0.2, 1.0]. Lets the policy pick
        #     a density-conditional avoidance margin per step.
        action = tensordict["action"]
        for i in range(self.n_robots):
            if self._robot_done[i] or self._permanently_arrived[i]:
                continue
            robot = self.controller.robots[i]
            ws_pos = float(np.clip(robot.ws_pos + action[i, 0].item(), self.WS_MIN, self.WS_MAX))
            wu = float(np.clip(robot.wu + action[i, 1].item(), self.WU_MIN, self.WU_MAX))
            sd = float(np.clip(robot.safety_distance + action[i, 2].item(),
                               self.SD_MIN, self.SD_MAX))
            self.controller.set_adjust_params(i, ws_pos=ws_pos, wu=wu, safety_distance=sd)

        # Run check_arrive + update_ipath first (part of controller flow).
        # Robot.update_ipath_from_current_state self-guards on robot.arrive, so
        # arrived robots are naturally skipped (avoids the start≈goal NaN).
        states = self._peer_states()
        self.controller.robots.check_arrive(states)
        if self.controller.update_ipath:
            self.controller.update_robots_ipath_from_current_state()

        # Run solver (sub-goal detours removed; no path overrides per step)
        receding_state_list, receding_action_list = self.controller.solver(states)
        receding_action_list = [a[:, 0:1] for a in receding_action_list]
        info = {
            'robots_states': receding_state_list,
            'robots_actions': receding_action_list,
            'arrive': [
                robot.arrive
                for robot in self.controller.robots[: self.n_robots]
            ],
        }
        # Only robots consume actions; obstacles are driven by their behavior.
        self.ir_env.step(receding_action_list[: self.n_robots])

        # Re-check arrival on POST-step states. Without this a robot that
        # arrives DURING ir_env.step is mis-classified as a collision if it
        # incidentally brushes a neighbor in the same step (info["arrive"]
        # was computed pre-step). Update info["arrive"] in-place so all
        # downstream consumers (`_compute_reward`, `_done`) see the correct
        # post-step arrival state.
        post_states = self._peer_states()
        self.controller.robots.check_arrive(post_states)
        info["arrive"] = [
            robot.arrive
            for robot in self.controller.robots[: self.n_robots]
        ]
        if not self._display_closed:
            try:
                # Render every 2 steps to reduce matplotlib overhead
                if self._step_count % 2 == 0:
                    # Pick display robot: lowest-ID robot still moving (not
                    # permanently arrived AND didn't just arrive this step).
                    # When robot 0 arrives the title rolls to robot 1, etc.
                    # Falls back to robot 0 if every robot has arrived.
                    display_idx = 0
                    for i in range(self.n_robots):
                        if (not self._permanently_arrived[i]
                                and not info["arrive"][i]):
                            display_idx = i
                            break

                    r = self.controller.robots[display_idx]
                    arrived_count = sum(
                        1 for i in range(self.n_robots)
                        if self._permanently_arrived[i] or info["arrive"][i]
                    )
                    self.ir_env.set_title(
                        f"R{display_idx}: wp={r.ws_pos:.2f} wu={r.wu:.1f} "
                        f"sd={r.safety_distance:.2f}  "
                        f"({arrived_count}/{self.n_robots} arrived)"
                    )

                    self.ir_env.render()
                    if not plt.get_fignums():
                        self._display_closed = True
                        self.ir_env.display = False
                        print("  [display closed, training continues]")
            except Exception:
                self._display_closed = True
                self.ir_env.display = False
        self._step_count += 1

        # Reward
        reward = self._compute_reward(info, action=action)
        self._episode_reward += reward.squeeze(-1).cpu().numpy()

        # Per-robot done / outcome handling — eval-style dynamics:
        #   - Arrival: robot stays at goal (permanently_arrived flag), zero
        #     velocity, awarded arrival bonus ONCE on the transition step.
        #     MPC solver's `if robot.arrive: return zero_action` (mpc_solver.py)
        #     auto-skips the solve for these robots → compute drops as robots
        #     arrive. Also avoids the ipath regeneration NaN (start≈goal).
        #   - Collision/stall: the default path silently resets one robot;
        #     structured specialist training terminates the whole scene.
        #   - Episode ends when max_steps or all robots permanently arrive;
        #     structured specialist training also ends on the first failure.
        n = self.n_robots
        terminated = torch.zeros(n, 1, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(n, 1, dtype=torch.bool, device=self.device)
        scene_failure = False

        timeout = self._step_count >= self.max_steps

        for i in range(n):
            # Already-arrived robots are frozen at their goal, but moving
            # neighbors can still collide INTO them (both robots in the pair
            # get collision_flag=True). Count those as collisions so the
            # episode's col count reflects actual physical collisions.
            if self._permanently_arrived[i]:
                self._stall_steps[i] = 0  # arrived robots shouldn't accumulate stall
                ir_robot_i = self.ir_env.robot_list[i]
                if ir_robot_i.collision:
                    self._arrived_overlap_steps[i] += 1
                    if not self._arrived_overlap_seen[i]:
                        # First step this overlap fires — count it once and
                        # mark seen. Don't clear the collision_flag here.
                        self._collide_count[i] += 1
                        self._arrived_overlap_seen[i] = True

                    if self._terminate_scene_on_failure:
                        scene_failure = True

                    # Persistent overlap → un-arrive and reset to a fresh
                    # random start/goal so the robot stops being a stationary
                    # obstacle blocking its old neighbor. This breaks the
                    # log-spam loop AND the deadlock; the robot will re-navigate
                    # to its new goal and may arrive again later.
                    if (not self._terminate_scene_on_failure
                            and self._arrived_overlap_steps[i]
                            >= self.ARRIVED_OVERLAP_RESET_THRESHOLD):
                        self._permanently_arrived[i] = False
                        self._arrived_overlap_seen[i] = False
                        self._arrived_overlap_steps[i] = 0
                        ir_robot_i.reset()
                        ir_robot_i.collision_flag = False
                        ctrl_robot = self.controller.robots[i]
                        ctrl_robot.reset(ir_robot_i)
                        # Guard set_ipath_with_state against new_state ≈ goal
                        # (same gctl divide-by-zero protection as the regular
                        # silent-reset branch).
                        _new_state = ir_robot_i.state[0:3]
                        _new_pos = _new_state[0:2].flatten()
                        _goal_pos = ctrl_robot.object.goal.flatten()[:2]
                        if float(np.linalg.norm(_new_pos - _goal_pos)) > 0.1:
                            ctrl_robot.ipath.set_ipath_with_state(_new_state)
                        self.controller.set_adjust_params(i, ws_theta=self.WS_THETA_FIXED)
                        self._episode_reward[i] = 0.0
                        self._prev_lin_vel[i] = 0.0
                        self._stall_steps[i] = 0
                        self._prev_dist_to_goal[i] = float(np.linalg.norm(
                            ctrl_robot.object.goal.flatten()[:2] - ir_robot_i.state.flatten()[:2]
                        ))
                else:
                    # No overlap → reset the seen marker so a future genuine
                    # new collision (e.g. a moving robot ramming this arrived
                    # one) gets counted fresh.
                    self._arrived_overlap_seen[i] = False
                    self._arrived_overlap_steps[i] = 0
                continue

            arrived = info["arrive"][i]
            collided = self.ir_env.robot_list[i].collision

            # Track stall: consecutive steps with |v| < 0.1
            lin_vel = self.controller.robots[i].cur_vel_array[0, 0]
            if abs(lin_vel) < 0.1:
                self._stall_steps[i] += 1
            else:
                self._stall_steps[i] = 0

            # Stall timeout: reset one robot in the default path; terminate the
            # complete episode in structured specialist training.
            stall_timeout = self._stall_steps[i] >= self._stall_timeout_threshold

            if arrived:
                # Mark permanently arrived — DON'T reset. Robot waits at goal.
                self._arrive_count[i] += 1
                self._permanently_arrived[i] = True
                ctrl_robot = self.controller.robots[i]
                ctrl_robot.cur_vel_array = np.zeros_like(ctrl_robot.cur_vel_array)
                # ctrl_robot.arrive stays True → mpc_solver will auto-skip
                # its QP solve on every subsequent step.
                # Edge case: robot might have collided ON the arrival step
                # (e.g., crossed into its goal while touching a neighbor). Count
                # that collision too — the episode isn't "clean" if this happened.
                if collided:
                    self._collide_count[i] += 1
                    if self._terminate_scene_on_failure:
                        scene_failure = True
                    else:
                        self.ir_env.robot_list[i].collision_flag = False
                self._stall_steps[i] = 0

            elif collided or stall_timeout:
                if collided:
                    self._collide_count[i] += 1
                else:
                    self._stall_timeout_count[i] += 1
                    # Stall-timeout is a "timeout" outcome at the per-robot
                    # level — apply the timeout penalty on this transition
                    # step (in addition to the per-step stall penalty that
                    # accumulated up to this point). Collision robots get
                    # the collision penalty instead via _compute_reward.
                    if REWARD_CONFIG["timeout"]["enabled"]:
                        reward[i, 0] += (REWARD_CONFIG["timeout"]["sign"]
                                         * REWARD_CONFIG["timeout"]["weight"])

                if self._terminate_scene_on_failure:
                    # Keep the episode a pure benchmark-layout sample.  The
                    # default training dynamics silently relocate only the
                    # failed robot, which would turn the remainder into a
                    # hybrid random scene.  Specialist runs instead terminate
                    # all robots and let the next reset generate a fresh
                    # structured episode.
                    scene_failure = True
                    continue

                # Silently reset this robot only
                ir_robot = self.ir_env.robot_list[i]
                ir_robot.reset()
                ir_robot.collision_flag = False

                ctrl_robot = self.controller.robots[i]
                ctrl_robot.reset(ir_robot)
                # Guard against degenerate reset where new state ≈ goal:
                # gctl.generate_line does `direction = diff / length` with no
                # zero-check, producing NaN waypoints that then poison the
                # MPC QP (diffcp "Solved/Inaccurate"). If ir-sim's reset
                # happens to place start within ipath.interval (default 0.1 m)
                # of the goal, skip path regeneration — `check_arrive` will
                # mark the robot arrived next step and MPC will return zero.
                _new_state = ir_robot.state[0:3]
                _new_pos = _new_state[0:2].flatten()
                _goal_pos = ctrl_robot.object.goal.flatten()[:2]
                if float(np.linalg.norm(_new_pos - _goal_pos)) > 0.1:
                    ctrl_robot.ipath.set_ipath_with_state(_new_state)
                # Adaptive parameters persist across this reset; re-apply the
                # separately fixed heading weight.
                self.controller.set_adjust_params(i, ws_theta=self.WS_THETA_FIXED)

                self._episode_reward[i] = 0.0
                self._prev_lin_vel[i] = 0.0
                self._stall_steps[i] = 0
                # Re-seed progress distance from the new start position so the
                # first post-reset step doesn't emit a huge spurious (prev-curr).
                self._prev_dist_to_goal[i] = float(np.linalg.norm(
                    ctrl_robot.object.goal.flatten()[:2] - ir_robot.state.flatten()[:2]
                ))

        # Episode boundary: max_steps is a time-limit truncation.  In the
        # opt-in structured specialist mode, success and collision/stall are
        # natural terminal states so GAE must not bootstrap through them.
        # The default path keeps the paper training semantics unchanged.
        all_arrived = all(self._permanently_arrived)
        if timeout or all_arrived or scene_failure:
            for i in range(n):
                # Per-robot timeout penalty: only fires on actual max_steps
                # (NOT all_arrived), and only for robots that didn't make it
                # to their goal. Arrived robots already got the +arrival bonus
                # earlier; collided/stall-reset robots got their own penalty
                # on the transition step. This catches the residual "still
                # active when the clock ran out" case.
                if (timeout
                        and not self._permanently_arrived[i]
                        and REWARD_CONFIG["timeout"]["enabled"]):
                    reward[i, 0] += (REWARD_CONFIG["timeout"]["sign"]
                                     * REWARD_CONFIG["timeout"]["weight"])
                if scene_failure or (self._structured_scenes and all_arrived):
                    terminated[i] = True
                else:
                    truncated[i] = True
                self._robot_done[i] = True

        done = terminated | truncated

        return TensorDict(
            {
                "observation": self._get_obs(),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "done": done,
            },
            batch_size=[n],
            device=self.device,
        )

    def _make_spec(self):
        n = self.n_robots
        self.observation_spec = Composite(
            observation=Unbounded(shape=(n, self._obs_dim), dtype=torch.float32),
            shape=(n,),
        )
        #                     Δws_pos, Δwu, Δsafety_distance
        # Δws_pos, Δwu ∈ [-0.5, 0.5] — tight so the policy can't lurch from
        #                              floor to ceiling in one step (with the
        #                              previous ±2 bounds, action=−2 always
        #                              clipped ws_pos to its floor regardless,
        #                              so the action effectively became binary
        #                              and the actor mode-collapsed to ±2).
        # Δsafety_distance ∈ [-0.1, 0.1] — small so per-step margin changes are
        #                                  smooth (full SD_MIN..MAX takes ~8 steps)
        low = torch.tensor([[-0.5, -0.5, -0.1]], dtype=torch.float32).expand(n, 3)
        high = torch.tensor([[0.5,  0.5,  0.1]], dtype=torch.float32).expand(n, 3)
        self.action_spec = Bounded(
            low=low.clone(), high=high.clone(),
            shape=(n, 3),
            dtype=torch.float32,
        )
        self.reward_spec = Unbounded(shape=(n, 1), dtype=torch.float32)
        self.done_spec = Composite(
            done=Bounded(low=0, high=1, shape=(n, 1), dtype=torch.bool),
            terminated=Bounded(low=0, high=1, shape=(n, 1), dtype=torch.bool),
            truncated=Bounded(low=0, high=1, shape=(n, 1), dtype=torch.bool),
            shape=(n,),
        )

    def _set_seed(self, seed: int | None) -> None:
        self._rng = torch.Generator(device=self.device)
        if seed is not None:
            self._rng.manual_seed(seed)

    def show(self):
        self.ir_env.show()
