import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import sys
import os
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
import yaml
from srl_mpc.srl_mpc import SRL_MPC
import irsim
import shapely
from srl_mpc.training.script.kinematics_utils import (
    action_speed,
    align_mpc_arrival_thresholds,
    has_arrived,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import core.trans_interact_wm as model_v2
import core.interact_wm as model_v3
from training.script.policy import ActorNet, CriticNet, Encoder


ROOT_PATH = Path(__file__).resolve().parent.parent.parent.parent
WM_MODEL_VERSION = 'model_v3'
WM_MODEL_DIR = ROOT_PATH / 'worldmodel' / 'model' / WM_MODEL_VERSION

CONFIG_DIR =  ROOT_PATH / 'srl_mpc' / 'training' / 'config'
TRAIN_YAML = CONFIG_DIR / 'joint_train.yaml'
ENV_YAML = CONFIG_DIR / 'env.yaml'
CONTROLLER_YAML = CONFIG_DIR / 'controller.yaml'

PAPER_EVALUATION_PROTOCOL = "paper-20260507"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


REWARD_CONFIG = {
    "state_cost":    {"enabled": False,  "weight": 0.01,  "sign": -1, "desc": "path deviation penalty"},
    "goal_velocity": {"enabled": False,   "weight": 0.05,   "sign": +1, "desc": "v · cos(subgoal, final_goal); 0 when no subgoal is active"},
    # progress weight raised 0.1 → 0.3 for stronger goal-pull signal.
    # 50-step approach now contributes +1.5 (vs +0.5 before), comparable to
    # other dense terms.
    "progress":      {"enabled": False,    "weight": 0.3,    "sign": +1, "desc": "(prev_dist - curr_dist) to final goal: rewards net approach, allows detours"},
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


class Joint_Trainer:
    def __init__(self, train_yaml, controller_yaml, env_yaml):
        with open(train_yaml, "r") as f:
            train_config = yaml.safe_load(f) or {}

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Enviroment
        self.seed = train_config.get("seed", 100)
        self.max_steps = train_config.get("max_steps", 500)
        self.step_time = train_config.get("step_time",  0.1)
        self.display = train_config.get("display", False)
        self.ir_env = irsim.make(
            env_yaml,
            display=self.display,
            seed=self.seed,
        )

        self.n_robots = len(self.ir_env.robot_list)
        self.n_obstacles = len(self.ir_env.obstacle_list)
        robots = [
            r for r in getattr(self.ir_env, "robot_list", [])
            if getattr(r, "kinematics", None)
        ]
        obstacles = [
            o for o in getattr(self.ir_env, "obstacle_list", [])
            if getattr(o, "kinematics", None)
        ]
        peers = robots + obstacles

        self.data_replaybuffer = []

        # Controller
        self.quiet = False
        self.paper_protocol = PAPER_EVALUATION_PROTOCOL
        self.controller = SRL_MPC.init_from_yaml(peers, controller_yaml)
        if not self.paper_protocol:
            align_mpc_arrival_thresholds(self.controller, peers)

        WS_THETA_FIXED = 0.01
        WS_MIN, WS_MAX = 0.01, 1.0
        WU_MIN, WU_MAX = 0.1, 10.0
        SD_MIN, SD_MAX = 0.2, 1.0
        for i in range(self.n_robots):
            self.controller.set_adjust_params(i, ws_theta=WS_THETA_FIXED)

        # World Model parameters
        self.lr_wm = train_config.get("lr_wm",  1e-3)
        self.history_step = train_config.get("history_step",  5)
        self.image_step = train_config.get("image_step",  5)
        self.v_max_r = train_config.get("v_max_r",  2.0)
        self.v_max_o = train_config.get("v_max_o",  2.0)
        self.o_acc_max = train_config.get("o_acc_max",  2.0)
        self.w_max = train_config.get("w_max",  3.14)
        self.world_size = train_config.get("world_size",  10)

        self.r_mov_max = self.step_time * self.v_max_r
        self.r_movw_max = self.w_max * self.step_time
        self.o_mov_max = self.step_time * (self.v_max_o + self.v_max_r)
        self.o_vd_max = self.o_acc_max

        # PPO Parameters
        self.gamma = train_config.get("gamma", 0.99)
        self.lmbda = train_config.get("lmbda", 0.95)
        self.clip_epsilon = train_config.get("clip_epsilon", 0.2)
        self.entropy_coeff = train_config.get("entropy_coeff", 0.01)
        self.lr_ppo = train_config.get("lr_ppo",  1e-3)
        self.lr_step_size = train_config.get("lr_wm",  300)
        self.lr_decay_factor = train_config.get("lr_wm",  0.8)
        self.initial_policy = train_config.get("initial_policy",  None)

        _r = self.controller.robots[0]
        mu_dim = 3 * _r.neighbor_num * _r.T # 75
        context_dim = 4
        obs_dim = mu_dim + context_dim
        self.T = _r.T
        self.max_neighbor = _r.neighbor_num
        encoder = Encoder(mu_dim, context_dim, neighbor_num=self.max_neighbor, T=self.T)
        self.policy, self.critic = ActorNet(encoder), CriticNet(encoder)

        self.initial_policy_checkpoint: Path | None = None
        if self.initial_policy:
            initial_path = Path(self.initial_policy).expanduser().resolve()
            if not initial_path.is_file():
                raise FileNotFoundError(
                    f"Initial policy checkpoint not found: {initial_path}"
                )
            state_dict = torch.load(
                initial_path,
                map_location=self.device,
                weights_only=True,
            )
            self.policy.load_state_dict(state_dict, strict=True)
            self.initial_policy_checkpoint = initial_path
            print(f"  >> policy warm-started from: {initial_path}")

        self.advantage_module = GAE(
            gamma=self.gamma,
            lmbda=self.lmbda,
            value_network=self.critic,
            average_gae=True,
        )
        self.loss_module = ClipPPOLoss(
            actor_network=self.policy,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coeff,
            normalize_advantage=True,
        )
        self.optimizer = torch.optim.Adam(self.loss_module.parameters(), lr=self.lr_ppo)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.lr_step_size,
            gamma=self.lr_decay_factor,
        )

        self.wm_train_dataset = None
        self.imagination_dataset = None

    def _load_policy_model(self, model_path):
        # Load checkpoint
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        try:
            self.policy.load_state_dict(state_dict)
        except RuntimeError as e:
            print(f"ERROR: Cannot load checkpoint — architecture mismatch.\n"
                  f"The saved model was likely trained with a different network.\n"
                  f"Please retrain with the current architecture first.\n\n{e}")
            self.ir_env.close()
            return

    def _compute_reward(self):
        pass

    def _policy_observation_speed(self, robot, *, paper_protocol: bool) -> float:
        """Return the policy's velocity feature under the selected protocol."""
        if paper_protocol:
            return float(robot.cur_vel_array[0, 0])
        return action_speed(robot.object, robot.cur_vel_array[:, 0])

    def _get_obs(self):
        """Build observation tensor for all robots. Must mirror IRSimEnv._get_obs."""
        rows = []
        for i in range(self.n_robots):
            robot = self.controller.robots[i]
            mu_dir = robot.sort_mu                       # (2, neighbor_num * T)
            mu_dist = robot.sort_dist_all                # (neighbor_num * T,)
            mu = np.vstack([mu_dir, mu_dist.reshape(1, -1)]).flatten()
            # The paper checkpoint was trained and evaluated with the signed
            # differential-drive forward velocity.  Keep that exact feature in
            # paper mode; ``action_speed`` is retained for the newer mixed-
            # kinematics benchmark protocol where speed is a magnitude.
            lin_vel = self._policy_observation_speed(
                robot, paper_protocol=self.paper_protocol
            )

            self_obs = np.array([
                lin_vel,                    # 0 lin_vel            (m/s)
                robot.ws_pos,               # 1 ws_pos             (weight)
                robot.wu,                   # 2 wu                 (weight)
                robot.safety_distance,      # 3 safety_distance    (m, RL-tuned)
            ])
            rows.append(np.concatenate([self_obs, mu]))
        return torch.tensor(np.stack(rows), dtype=torch.float32, device=self.device)

    def get_world_verts(self, obj):
        if getattr(obj.gf, 'original_vertices', None) is not None:
            local_verts = obj.gf.original_vertices
        else:
            geo = obj.gf._original_geometry
            if hasattr(geo, 'exterior'):
                local_verts = np.array(geo.exterior.coords).T
            else:
                local_verts = np.array(geo.coords).T
        x, y, theta = obj.state[:3, 0]
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        return (R @ local_verts) + np.array([[x], [y]])

    def calc_gsf_single(self, ego_data, obs_data):
        p_ego = ego_data['state'][:2]
        p_obs = obs_data['state'][:2]
        ego_is_circle = (ego_data['shape'] == 'circle')
        obs_is_circle = (obs_data['shape'] == 'circle')

        if ego_is_circle and obs_is_circle:
            vec = p_ego - p_obs
            n = np.linalg.norm(vec)
            mu = vec / n if n > 1e-9 else np.array([1.0, 0.0])
            d = n - ego_data['radius'] - obs_data['radius']
        elif not ego_is_circle and obs_is_circle:
            vec = p_ego - p_obs
            n = np.linalg.norm(vec)
            mu = vec / n if n > 1e-9 else np.array([1.0, 0.0])
            d = n - float(np.max(ego_data['verts'].T @ mu)) - obs_data['radius']
        elif ego_is_circle and not obs_is_circle:
            vec = p_ego - p_obs
            n = np.linalg.norm(vec)
            mu = vec / n if n > 1e-9 else np.array([1.0, 0.0])
            d = n - ego_data['radius'] - float(np.max(obs_data['verts'].T @ mu))
        else:
            line = shapely.shortest_line(ego_data['geo'], obs_data['geo'])
            c0 = np.array(line.coords[0])
            c1 = np.array(line.coords[1])
            vec = c0 - c1
            n = np.linalg.norm(vec)
            mu = vec / n if n > 1e-9 else np.array([1.0, 0.0])
            d = float(mu @ (p_ego - p_obs)
                      - float(np.max(ego_data['verts'].T @ mu))
                      - float(np.max(obs_data['verts'].T @ mu)))
        return d, float(mu[0]), float(mu[1])

    def _collect_datas(self, ep_robot_data, ep_obs_data):
        H = len(ep_robot_data[self.ir_env.robot_list[0].id]) - 1
        if H < 10:
            return None

        ep_all_data = {**ep_robot_data, **ep_obs_data}
        all_objects = self.ir_env.robot_list + self.ir_env.obstacle_list
        n_all = len(all_objects)

        # pairwise geometric features (n_all, n_all, H, 5)
        # [p_i - p_j, gsf_d, gsf_x, gsf_y] so direction is i <- j consistent with GSF mu
        geo_features_raw = np.zeros((n_all, n_all, H, 5), dtype=np.float32)
        for i, obj_i in enumerate(all_objects):
            traj_i = ep_all_data[obj_i.id]
            for j, obj_j in enumerate(all_objects):
                if i == j:
                    continue
                traj_j = ep_all_data[obj_j.id]
                for t in range(H):
                    step_i = traj_i[t]
                    step_j = traj_j[t]
                    gsf_d, gsf_x, gsf_y = self.calc_gsf_single(step_i, step_j)
                    geo_features_raw[i, j, t] = [
                        step_i['state'][0] - step_j['state'][0],
                        step_i['state'][1] - step_j['state'][1],
                        gsf_d, gsf_x, gsf_y,
                    ]

        dataset_episode = []
        for ego_robot in self.ir_env.robot_list:
            ego_id = ego_robot.id
            ego_idx = all_objects.index(ego_robot)

            ego_traj = ep_robot_data[ego_id]
            ego_states = np.array([s['state'] for s in ego_traj], dtype=np.float32)
            ego_actions = np.array([s['velocity'] for s in ego_traj], dtype=np.float32)

            ego_next_actions = ego_actions[1:]  # (H, 2)
            ego_actions_cur = ego_actions[:-1]  # (H, 2)
            ego_states_cur = ego_states[:-1]  # (H, 3)
            ego_states_cur = np.concatenate([ego_states_cur, ego_actions_cur], axis=-1)  # (H, 5)

            perm = [ego_idx] + [k for k in range(n_all) if k != ego_idx]
            geo_features = geo_features_raw[np.ix_(perm, perm)]

            neighbors_features = []
            for k in perm[1:]:
                other = all_objects[k]
                other_traj = ep_all_data[other.id]
                other_states = np.array([s['state'] for s in other_traj], dtype=np.float32)
                other_vel_xy = np.array([s['velocity_xy'] for s in other_traj], dtype=np.float32)
                other_feat_seq = np.concatenate(
                    [other_states[:-1, :2], other_vel_xy[:-1, :]], axis=-1
                )
                neighbors_features.append(other_feat_seq)

            neighbors_features = np.array(neighbors_features, dtype=np.float32).transpose(1, 0, 2)

            sample = {
                'ego_state': ego_states_cur,
                'ego_action': ego_next_actions,
                'neighbor_states': neighbors_features,
                'geo_info': geo_features,
                'ego_idx': ego_idx,
            }
            dataset_episode.append(sample)

        self.data_replaybuffer.append(dataset_episode)

    def split_sliding_window(self, seq_list, window_size):
        seq_list = np.asarray(seq_list)
        T = seq_list.shape[0]
        remaining_shape = seq_list.shape[1:]

        N = T - window_size + 1
        if N <= 0:
            return (np.empty((0, self.H, *remaining_shape)),
                    np.empty((0, *remaining_shape)))

        slices = np.stack([seq_list[i: i + window_size] for i in range(N)], axis=0)
        return slices[:, :self.H], slices[:, self.H:]

    def _nomalization(self, norm_flag, r_input_tensor, a_input_tensor,
                      o_input_tensor, r_label, o_label,
                      a_future_tensor, a_future_next_tensor):
        # robot input [x, y, theta]
        r_shape = r_input_tensor.shape
        r_flat = r_input_tensor.reshape(-1, 3)
        if norm_flag:
            xy_n = r_flat[:, :2] / self.world_size
            th_n = r_flat[:, 2:3] / np.pi
        else:
            xy_n = r_flat[:, :2] * self.world_size
            th_n = r_flat[:, 2:3] * np.pi
        r_norm = torch.cat([xy_n, th_n], dim=1).reshape(r_shape)

        # robot action [v, w]
        a_shape = a_input_tensor.shape
        a_flat = a_input_tensor.reshape(-1, 2)
        if norm_flag:
            a_n = torch.stack([a_flat[:, 0] / self.v_max_r,
                               a_flat[:, 1] / self.w_max], dim=1)
        else:
            a_n = torch.stack([a_flat[:, 0] * self.v_max_r,
                               a_flat[:, 1] * self.w_max], dim=1)
        a_norm = a_n.reshape(a_shape)

        # 5-dim robot tensor
        r_input_5d_norm = torch.cat([r_norm, a_norm], dim=-1)

        # robot label [dx, dy, dtheta]
        rl_shape = r_label.shape
        rl_flat = r_label.reshape(-1, 3)
        if norm_flag:
            rl_xy = rl_flat[:, :2] / self.r_mov_max
            rl_th = rl_flat[:, 2:3] / self.r_movw_max
        else:
            rl_xy = rl_flat[:, :2] * self.r_mov_max
            rl_th = rl_flat[:, 2:3] * self.r_movw_max
        r_label_norm = torch.cat([rl_xy, rl_th], dim=1).reshape(rl_shape)

        # obstacle input [x, y, vx, vy]
        o_shape = o_input_tensor.shape
        o_flat = o_input_tensor.reshape(-1, 4)
        if norm_flag:
            o_xy = o_flat[:, :2] / self.world_size
            o_v = o_flat[:, 2:4] / self.v_max_o
        else:
            o_xy = o_flat[:, :2] * self.world_size
            o_v = o_flat[:, 2:4] * self.v_max_o
        o_input_norm = torch.cat([o_xy, o_v], dim=1).reshape(o_shape)

        # obstacle label [dx, dy, dvx, dvy]
        ol_shape = o_label.shape
        ol_flat = o_label.reshape(-1, 4)
        if norm_flag:
            ol_pos = ol_flat[:, :2] / self.o_mov_max
            ol_vel = ol_flat[:, 2:4] / self.o_vd_max
        else:
            ol_pos = ol_flat[:, :2] * self.o_mov_max
            ol_vel = ol_flat[:, 2:4] * self.o_vd_max
        o_label_norm = torch.cat([ol_pos, ol_vel], dim=1).reshape(ol_shape)

        # future action [v, w]
        af_shape = a_future_tensor.shape
        af_flat = a_future_tensor.reshape(-1, 2)
        if norm_flag:
            af_n = torch.stack([af_flat[:, 0] / self.v_max_r,
                                af_flat[:, 1] / self.w_max], dim=1)
        else:
            af_n = torch.stack([af_flat[:, 0] * self.v_max_r,
                                af_flat[:, 1] * self.w_max], dim=1)
        a_future_norm = af_n.reshape(af_shape)

        # next-step action sequence for rollout [v, w]
        afn_shape = a_future_next_tensor.shape
        afn_flat = a_future_next_tensor.reshape(-1, 2)
        if norm_flag:
            afn_n = torch.stack([afn_flat[:, 0] / self.v_max_r,
                                 afn_flat[:, 1] / self.w_max], dim=1)
        else:
            afn_n = torch.stack([afn_flat[:, 0] * self.v_max_r,
                                 afn_flat[:, 1] * self.w_max], dim=1)
        a_future_next_norm = afn_n.reshape(afn_shape)

        return (r_input_5d_norm, o_input_norm,
                r_label_norm, o_label_norm,
                a_future_norm, a_future_next_norm)

    def disposal_datas(self):
        all_r_input_3d = []
        all_a_input = []
        all_o_input = []
        all_r_label = []
        all_o_label = []
        all_a_future = []
        all_a_future_next = []
        all_geo_input = []
        all_geo_future_next = []

        max_r_dp, max_r_dtheta = 0.0, 0.0
        max_dv = 0.0

        window_size = self.history_step + self.image_step

        for ep_datas in self.data_replaybuffer:
            for data in ep_datas:
                r_state_full = data['ego_state']  # (T, 5)
                r_action_next = data['ego_action']  # (T, 2)
                o_state = data['neighbor_states']  # (T, M, 4)
                geo_info = data['geo_info']  # (n_all, n_all, T, 5)

                T = r_state_full.shape[0]
                if T > 1:
                    dp = np.abs(np.diff(r_state_full[:, :2], axis=0)).max()
                    max_r_dp = max(max_r_dp, float(dp))

                    d_theta_arr = np.diff(r_state_full[:, 2], axis=0)
                    d_theta_arr = (d_theta_arr + np.pi) % (2 * np.pi) - np.pi
                    d_theta = np.abs(d_theta_arr).max()
                    max_r_dtheta = max(max_r_dtheta, float(d_theta))

                    v = o_state[:, :, 2:4]
                    dv = np.abs(np.diff(v, axis=0)).max()
                    max_dv = max(max_dv, float(dv))

                r_input_3d_full = r_state_full[:, :3]
                a_input_full = r_state_full[:, 3:5]

                r_input_3d = r_input_3d_full[:, None, :]
                a_input_t = a_input_full[:, None, :]
                a_future_t = r_action_next[:, None, :]

                r_input_h, r_state_label = self.split_sliding_window(r_input_3d, window_size)
                a_input_h, _ = self.split_sliding_window(a_input_t, window_size)
                a_future_h, a_future_label = self.split_sliding_window(a_future_t, window_size)
                o_input_h, o_state_label = self.split_sliding_window(o_state, window_size)

                if r_input_h.shape[0] == 0 or a_future_label.shape[0] == 0:
                    continue

                # next-step action sequence for rollout: a_H, a_{H+1}, ..., a_{H+p_H-1}
                a_future_next = np.concatenate(
                    [a_future_h[:, -1:, :, :], a_future_label[:, :-1, :, :]], axis=1
                )  # (N, p_H, 1, 2)

                # robot label
                r_pre = np.concatenate([r_input_h[:, -1:, :], r_state_label[:, :-1, :]], axis=1)
                r_label = r_state_label - r_pre
                r_label[..., 2] = (r_label[..., 2] + np.pi) % (2 * np.pi) - np.pi

                # obstacle label
                o_pre = np.concatenate([o_input_h[:, -1:, :, :], o_state_label[:, :-1, :, :]], axis=1)
                o_label = o_state_label - o_pre

                # geo_h
                geo_tfirst = geo_info.transpose(2, 0, 1, 3)  # (T, n_all, n_all, 5)
                # geo_h:(H, n_all, n_all, 5), geo_next :(p_H, n_all,n_all, 5)
                geo_h, geo_next = self.split_sliding_window(geo_tfirst, window_size)

                all_r_input_3d.append(r_input_h)
                all_a_input.append(a_input_h)
                all_o_input.append(o_input_h)
                all_r_label.append(r_label)
                all_o_label.append(o_label)
                all_a_future.append(a_future_h)
                all_a_future_next.append(a_future_next)
                all_geo_input.append(geo_h)
                all_geo_future_next.append(geo_next)

        if len(all_r_input_3d) == 0:
            print("No valid data!")
            return

        if max_dv > 1e-6:
            self.o_vd_max = float(max_dv)

        r_input_3d_np = np.concatenate(all_r_input_3d, axis=0)
        a_input_np = np.concatenate(all_a_input, axis=0)
        o_input_np = np.concatenate(all_o_input, axis=0)
        r_label_np = np.concatenate(all_r_label, axis=0)
        o_label_np = np.concatenate(all_o_label, axis=0)
        a_future_np = np.concatenate(all_a_future, axis=0)
        a_future_next_np = np.concatenate(all_a_future_next, axis=0)
        geo_input_np = np.concatenate(all_geo_input, axis=0)
        geo_future_np = np.concatenate(all_geo_future_next, axis=0)

        r_input_tensor = torch.tensor(r_input_3d_np, dtype=torch.float32).transpose(1, 2)
        a_input_tensor = torch.tensor(a_input_np, dtype=torch.float32).transpose(1, 2)
        o_input_tensor = torch.tensor(o_input_np, dtype=torch.float32).transpose(1, 2)
        r_label_tensor = torch.tensor(r_label_np, dtype=torch.float32).squeeze(2)
        o_label_tensor = torch.tensor(o_label_np, dtype=torch.float32).transpose(1, 2)
        a_future_tensor = torch.tensor(a_future_np, dtype=torch.float32).transpose(1, 2)
        a_future_next_tensor = torch.tensor(a_future_next_np, dtype=torch.float32).transpose(1, 2)
        geo_input_tensor = torch.tensor(geo_input_np, dtype=torch.float32).permute(0, 2, 3, 1, 4)
        geo_future_tensor = torch.tensor(geo_future_np, dtype=torch.float32).permute(0, 2, 3, 1, 4)

        norm_flag = True
        (r_input_5d_norm, o_input_norm, r_label_norm, o_label_norm,
         a_future_norm, a_future_next_norm) = self._nomalization(
            norm_flag, r_input_tensor, a_input_tensor, o_input_tensor,
            r_label_tensor, o_label_tensor, a_future_tensor, a_future_next_tensor
        )

        # geo normalization
        g_flat = geo_input_tensor.reshape(-1, 5)
        g_f_flat = geo_future_tensor.reshape(-1, 5)
        if norm_flag:
            g_rel = g_flat[:, 0:2] / self.world_size
            g_d = g_flat[:, 2:3] / self.world_size
            g_rel_f = g_f_flat[:,0:2] / self.world_size
            g_d_f = g_f_flat[:, 2:3] / self.world_size
        else:
            g_rel = g_flat[:, 0:2] * self.world_size
            g_d = g_flat[:, 2:3] * self.world_size
            g_rel_f = g_f_flat[:, 0:2] * self.world_size
            g_d_f = g_f_flat[:, 2:3] * self.world_size
        g_dir = g_flat[:, 3:5]
        g_dir_f = g_f_flat[:, 3:5]
        geo_norm = torch.cat([g_rel, g_d, g_dir], dim=1).reshape(geo_input_tensor.shape)
        geo_future_norm = torch.cat([g_rel_f, g_d_f, g_dir_f], dim=1).reshape(geo_future_tensor.shape)

        self.wm_train_dataset = torch.utils.data.TensorDataset(
            r_input_5d_norm,
            o_input_norm,
            r_label_norm,
            o_label_norm,
            a_future_norm,
            a_future_next_norm,
            geo_norm,
            geo_future_norm
        )
        self.imagination_dataset = torch.utils.data.TensorDataset(
            r_input_5d_norm,
            o_input_norm,
            a_future_norm,
            geo_norm,
        )

    def env_interact(self, episodes, max_steps_interact=None):

        arrived = [False] * self.n_robots
        collided = [False] * self.n_robots
        arrival_step: list[int | None] = [None] * self.n_robots  # step at which each robot arrived

        if max_steps_interact is None:
            max_steps_interact = self.max_steps

        self.data_replaybuffer = []
        for ep in range(episodes):
            self.ir_env.set_random_seed(self.seed + ep)
            self.ir_env.reset(random=True)

            obstacles_now = [
                o for o in getattr(self.ir_env, "obstacle_list", [])
                if getattr(o, "kinematics", None)
            ]
            robot_now = [
                r for r in getattr(self.ir_env, "robot_list", [])
                if getattr(r, "kinematics", None)
            ]

            ep_robot_data = {r.id: [] for r in self.ir_env.robot_list}
            ep_obs_data = {o.id: [] for o in self.ir_env.obstacle_list}

            for step in range(max_steps_interact):
                # Get policy actions

                actions_mpc = self.controll_action()
                # Render BEFORE ir_env.step so both the robot sprite and the
                # state_k-anchored ref path are drawn at state_k. Stepping
                # first would advance the robot to state_{k+1} while ref_s
                # still points to state_k, producing a one-frame visual lag.
                # Display: find stalled robot (or first active) and show its params
                if self.display:
                    # Find first stalled robot, or first active robot
                    focus_idx = None
                    for i in range(self.n_robots):
                        if arrived[i] or collided[i]:
                            continue
                        vel = action_speed(
                            self.ir_env.robot_list[i],
                            self.controller.robots[i].cur_vel_array[:, 0],
                        )
                        if vel < 0.1:
                            focus_idx = i
                            break
                    if focus_idx is None:
                        # No stalled robot, show first active
                        for i in range(self.n_robots):
                            if not arrived[i] and not collided[i]:
                                focus_idx = i
                                break

                    if focus_idx is not None:
                        r = self.controller.robots[focus_idx]
                        self.ir_env.set_title(
                            f"R{focus_idx}: wp={r.ws_pos:.2f} wu={r.wu:.1f} "
                            f"sd={r.safety_distance:.2f}"
                        )

                    # Plot focused robot's ref path and MPC path
                    ax = self.ir_env._env_plot.ax if hasattr(self.ir_env, '_env_plot') else None
                    if ax is not None:
                        # Remove previous markers
                        for attr in ['_ref_path_line', '_mpc_path_line']:
                            obj = getattr(self.ir_env, attr, None)
                            if obj is not None:
                                obj.remove()
                                setattr(self.ir_env, attr, None)

                        if focus_idx is not None:
                            fr = self.controller.robots[focus_idx]

                            # Reference path (green dashed)
                            ref_path = fr.ref_s[:2, :]  # (2, T+1)
                            self.ir_env._ref_path_line = ax.plot(
                                ref_path[0], ref_path[1], 'g--', linewidth=1.5, zorder=9
                            )[0]

                            # MPC predicted path (red solid)
                            mpc_path = fr.nom_s[:2, :]  # (2, T+1)
                            self.ir_env._mpc_path_line = ax.plot(
                                mpc_path[0], mpc_path[1], 'r-', linewidth=1.5, zorder=9
                            )[0]

                for r in self.ir_env.robot_list:
                    ep_robot_data[r.id].append({
                        'state': r.state.copy().flatten(),
                        'velocity': r.velocity.copy().flatten(),
                        'velocity_xy': r.velocity_xy.copy().flatten(),
                        'geo': r.geometry,
                        'verts': self.get_world_verts(r) if r.shape != 'circle' else None,
                        'shape': r.shape,
                        'radius': getattr(r, 'radius', 0.0),
                    })
                for o in self.ir_env.obstacle_list:
                    ep_obs_data[o.id].append({
                        'state': o.state.copy().flatten(),
                        'velocity_xy': o.velocity_xy.copy().flatten(),
                        'geo': o.geometry,
                        'verts': self.get_world_verts(o) if o.shape != 'circle' else None,
                        'shape': o.shape,
                        'radius': getattr(o, 'radius', 0.0),
                    })

                self.ir_env.render()

                # Advance the simulator AFTER rendering so the drawn robot
                # matches the ref path (both at state_k). Collision flags
                # are populated during this step and read immediately below.
                self.ir_env.step(actions_mpc)

                # Re-check arrival on POST-step states. Without this, a robot
                # that transitions "not arrived" → "arrived" during ir_env.step
                # is still absent from the pre-step metrics. If such a robot
                # incidentally brushes a neighbor
                # on the same step, ir-sim sets collision_flag=True and we'd
                # mis-classify the arrival as a collision.
                post_states = (
                        [r.state for r in self.ir_env.robot_list]
                        + [o.state for o in obstacles_now]
                )
                self.controller.robots.check_arrive(post_states)
                # Only the first n_robots peers are main robots; obstacles
                # are auto-driven and not measured for arrival.
                post_arrive = (
                    [robot.arrive for robot in self.controller.robots[:self.n_robots]]
                    if self.paper_protocol
                    else [
                        has_arrived(robot)
                        for robot in self.ir_env.robot_list[:self.n_robots]
                    ]
                )

                # Check arrivals and collisions (arrival takes precedence — a
                # robot that arrived this step is counted as arrival even if
                # it incidentally registered a collision flag).
                new_collision_this_step = False
                for i in range(self.n_robots):
                    if arrived[i] or collided[i]:
                        continue
                    if post_arrive[i]:
                        arrived[i] = True
                        arrival_step[i] = step + 1
                        if not self.quiet:
                            print(f"  [step {step + 1}] Robot {i} arrived")
                    elif self.ir_env.robot_list[i].collision:
                        collided[i] = True
                        new_collision_this_step = True
                        if not self.quiet:
                            # Diagnostic: which neighbor caused the collision
                            # and the geometric distance between them. Useful
                            # to debug "I didn't see a collision but it's
                            # reported" — typically a brief tangent overlap
                            # in the post-step state that wasn't rendered.
                            ego = self.ir_env.robot_list[i]
                            other_names = [o.name for o in getattr(ego, "collision_obj", [])]
                            ego_pos = ego.state[:2, 0]
                            dist_strs = []
                            for o in getattr(ego, "collision_obj", []):
                                op = o.state[:2, 0]
                                d = float(np.linalg.norm(ego_pos - op))
                                dist_strs.append(f"{o.name}@{d:.3f}m")
                            print(f"  [step {step + 1}] Robot {i} collided "
                                  f"with {other_names} (center-dist: {', '.join(dist_strs)})")

                # If any collision fired this step, render the POST-step state
                # so the user actually sees the collision before the episode
                # breaks. Without this, the last rendered frame is state_k
                # (pre-step, no overlap) and the colliding state_{k+1} is
                # invisible — easy to mistake for a false-positive.
                if self.display and new_collision_this_step:
                    try:
                        self.ir_env.render()
                    except Exception:
                        pass

                # End episode: all arrived, or any collision
                if any(collided) or all(a or c for a, c in zip(arrived, collided)):
                    break

            self._collect_datas(ep_robot_data, ep_obs_data)

        # Prepare World model datas format




    def worldmodel_online_update(self):
        pass

    def controll_action(self):
        WS_MIN, WS_MAX = 0.01, 1.0
        WU_MIN, WU_MAX = 0.1, 10.0
        SD_MIN, SD_MAX = 0.2, 1.0

        arrived = [False] * self.n_robots
        collided = [False] * self.n_robots
        arrival_step: list[int | None] = [None] * self.n_robots  # step at which each robot arrived
        speed_sum = [0.0] * self.n_robots  # running Σ|v| while active
        speed_count = [0] * self.n_robots  # step count while active
        action_history = []

        obs = self._get_obs()
        policy_out = self.policy(obs)  # (n_robots, 3): (Δws_pos, Δwu, Δsafety_distance)
        if isinstance(policy_out, tuple) and len(policy_out) == 2:
            mean, std = policy_out
        else:
            mean, std = policy_out, None

        # Sample-Action
        if std is not None:
            dist = torch.distributions.Normal(mean, std)
            action = dist.rsample()
        else:
            action = mean
        action_history.append(action)

        # Apply delta actions only to active robots (mirrors env.py).
        for i in range(self.n_robots):
            if arrived[i] or collided[i]:
                continue
            robot = self.controller.robots[i]
            ws_pos = float(np.clip(robot.ws_pos + action[i, 0].item(), WS_MIN, WS_MAX))
            wu = float(np.clip(robot.wu + action[i, 1].item(), WU_MIN, WU_MAX))
            sd = float(np.clip(robot.safety_distance + action[i, 2].item(),
                               SD_MIN, SD_MAX))
            self.controller.set_adjust_params(i, ws_pos=ws_pos, wu=wu, safety_distance=sd)

        # Run check_arrive + update_ipath; pass states for ALL peers
        # so SRL_MPC's avoidance sees the wandering obstacles too.
        states = (
                [r.state for r in self.ir_env.robot_list]
                + [o.state for o in self.ir_env.obstacle_list]
        )
        self.controller.robots.check_arrive(states)
        if self.controller.update_ipath:
            self.controller.update_robots_ipath_from_current_state()

        # Run solver
        receding_state_list, receding_action_list = self.controller.solver(states)
        # Trim to main-robot actions for ir_env.step (obstacles are
        # auto-driven by their behavior).
        actions_mpc = [a[:, 0:1] for a in receding_action_list[:self.n_robots]]

        # Zero out actions for arrived/collided robots; accumulate
        # linear-speed samples for still-active robots so we can report
        # a per-robot mean speed over its own active lifetime.
        for i in range(self.n_robots):
            if arrived[i] or collided[i]:
                actions_mpc[i] = np.zeros_like(actions_mpc[i])
            else:
                speed_sum[i] += action_speed(
                    self.ir_env.robot_list[i],
                    self.controller.robots[i].cur_vel_array[:, 0],
                )
                speed_count[i] += 1

        return actions_mpc

    def imagination_rollout(self):
        pass

    def rlnetwork_update(self):
        pass



if __name__ == "__main__":
    joint_trainer = Joint_Trainer(train_yaml=TRAIN_YAML, env_yaml=ENV_YAML, controller_yaml=CONTROLLER_YAML)
    joint_trainer.env_interact(episodes=1, max_steps_interact=100)
