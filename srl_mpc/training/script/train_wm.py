import torch
import numpy as np
import irsim
from pathlib import Path
import shapely
import matplotlib.pyplot as plt
import os
import sys
import time
import csv
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import core.trans_interact_wm as model_v2
import core.interact_wm as model_v3


ROOT_PATH = Path(__file__).resolve().parent.parent.parent.parent
ENV_PATH = ROOT_PATH / "scenarios" / "wm_train" / "env.yaml"
SAVE_PATH = ROOT_PATH / 'worldmodel' / 'datas' / 'wm_train_data_seed_0_super.pt'

MODEL_VERSION = 'model_v3'
MODEL_DIR = ROOT_PATH / 'worldmodel' / 'model' / MODEL_VERSION

MAX_STEPS_PER_EP = 500
BASE_SEED = 0
V_MAX_R = 2.0
W_MAX_R = 3.14
V_MAX_O = 1.0
WORLD_SIZE = 10
STEP_TIME = 0.1
ACC_MAX_O = 2.0
ACC_MAX_R = 2.0

EPISODES = 100
NUM_EPISODES_COLLECT = 200
LR = 1e-4
BATCH_SIZE = 128
Trian_Predict_Step = 5

R_POS_W = 1
R_theta_W = 1
O_POS_W = 5
O_VEL_W = 5
O_LOSS_WEIGHT = 5

COLLECT_FLAG = False
TRAIN = False
VISUAL_MODEL = True
EVAL_TOTAL_TESTDATASET = False
BEST_VISUAL_NUM = 0
BAD_VISUAL_NUM = 0
RANDOM_VISUAL_NUM = 1
Visual_Predict_Step = 5

def check_env_path(env_path) -> Path:
    if env_path is None:
        raise ValueError("env_path is None")
    env_yaml = Path(env_path).expanduser().resolve()
    if not env_yaml.exists():
        raise FileNotFoundError(f"env yaml not exist: {env_yaml}")
    if env_yaml.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Must be .yaml or .yml")
    return env_yaml


def create_env_sim(env_yaml, seed=0):
    env_yaml = check_env_path(env_yaml)
    env = irsim.make(env_yaml, seed=seed)
    if env is None:
        raise ValueError("Simulation environment creation failed")
    return env


class WM_Collector():
    def __init__(self, save_path=None, env_path=None):
        self.save_path = SAVE_PATH
        self.env_path = ENV_PATH
        if env_path is not None:
            self.env_path = env_path
        if save_path is not None:
            self.save_path = save_path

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

    def collect_data(self):
        env = create_env_sim(self.env_path, seed=BASE_SEED)
        dataset = []
        print(f"Start collecting datas, need running {NUM_EPISODES_COLLECT} episodes...")

        for episode in range(NUM_EPISODES_COLLECT):
            env.set_random_seed(BASE_SEED + episode)
            env.reset(random=True)

            ep_robot_data = {r.id: [] for r in env.robot_list}
            ep_obs_data = {o.id: [] for o in env.obstacle_list}

            for step in range(MAX_STEPS_PER_EP):
                for r in env.robot_list:
                    ep_robot_data[r.id].append({
                        'state': r.state.copy().flatten(),
                        'velocity': r.velocity.copy().flatten(),
                        'velocity_xy': r.velocity_xy.copy().flatten(),
                        'geo': r.geometry,
                        'verts': self.get_world_verts(r) if r.shape != 'circle' else None,
                        'shape': r.shape,
                        'radius': getattr(r, 'radius', 0.0),
                    })
                for o in env.obstacle_list:
                    ep_obs_data[o.id].append({
                        'state': o.state.copy().flatten(),
                        'velocity_xy': o.velocity_xy.copy().flatten(),
                        'geo': o.geometry,
                        'verts': self.get_world_verts(o) if o.shape != 'circle' else None,
                        'shape': o.shape,
                        'radius': getattr(o, 'radius', 0.0),
                    })

                env.step()
                if env.done():
                    break

            H = len(ep_robot_data[env.robot_list[0].id]) - 1
            if H < 10:
                continue

            ep_all_data = {**ep_robot_data, **ep_obs_data}
            all_objects = env.robot_list + env.obstacle_list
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
            for ego_robot in env.robot_list:
                ego_id = ego_robot.id
                ego_idx = all_objects.index(ego_robot)

                ego_traj = ep_robot_data[ego_id]
                ego_states = np.array([s['state'] for s in ego_traj], dtype=np.float32)
                ego_actions = np.array([s['velocity'] for s in ego_traj], dtype=np.float32)

                ego_next_actions = ego_actions[1:]      # (H, 2)
                ego_actions_cur = ego_actions[:-1]      # (H, 2)
                ego_states_cur = ego_states[:-1]        # (H, 3)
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

            dataset.append(dataset_episode)
            if (episode + 1) % 10 == 0:
                print(f"Finish {episode + 1}/{NUM_EPISODES_COLLECT} episode, samples num: {len(dataset)}")

        env.end()
        print("\nSaving dataset...")
        torch.save(dataset, self.save_path)
        print(f"dataset path: {self.save_path}, samples num {len(dataset)}")
        if len(dataset) > 0:
            s0 = dataset[0][0]
            print("Each sample shape:")
            print(f"  Ego State:      {s0['ego_state'].shape}")
            print(f"  Ego Action:     {s0['ego_action'].shape}")
            print(f"  Neighbors:      {s0['neighbor_states'].shape}")
            print(f"  Geometry info:  {s0['geo_info'].shape}")
            print(f"  geo_info[0,0] max abs: {np.abs(s0['geo_info'][0, 0]).max():.6f}")


class WM_Trainer():
    def __init__(self, model_version=MODEL_VERSION, lr=1e-4,
                 acc_max_o=ACC_MAX_O, acc_max_r=ACC_MAX_R,
                 v_max_r=V_MAX_R, v_max_o=V_MAX_O, w_max=W_MAX_R,
                 world_size=WORLD_SIZE, step_time=STEP_TIME,
                 history_step=5, predict_step=Trian_Predict_Step,
                 batch_size=BATCH_SIZE, model_dir=MODEL_DIR,
                 data_path=SAVE_PATH, load_latest_model=True,
                 r_pos_weight=1.0, r_theta_weight=1.0,o_pos_weight=5.0,o_vel_weight=5.0):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.latest_model_path = None
        self.load_latest_model = load_latest_model
        self.start_epoch = 0

        self.data_path = data_path
        self.H = history_step
        self.p_H = predict_step
        self.batch_size = batch_size
        self.lr = lr

        self.model_version = model_version
        self.log_dir = self.model_dir.parent.parent / 'train_log' / model_version
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.v_max_r = v_max_r
        self.v_max_o = v_max_o
        self.o_acc_max = acc_max_o
        self.w_max = w_max
        self.world_size = world_size

        self.step_time = step_time
        self.r_mov_max = self.step_time * self.v_max_r
        self.r_movw_max = self.w_max * self.step_time
        self.o_mov_max = self.step_time * (self.v_max_o + self.v_max_r)
        self.o_vd_max = self.o_acc_max

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.test_dataset = None
        self.train_dataset = None

        if self.model_version == "model_v2":
            self.wm = model_v2.EnvPredictor()
        elif self.model_version == "model_v3":
            self.wm = model_v3.EnvPredictor()
        else:
            raise ValueError(f"Error model version: {self.model_version}")
        print(f"Model Version:{self.model_version}")

        self.loss_m1 = False
        self.r_pos_loss_weight = r_pos_weight
        self.r_theta_loss_weight = r_theta_weight
        self.o_vel_loss_weight = o_vel_weight
        self.o_pos_loss_weight = o_pos_weight
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.wm.parameters(), lr=self.lr)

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

    def _save_processed_dataset(self, cache_path, r_input_5d, o_input,
                                r_label, o_label, a_future, a_future_next, geo_h,geo_f,
                                meta):
        payload = {
            'meta': meta,
            'train': {
                'r_input_5d': r_input_5d,
                'o_input': o_input,
                'r_label': r_label,
                'o_label': o_label,
                'a_future': a_future,
                'a_future_next': a_future_next,
                'geo_h': geo_h,
                'geo_f':geo_f
            },
        }
        total_datas = r_input_5d.shape[0]
        train_data_len = int(total_datas * 0.8)
        payload['train_split'] = train_data_len
        torch.save(payload, cache_path)
        print(f"[Cache] Saved processed dataset to: {cache_path}")
        print(f"[Cache] total={total_datas}, train={train_data_len}, test={total_datas - train_data_len}")

    def _load_processed_dataset(self, cache_path):
        payload = torch.load(cache_path, weights_only=False)
        meta = payload['meta']
        tensors = payload['train']
        train_data_len = payload['train_split']

        # restore normalization scales
        self.o_vd_max = float(meta['o_vd_max'])
        self.o_mov_max = float(meta.get('o_mov_max', self.o_mov_max))
        self.max_r_dp = float(meta.get('max_r_dp', 0.0))
        self.max_r_dtheta = float(meta.get('max_r_dtheta', 0.0))
        self.max_dv = float(meta.get('max_dv', 0.0))

        r_input_5d = tensors['r_input_5d']
        o_input = tensors['o_input']
        r_label = tensors['r_label']
        o_label = tensors['o_label']
        a_future = tensors['a_future']
        a_future_next = tensors['a_future_next']
        geo_h = tensors['geo_h']
        geo_f = tensors['geo_f']

        train_dataset = torch.utils.data.TensorDataset(
            r_input_5d[:train_data_len],
            o_input[:train_data_len],
            r_label[:train_data_len],
            o_label[:train_data_len],
            a_future[:train_data_len],
            a_future_next[:train_data_len],
            geo_h[:train_data_len],
            geo_f[:train_data_len],
        )
        self.train_dataset = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        test_dataset = torch.utils.data.TensorDataset(
            r_input_5d[train_data_len:],
            o_input[train_data_len:],
            r_label[train_data_len:],
            o_label[train_data_len:],
            a_future[train_data_len:],
            a_future_next[train_data_len:],
            geo_h[train_data_len:],
            geo_f[train_data_len:],
        )
        self.test_dataset = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=True)

        self._loaded_meta = meta  # keep for printing

    def _print_data_info(self, loaded_from_cache=False):
        tag = "from cache" if loaded_from_cache else "fresh build"
        print(f"\n{'=' * 15} Data info ({tag}) {'=' * 15}")
        print(f"h_step:            {self._loaded_meta['h_step'] if loaded_from_cache else self.H}")
        print(f"p_H:               {self._loaded_meta['pre_step'] if loaded_from_cache else self.p_H}")
        print(f"max obstacle dv:   {getattr(self, 'max_dv', 0.0):.4f}")
        print(f"o_vd_max used:     {self.o_vd_max:.4f}")
        print(f"o_mov_max used:    {self.o_mov_max:.4f}")
        print(f"max r_dtheta:      {getattr(self, 'max_r_dtheta', 0.0):.4f}")
        print(f"max r_dp:          {getattr(self, 'max_r_dp', 0.0):.4f}")
        print(f"Total test samples: {len(self.test_dataset)}")
        print(f"Total train samples:{len(self.train_dataset)}")
        print(f"Device: {self.device}")

        if len(self.train_dataset.dataset) > 0:
            for name, t in zip(
                ['r_input_5d', 'o_input', 'r_label', 'o_label',
                 'a_future', 'a_f_next', 'geo_h'],
                self.train_dataset.dataset.tensors
            ):
                print(f"  {name:10s}: {tuple(t.shape[1:])}")
        print("=" * 60)

    def WM_DataLoader(self, dataset_path=None, h_step=None, pre_step=None,
                      use_cache=True, force_rebuild=False):
        if dataset_path is None:
            dataset_path = self.data_path
        if h_step is None:
            h_step = self.H
        if pre_step is None:
            pre_step = self.p_H

        if not os.path.exists(dataset_path):
            print(f"！！！！！！Dataset not found: {dataset_path}！！！！！！")
            return

        dataset_path = Path(dataset_path)
        cache_dir = dataset_path.parent / 'processed_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        # include H/P and a version tag so old caches are invalidated if normalization changes
        CACHE_VERSION = 'v2'
        cache_path = cache_dir / f"{dataset_path.stem}_H{h_step}_P{pre_step}_{CACHE_VERSION}.pt"

        # cache hits if file exists, not forcing rebuild, and cache is newer than raw data
        cache_valid = (
                use_cache
                and (not force_rebuild)
                and cache_path.exists()
                and cache_path.stat().st_mtime >= dataset_path.stat().st_mtime
        )

        if cache_valid:
            print(f"============== Loading processed cache: {cache_path} ===========")
            self._load_processed_dataset(cache_path)
            self.wm.to(self.device)
            self._print_data_info(loaded_from_cache=True)
            return

        print("============== Dataset is loading... ===========")
        self.raw_data = torch.load(dataset_path, weights_only=False)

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

        window_size = h_step + pre_step

        for ep_datas in self.raw_data:
            for data in ep_datas:
                r_state_full = data['ego_state']  # (T, 5)
                r_action_next = data['ego_action']  # (T, 2)
                o_state = data['neighbor_states']  # (T, M, 4)
                geo_info = data['geo_info']  # (n_all, n_all, T, 5)

                T = r_state_full.shape[0]
                M = o_state.shape[1]
                n_all = geo_info.shape[0]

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

        # ---- Save processed cache ----
        if use_cache:
            self._save_processed_dataset(
                cache_path,
                r_input_5d_norm, o_input_norm,
                r_label_norm, o_label_norm,
                a_future_norm, a_future_next_norm, geo_norm,geo_future_norm,
                meta={
                    'h_step': h_step,
                    'pre_step': pre_step,
                    'o_vd_max': self.o_vd_max,
                    'o_mov_max': self.o_mov_max,
                    'v_max_r': self.v_max_r,
                    'v_max_o': self.v_max_o,
                    'w_max': self.w_max,
                    'world_size': self.world_size,
                    'max_r_dp': max_r_dp,
                    'max_r_dtheta': max_r_dtheta,
                    'max_dv': max_dv,
                    'total_samples': int(r_input_5d_norm.shape[0]),
                    'cache_version': CACHE_VERSION,
                }
            )

        total_datas = r_input_5d_norm.shape[0]
        train_data_len = int(total_datas * 0.8)

        train_dataset = torch.utils.data.TensorDataset(
            r_input_5d_norm[:train_data_len],
            o_input_norm[:train_data_len],
            r_label_norm[:train_data_len],
            o_label_norm[:train_data_len],
            a_future_norm[:train_data_len],
            a_future_next_norm[:train_data_len],
            geo_norm[:train_data_len],
            geo_future_norm[:train_data_len]
        )
        self.train_dataset = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        test_dataset = torch.utils.data.TensorDataset(
            r_input_5d_norm[train_data_len:],
            o_input_norm[train_data_len:],
            r_label_norm[train_data_len:],
            o_label_norm[train_data_len:],
            a_future_norm[train_data_len:],
            a_future_next_norm[train_data_len:],
            geo_norm[train_data_len:],
            geo_future_norm[train_data_len:]
        )
        self.test_dataset = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=True)

        self.wm.to(self.device)
        self._print_data_info(loaded_from_cache=False)

    def get_latest_model(self):
        pth_files = list(self.model_dir.glob("*.pth"))
        if not pth_files:
            return None

        def _sort_key(f):
            stem = f.stem
            parts = stem.split("_")
            if len(parts) >= 3:
                timestamp = f"{parts[0]}_{parts[1]}"
                try:
                    epoch = int(parts[2])
                except ValueError:
                    epoch = 0
            else:
                timestamp = stem
                epoch = 0
            return (timestamp, epoch)

        return str(max(pth_files, key=_sort_key))

    def model_load(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = self.get_latest_model()
            if checkpoint_path is None:
                print("No model found in the directory to load.")
                return False

        if not os.path.exists(checkpoint_path):
            print(f"Fail to load, model path: {checkpoint_path} does not exist")
            return False

        print("\n", "="*20, "Loading Network Model", "="*20)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.wm.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch']
        self.latest_model_path = checkpoint_path
        print(f"Loaded checkpoint from {checkpoint_path}, previous loss: {checkpoint['loss']:.4f}, resuming from epoch {self.start_epoch}.")
        print("="*60)
        return True

    def save_model(self, epochs, avg_loss, timestamp):
        save_path = self.model_dir / f"{timestamp}_{epochs}.pth"
        checkpoint = {
            'epoch': epochs + self.start_epoch,
            'model_state_dict': self.wm.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': avg_loss,
        }
        torch.save(checkpoint, save_path)
        self.latest_model_path = str(save_path)
        print(f"Training Complete! Model saved to {save_path}")

    def Plot_Loss_Curve(self, log_file_path=None):
        if log_file_path is None:
            logs = list(self.log_dir.glob("*.csv"))
            if not logs:
                print("No log files found in train_log directory.")
                return
            log_file_path = max(logs, key=lambda f: f.stat().st_mtime)

        print(f"Loading log file: {log_file_path}")
        epochs, total_losses, r_losses, o_losses = [], [], [], []
        with open(log_file_path, mode='r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if len(row) >= 4:
                    epochs.append(int(row[0]))
                    total_losses.append(float(row[1]))
                    r_losses.append(float(row[2]))
                    o_losses.append(float(row[3]))

        if len(epochs) == 0:
            print("Log file is empty.")
            return

        plt.figure(figsize=(10, 6))
        plt.plot(epochs, total_losses, label='Total Loss', color='black', linewidth=2)
        plt.plot(epochs, r_losses, label='Robot Loss (R)', color='dodgerblue', linestyle='--')
        plt.plot(epochs, o_losses, label='Obstacle Loss (O)', color='orangered', linestyle='-.')
        plt.title("Training Loss Curve", fontsize=16)
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.yscale('log')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend(loc='best', fontsize=12)
        plt.tight_layout()
        plt.show()

    def Train(self, epochs=100):
        # Dataset Loading
        self.WM_DataLoader(h_step=self.H, pre_step=self.p_H)
        if self.train_dataset is None:
            print("Fail to load Dataset")
            return

        if self.load_latest_model:
            latest_model = self.get_latest_model()
            if latest_model:
                self.model_load(latest_model)

        print("\n", "=" * 40, "Create Training Log...", "=" * 40)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_file_path = self.log_dir / f"train_log_{timestamp}.csv"
        with open(log_file_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Total_Loss', 'R_Loss', 'O_Loss'])
        print(f"Log file created: {log_file_path}")

        print("\n", "=" * 40, "Start Training,waiting...", "=" * 40)
        for ep in range(epochs):
            self.wm.train()
            epoch_loss = 0.0
            epoch_r_loss = 0.0
            epoch_o_loss = 0.0
            epoch_o_loss_pos = 0.0
            epoch_o_loss_vel = 0.0
            batch_grad_norms = []

            for r_s, o_s, r_l, o_l, a_f, a_f_next, geo_h, geo_f in self.train_dataset:
                r_s = r_s.to(self.device)  # (B, 1, H, 5) [x, y, theta, v, w]
                o_s = o_s.to(self.device)  # (B, M, H, 4) [x, y, vx, vy]
                r_l = r_l.to(self.device)  # (B, p_H, 3)
                o_l = o_l.to(self.device)  # (B, M, p_H, 4)
                a_f = a_f.to(self.device)  # (B, 1, H, 2) [a_1..a_H]
                a_f_next = a_f_next.to(self.device)  # (B, 1, p_H, 2) [a_H..a_{H+p_H-1}]
                geo_h = geo_h.to(self.device)  # (B, n_all, n_all, H, 5)
                geo_f = geo_f.to(self.device)   # (B, n_all, n_all, p_H, 5)

                self.optimizer.zero_grad()
                total_loss = 0.0
                batch_r_loss = 0.0
                batch_o_loss = 0.0
                batch_o_loss_pos = 0.0
                batch_o_loss_vel = 0.0

                for step in range(self.p_H):
                    # decoder needs current next action (a_H for step=0)
                    a_curr = a_f_next[:, :, step, :]  # (B, 2)
                    r_pred, o_pred, _ = self.wm(r_s, o_s, a_curr, geo_h)

                    r_target = r_l[:, step, :]
                    o_target = o_l[:, :, step, :4]
                    r_loss = self.criterion(r_pred.squeeze(1), r_target)
                    o_loss = self.criterion(o_pred, o_target)
                    o_loss_pos = self.criterion(o_pred[:, :, 0:2], o_target[:, :, 0:2])
                    o_loss_vel = self.criterion(o_pred[:, :, 2:], o_target[:, :, 2:])

                    if self.loss_m1:
                        total_loss = total_loss + r_loss + o_loss * O_LOSS_WEIGHT
                    else:
                        total_loss = total_loss + self.r_pos_loss_weight * r_loss + o_loss_pos * self.o_pos_loss_weight + o_loss_vel * self.o_vel_loss_weight
                    batch_r_loss += r_loss.item()
                    batch_o_loss += o_loss.item()
                    batch_o_loss_pos += o_loss_pos.item()
                    batch_o_loss_vel += o_loss_vel.item()

                    if step < self.p_H - 1:
                        r_last = r_s[:, :, -1, :]  # (B, 1, 5)
                        x_phys = r_last[..., 0:1] * self.world_size + r_pred[..., 0:1] * self.r_mov_max
                        y_phys = r_last[..., 1:2] * self.world_size + r_pred[..., 1:2] * self.r_mov_max
                        theta_phys = r_last[..., 2:3] * np.pi + r_pred[..., 2:3] * self.r_movw_max
                        theta_phys = (theta_phys + np.pi) % (2 * np.pi) - np.pi
                        # next v, w from a_f_next (already normalized)
                        v_norm = a_f_next[:, :, step, 0:1]  # (B, 1, 1)
                        w_norm = a_f_next[:, :, step, 1:2]  # (B, 1, 1)

                        r_pred_t = torch.cat([
                            x_phys / self.world_size,
                            y_phys / self.world_size,
                            theta_phys / np.pi,
                            v_norm,
                            w_norm,
                        ], dim=-1).unsqueeze(2)  # (B, 1, 1, 5)

                        r_s = torch.cat([r_s[:, :, 1:, :], r_pred_t], dim=2)

                        o_last = o_s[:, :, -1, :]  # (B, M, 4)
                        o_xy_phys = o_last[..., 0:2] * self.world_size + o_pred[..., 0:2] * self.o_mov_max
                        o_v_norm = o_last[..., 2:4] + o_pred[..., 2:4] * (self.o_vd_max / self.v_max_o)

                        o_new = torch.cat([
                            o_xy_phys / self.world_size,
                            o_v_norm,
                        ], dim=-1).unsqueeze(2)  # (B, M, 1, 4)

                        o_s = torch.cat([o_s[:, :, 1:, :], o_new], dim=2)

                        # geo_h:(B, n_all, n_all, H, 5)
                        geo_new = geo_f[:, :, :, step:step + 1, :]  # (B, n_all, n_all, 1, 5)
                        geo_h = torch.cat([geo_h[:, :, :, 1:, :], geo_new], dim=3)  # (B, n_all, n_all, H, 5)


                loss = total_loss / self.p_H
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(self.wm.parameters(), max_norm=1.0)
                batch_grad_norms.append(grad_norm.item())

                self.optimizer.step()

                epoch_loss += loss.item()
                epoch_r_loss += batch_r_loss / self.p_H
                epoch_o_loss += batch_o_loss / self.p_H
                epoch_o_loss_pos += batch_o_loss_pos / self.p_H
                epoch_o_loss_vel += batch_o_loss_vel / self.p_H

            avg_loss = epoch_loss / len(self.train_dataset)
            avg_r_loss = epoch_r_loss / len(self.train_dataset)
            avg_o_loss = epoch_o_loss / len(self.train_dataset)
            avg_o_loss_pos = epoch_o_loss_pos / len(self.train_dataset)
            avg_o_loss_vel = epoch_o_loss_vel / len(self.train_dataset)
            print(f"Epoch [{ep + 1}/{epochs}], "
                  f"Total Loss: {avg_loss:.6f} "
                  f"(unweighted R: {avg_r_loss:.6f}, O: {avg_o_loss:.6f})"
                  f"(o_pos: {avg_o_loss_pos:.6f}, o_vel: {avg_o_loss_vel:.6f})")
            print(f"mean grad norm: {np.mean(batch_grad_norms):.4f}")

            with open(log_file_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    ep + 1,
                    f"{avg_loss:.6f}",
                    f"{avg_r_loss:.6f}",
                    f"{avg_o_loss:.6f}",
                ])

            if ep + 1 == epochs:
                self.save_model(ep + 1, avg_loss, timestamp)
                break

            if (ep + 1) % 10 == 0:
                self.save_model(ep + 1, avg_loss, timestamp)

    def Evaluate_and_Visualize(self, history_steps=5, predict_steps=5,
                               best_visual_num=2,
                               bad_visual_num=3,
                               random_visual_num=3,
                               eval_flag=True):
        if self.test_dataset is None:
            self.WM_DataLoader(h_step=history_steps, pre_step=predict_steps)
        elif predict_steps != self.p_H:
            self.WM_DataLoader(h_step=history_steps, pre_step=predict_steps)

        if not hasattr(self, 'test_dataset') or self.test_dataset is None:
            print("testdataset is not exist!")
            return

        latest_model = None
        if self.load_latest_model:
            latest_model = self.get_latest_model()
            if latest_model:
                self.model_load(latest_model)
        if latest_model is None:
            print("Fail to Load model")
            return

        print(f"Loading model:{latest_model} to test and visual")
        self.wm.to(self.device)
        self.wm.eval()

        test_tensors = self.test_dataset.dataset.tensors
        (r_input_all, o_input_all, r_label_all, o_label_all,
         a_future_all, a_future_next_all, geo_all, geo_f) = test_tensors

        total_samples = r_input_all.shape[0]
        if total_samples == 0:
            print("Test dataset is empty.")
            return

        # ---------------- loss horizon ----------------
        loss_steps = int(predict_steps)
        if loss_steps <= 0:
            print("predict_steps <= 0, skip.")
            return
        max_steps_available = int(r_label_all.shape[1])
        if loss_steps > max_steps_available:
            print(f"[WARN] predict_steps={loss_steps} > label horizon "
                  f"{max_steps_available}; clipping to {max_steps_available}.")
            loss_steps = max_steps_available

        sample_losses = None

        # ---------------- Phase 1: full dataset evaluation ----------------
        if eval_flag:
            n_batches = (total_samples + self.batch_size - 1) // self.batch_size
            sample_losses = np.zeros(total_samples, dtype=np.float64)

            r_loss_sum = 0.0
            o_loss_sum = 0.0
            r_pos_loss_sum = 0.0
            r_theta_loss_sum = 0.0
            o_pos_loss_sum = 0.0
            o_vel_loss_sum = 0.0
            n_counted = 0

            print(f"\n==================== Evaluating test dataset: {total_samples} samples "
                  f"{loss_steps}-step rollout =====================")

            with torch.no_grad():
                for b_idx, start_i in enumerate(range(0, total_samples, self.batch_size)):
                    end_i = min(start_i + self.batch_size, total_samples)
                    B = end_i - start_i

                    r_s = r_input_all[start_i:end_i].to(self.device)
                    o_s = o_input_all[start_i:end_i].to(self.device)
                    r_l = r_label_all[start_i:end_i].to(self.device)
                    o_l = o_label_all[start_i:end_i].to(self.device)
                    a_f_next = a_future_next_all[start_i:end_i].to(self.device)
                    geo_h = geo_all[start_i:end_i].to(self.device)
                    geo_f_n = geo_f[start_i:end_i].to(self.device)

                    per_sample_r = torch.zeros(B, device=self.device)
                    per_sample_o = torch.zeros(B, device=self.device)
                    per_sample_r_pos = torch.zeros(B, device=self.device)
                    per_sample_r_theta = torch.zeros(B, device=self.device)
                    per_sample_o_pos = torch.zeros(B, device=self.device)
                    per_sample_o_vel = torch.zeros(B, device=self.device)

                    for step in range(loss_steps):
                        a_curr = a_f_next[:, :, step, :]
                        r_pred, o_pred, _ = self.wm(r_s, o_s, a_curr, geo_h)

                        r_pred_s = r_pred.squeeze(1)
                        r_target = r_l[:, step, :]
                        o_target = o_l[:, :, step, :]

                        r_loss_elem = torch.nn.functional.mse_loss(
                            r_pred_s, r_target, reduction='none'
                        ).mean(dim=1)
                        o_loss_elem = torch.nn.functional.mse_loss(
                            o_pred, o_target, reduction='none'
                        ).mean(dim=(1, 2))

                        r_pos_loss_elem = torch.nn.functional.mse_loss(
                            r_pred_s[:, :2], r_target[:, :2], reduction='none'
                        ).mean(dim=1)
                        r_theta_loss_elem = torch.nn.functional.mse_loss(
                            r_pred_s[:, 2:3], r_target[:, 2:3], reduction='none'
                        ).mean(dim=1)
                        o_pos_loss_elem = torch.nn.functional.mse_loss(
                            o_pred[:, :, :2], o_target[:, :, :2], reduction='none'
                        ).mean(dim=(1, 2))
                        o_vel_loss_elem = torch.nn.functional.mse_loss(
                            o_pred[:, :, 2:4], o_target[:, :, 2:4], reduction='none'
                        ).mean(dim=(1, 2))

                        per_sample_r += r_loss_elem
                        per_sample_o += o_loss_elem
                        per_sample_r_pos += r_pos_loss_elem
                        per_sample_r_theta += r_theta_loss_elem
                        per_sample_o_pos += o_pos_loss_elem
                        per_sample_o_vel += o_vel_loss_elem

                        if step < loss_steps - 1:
                            r_last = r_s[:, :, -1, :]
                            x_phys = r_last[..., 0:1] * self.world_size + r_pred[..., 0:1] * self.r_mov_max
                            y_phys = r_last[..., 1:2] * self.world_size + r_pred[..., 1:2] * self.r_mov_max
                            theta_phys = r_last[..., 2:3] * np.pi + r_pred[..., 2:3] * self.r_movw_max
                            theta_phys = (theta_phys + np.pi) % (2 * np.pi) - np.pi
                            v_norm = a_f_next[:, :, step, 0:1]
                            w_norm = a_f_next[:, :, step, 1:2]

                            r_pred_t = torch.cat([
                                x_phys / self.world_size,
                                y_phys / self.world_size,
                                theta_phys / np.pi,
                                v_norm,
                                w_norm,
                            ], dim=-1).unsqueeze(2)
                            r_s = torch.cat([r_s[:, :, 1:, :], r_pred_t], dim=2)

                            o_last = o_s[:, :, -1, :]
                            o_xy_phys = o_last[..., 0:2] * self.world_size + o_pred[..., 0:2] * self.o_mov_max
                            o_v_norm = o_last[..., 2:4] + o_pred[..., 2:4] * (self.o_vd_max / self.v_max_o)
                            o_new = torch.cat([
                                o_xy_phys / self.world_size,
                                o_v_norm,
                            ], dim=-1).unsqueeze(2)
                            o_s = torch.cat([o_s[:, :, 1:, :], o_new], dim=2)

                            geo_new = geo_f_n[:, :, :, step:step + 1, :]
                            geo_h = torch.cat([geo_h[:, :, :, 1:, :], geo_new], dim=3)

                    per_sample_r = per_sample_r / loss_steps
                    per_sample_o = per_sample_o / loss_steps
                    per_sample_r_pos = per_sample_r_pos / loss_steps
                    per_sample_r_theta = per_sample_r_theta / loss_steps
                    per_sample_o_pos = per_sample_o_pos / loss_steps
                    per_sample_o_vel = per_sample_o_vel / loss_steps

                    per_sample_total = per_sample_r + per_sample_o

                    sample_losses[start_i:end_i] = per_sample_total.cpu().numpy()

                    r_loss_sum += per_sample_r.sum().item()
                    o_loss_sum += per_sample_o.sum().item()
                    r_pos_loss_sum += per_sample_r_pos.sum().item()
                    r_theta_loss_sum += per_sample_r_theta.sum().item()
                    o_pos_loss_sum += per_sample_o_pos.sum().item()
                    o_vel_loss_sum += per_sample_o_vel.sum().item()
                    n_counted += B

            denom = max(n_counted, 1)
            avg_r = r_loss_sum / denom
            avg_o = o_loss_sum / denom
            avg_r_pos = r_pos_loss_sum / denom
            avg_r_theta = r_theta_loss_sum / denom
            avg_o_pos = o_pos_loss_sum / denom
            avg_o_vel = o_vel_loss_sum / denom
            avg_total = avg_r + avg_o

            r_pos_rmse_n = float(np.sqrt(avg_r_pos))
            r_theta_rmse_n = float(np.sqrt(avg_r_theta))
            o_pos_rmse_n = float(np.sqrt(avg_o_pos))
            o_vel_rmse_n = float(np.sqrt(avg_o_vel))

            r_pos_rmse_p = r_pos_rmse_n * self.r_mov_max
            r_theta_rmse_p = r_theta_rmse_n * self.r_movw_max
            o_pos_rmse_p = o_pos_rmse_n * self.o_mov_max
            o_vel_rmse_p = o_vel_rmse_n * self.o_vd_max

            print("\n" + "=" * 70)
            print("Test dataset evaluation summary")
            print(f"  Test samples:          {n_counted}")
            print(f"  Rollout steps:         {loss_steps}")
            print(f"  Avg R_Loss (robot):    {avg_r:.6f}")
            print(f"  Avg O_Loss (obstacle): {avg_o:.6f}")
            print(f"  Avg Total_Loss:        {avg_total:.6f}")
            print("-" * 70)
            print("Dimension-wise error:")
            print(f"  R_pos    (x,y)   norm MSE={avg_r_pos:.6f}, norm RMSE={r_pos_rmse_n:.4f}, "
                  f"physical RMSE={r_pos_rmse_p:.4f} m")
            print(f"  R_theta  (theta) norm MSE={avg_r_theta:.6f}, norm RMSE={r_theta_rmse_n:.4f}, "
                  f"physical RMSE={r_theta_rmse_p:.4f} rad")
            print(f"  O_pos    (x,y)   norm MSE={avg_o_pos:.6f}, norm RMSE={o_pos_rmse_n:.4f}, "
                  f"physical RMSE={o_pos_rmse_p:.4f} m")
            print(f"  O_vel    (vx,vy) norm MSE={avg_o_vel:.6f}, norm RMSE={o_vel_rmse_n:.4f}, "
                  f"physical RMSE={o_vel_rmse_p:.4f} m/s")

            dims_rmse = {
                'R_pos': r_pos_rmse_n,
                'R_theta': r_theta_rmse_n,
                'O_pos': o_pos_rmse_n,
                'O_vel': o_vel_rmse_n,
            }
            largest_dim = max(dims_rmse, key=dims_rmse.get)
            print(f"\n  Largest normalized error dimension: {largest_dim} "
                  f"(norm RMSE={dims_rmse[largest_dim]:.4f})")

            eps = 1e-8
            rmse_vals = {
                'R_pos': r_pos_rmse_n,
                'R_theta': r_theta_rmse_n,
                'O_pos': o_pos_rmse_n,
                'O_vel': o_vel_rmse_n,
            }
            mean_rmse = float(np.mean(list(rmse_vals.values())))
            suggested_rmse = {k: v / (mean_rmse + eps) for k, v in rmse_vals.items()}

            mse_vals = {
                'R_pos': avg_r_pos,
                'R_theta': avg_r_theta,
                'O_pos': avg_o_pos,
                'O_vel': avg_o_vel,
            }
            mean_mse = float(np.mean(list(mse_vals.values())))
            suggested_mse = {k: v / (mean_mse + eps) for k, v in mse_vals.items()}

            print("\n  Suggested weights (RMSE-proportional, mean=1):")
            for k, v in suggested_rmse.items():
                print(f"    {k:8s}: {v:.4f}")
            print("\n  Suggested weights (MSE-proportional, mean=1):")
            for k, v in suggested_mse.items():
                print(f"    {k:8s}: {v:.4f}")

            try:
                names = ['R_pos', 'R_theta', 'O_pos', 'O_vel']
                norm_vals = [r_pos_rmse_n, r_theta_rmse_n, o_pos_rmse_n, o_vel_rmse_n]
                phys_vals = [r_pos_rmse_p, r_theta_rmse_p, o_pos_rmse_p, o_vel_rmse_p]

                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                axes[0].bar(names, norm_vals)
                axes[0].set_ylabel("Normalized RMSE (dimensionless)")
                axes[0].set_title("Normalized error by dimension")
                axes[1].bar(names, phys_vals)
                axes[1].set_ylabel("Physical RMSE (mixed units)")
                axes[1].set_title("Physical RMSE by dimension")
                for ax in axes:
                    ax.grid(True, axis='y', ls='--', alpha=0.5)
                plt.tight_layout()
                plt.show()
                plt.close(fig)
            except Exception as e:
                print(f"[WARN] bar chart failed: {e}")
        else:
            print("\n[eval_flag=False] Skip full dataset evaluation; will only visualize random samples.")

        # ---------------- Phase 2: visualize selected samples ----------------
        steps = loss_steps
        if steps <= 0:
            print("predict_steps <= 0, skip visualization.")
            return

        if eval_flag:
            best_visual_num_ = min(int(best_visual_num), total_samples)
            bad_visual_num_ = min(int(bad_visual_num), total_samples)
            random_visual_num_ = min(int(random_visual_num), total_samples)

            order = np.argsort(sample_losses)
            best_indices = order[:best_visual_num_]
            bad_indices = order[-bad_visual_num_:][::-1] if bad_visual_num_ > 0 else np.array([], dtype=int)

            used = set(best_indices.tolist()) | set(bad_indices.tolist())
            remaining = [i for i in range(total_samples) if i not in used]
            if random_visual_num_ > 0 and len(remaining) > 0:
                random_indices = np.random.choice(remaining, min(random_visual_num_, len(remaining)), replace=False)
            else:
                random_indices = np.array([], dtype=int)
        else:
            best_indices = np.array([], dtype=int)
            bad_indices = np.array([], dtype=int)
            n_rand = min(int(random_visual_num), total_samples)
            if n_rand > 0:
                random_indices = np.random.choice(total_samples, n_rand, replace=False)
            else:
                random_indices = np.array([], dtype=int)

        print(f"\n====================== Visualizing ========================")
        if eval_flag:
            print(f" {len(best_indices)} best + {len(bad_indices)} bad + {len(random_indices)} random samples...")
        else:
            print(f" {len(random_indices)} random samples (eval_flag=False)...")

        def plot_one(sample_idx, tag=""):
            r_s = r_input_all[sample_idx:sample_idx + 1].to(self.device)
            o_s = o_input_all[sample_idx:sample_idx + 1].to(self.device)
            r_l = r_label_all[sample_idx].cpu().numpy()  # (p_H, 3)
            o_l = o_label_all[sample_idx].cpu().numpy()  # (M, p_H, 4)
            a_f_next = a_future_next_all[sample_idx:sample_idx + 1].to(self.device)
            geo_h = geo_all[sample_idx:sample_idx + 1].to(self.device)

            current_r_norm = r_s[0, 0, -1, :].cpu().numpy()  # (5,)
            current_r_phys = current_r_norm[:3].copy()
            current_r_phys[0] *= self.world_size
            current_r_phys[1] *= self.world_size
            current_r_phys[2] *= np.pi

            ego_true_traj = [current_r_phys[:2].copy()]
            ego_pred_traj = [current_r_phys[:2].copy()]

            M = o_s.shape[1]
            initial_rel_norm = o_s[0, :, -1, :2].cpu().numpy()  # (M, 2)
            initial_rel_phys = initial_rel_norm * self.world_size

            rel_true_phys = initial_rel_phys.copy()
            rel_pred_phys = initial_rel_phys.copy()

            neighbors_true_traj = {m: [current_r_phys[:2] + rel_true_phys[m]] for m in range(M)}
            neighbors_pred_traj = {m: [current_r_phys[:2] + rel_pred_phys[m]] for m in range(M)}

            loss_r_acc = 0.0
            loss_o_acc = 0.0

            for step in range(steps):
                a_curr = a_f_next[:, :, step, :]
                with torch.no_grad():
                    r_pred, o_pred, _ = self.wm(r_s, o_s, a_curr, geo_h)

                r_pred_np = r_pred[0, 0].cpu().numpy()  # (3,)
                o_pred_np = o_pred[0].cpu().numpy()  # (M, 4)

                r_target_np = r_l[step]  # (3,)
                o_target_np = o_l[:, step, :]  # (M, 4)
                loss_r_acc += float(np.mean((r_pred_np - r_target_np) ** 2))
                loss_o_acc += float(np.mean((o_pred_np - o_target_np) ** 2))

                current_r_last_norm = r_s[0, 0, -1, :].cpu().numpy()
                current_r_phys = current_r_last_norm[:3].copy()
                current_r_phys[0] *= self.world_size
                current_r_phys[1] *= self.world_size
                current_r_phys[2] *= np.pi

                r_l_step = r_l[step]
                true_next = current_r_phys.copy()
                true_next[0] += r_l_step[0] * self.r_mov_max
                true_next[1] += r_l_step[1] * self.r_mov_max
                true_next[2] += r_l_step[2] * self.r_movw_max
                true_next[2] = (true_next[2] + np.pi) % (2 * np.pi) - np.pi

                pred_next = current_r_phys.copy()
                pred_next[0] += r_pred_np[0] * self.r_mov_max
                pred_next[1] += r_pred_np[1] * self.r_mov_max
                pred_next[2] += r_pred_np[2] * self.r_movw_max
                pred_next[2] = (pred_next[2] + np.pi) % (2 * np.pi) - np.pi

                for m in range(M):
                    o_rel_delta_true_phys = o_l[m, step, :2] * self.o_mov_max
                    o_rel_delta_pred_phys = o_pred_np[m, :2] * self.o_mov_max

                    rel_true_phys[m] = rel_true_phys[m] + o_rel_delta_true_phys
                    rel_pred_phys[m] = rel_pred_phys[m] + o_rel_delta_pred_phys

                    neighbors_true_traj[m].append(true_next[:2] + rel_true_phys[m])
                    neighbors_pred_traj[m].append(pred_next[:2] + rel_pred_phys[m])

                ego_true_traj.append(true_next[:2].copy())
                ego_pred_traj.append(pred_next[:2].copy())

                if step < steps - 1:
                    v_norm_next = a_f_next[:, :, step + 1, 0:1]
                    w_norm_next = a_f_next[:, :, step + 1, 1:2]
                    r_new_norm = np.concatenate([
                        np.array([[pred_next[0] / self.world_size,
                                   pred_next[1] / self.world_size,
                                   pred_next[2] / np.pi]]),
                        v_norm_next.cpu().numpy().reshape(1, 1),
                        w_norm_next.cpu().numpy().reshape(1, 1),
                    ], axis=-1)
                    r_new_t = torch.tensor(r_new_norm, dtype=torch.float32,
                                           device=self.device).view(1, 1, 1, 5)
                    r_s = torch.cat([r_s[:, :, 1:, :], r_new_t], dim=2)

                    o_last_norm = o_s[0, :, -1, :].cpu().numpy()
                    o_xy_phys = o_last_norm[:, :2] * self.world_size + o_pred_np[:, :2] * self.o_mov_max
                    o_v_norm = o_last_norm[:, 2:4] + o_pred_np[:, 2:4] * (self.o_vd_max / self.v_max_o)
                    o_new_norm = np.concatenate([o_xy_phys / self.world_size, o_v_norm], axis=-1)
                    o_new_t = torch.tensor(o_new_norm, dtype=torch.float32,
                                           device=self.device).view(1, M, 1, 4)
                    o_s = torch.cat([o_s[:, :, 1:, :], o_new_t], dim=2)

            ego_true_traj = np.array(ego_true_traj)
            ego_pred_traj = np.array(ego_pred_traj)

            computed_loss = (loss_r_acc + loss_o_acc) / steps
            display_loss = float(sample_losses[sample_idx]) if sample_losses is not None else computed_loss

            all_x = list(ego_true_traj[:, 0]) + list(ego_pred_traj[:, 0])
            all_y = list(ego_true_traj[:, 1]) + list(ego_pred_traj[:, 1])
            for m in range(M):
                n_true = np.array(neighbors_true_traj[m])
                n_pred = np.array(neighbors_pred_traj[m])
                all_x.extend(n_true[:, 0]);
                all_x.extend(n_pred[:, 0])
                all_y.extend(n_true[:, 1]);
                all_y.extend(n_pred[:, 1])

            x_min, x_max = min(all_x) - 2.0, max(all_x) + 2.0
            y_min, y_max = min(all_y) - 2.0, max(all_y) + 2.0

            fig, axes = plt.subplots(1, 3, figsize=(24, 7))
            fig.suptitle(
                f"{steps}-Step Prediction | "
                f"loss={display_loss:.6f}",
                fontsize=18
            )

            color_pool = plt.cm.tab10.colors
            ego_color = 'limegreen'

            # small marker sizes
            ms_ego = 3.0
            ms_nb = 3.0

            # -- subplot 1: GT --
            ax_gt = axes[0]
            ax_gt.set_title("Ground Truth (GT)", fontsize=14)
            ax_gt.plot(ego_true_traj[:, 0], ego_true_traj[:, 1], color=ego_color,
                       marker='o', markersize=ms_ego,
                       markerfacecolor=ego_color, markeredgecolor=ego_color,
                       linestyle='-', linewidth=2, label='Ego GT')
            ax_gt.scatter(ego_true_traj[0, 0], ego_true_traj[0, 1], color=ego_color,
                          marker='s', s=120, edgecolors='black', zorder=10, label='Ego Start')
            for m in range(M):
                color = color_pool[m % len(color_pool)]
                n_true = np.array(neighbors_true_traj[m])
                ax_gt.plot(n_true[:, 0], n_true[:, 1], color=color,
                           linestyle='-', marker='o', markersize=ms_nb,
                           markerfacecolor=color, markeredgecolor=color,
                           alpha=0.75)
                ax_gt.scatter(n_true[0, 0], n_true[0, 1], color=color, marker='o',
                              s=80, facecolors='none', edgecolors=color,
                              linewidth=2, zorder=10)

            # -- subplot 2: Pred --
            ax_pred = axes[1]
            ax_pred.set_title("Prediction (Pred)", fontsize=14)
            ax_pred.plot(ego_pred_traj[:, 0], ego_pred_traj[:, 1], color=ego_color,
                         marker='x', markersize=ms_ego,
                         markeredgecolor=ego_color, markeredgewidth=1.4,
                         linestyle='--', linewidth=2, label='Ego Pred')
            ax_pred.scatter(ego_true_traj[0, 0], ego_true_traj[0, 1], color=ego_color,
                            marker='s', s=120, edgecolors='black', zorder=10, label='Ego Start')
            for m in range(M):
                color = color_pool[m % len(color_pool)]
                n_pred = np.array(neighbors_pred_traj[m])
                ax_pred.plot(n_pred[:, 0], n_pred[:, 1], color=color,
                             linestyle='--', marker='x', markersize=ms_nb,
                             markeredgecolor=color, markeredgewidth=1.4,
                             alpha=0.9)
                ax_pred.scatter(n_pred[0, 0], n_pred[0, 1], color=color, marker='o',
                                s=80, facecolors='none', edgecolors=color,
                                linewidth=2, zorder=10)

            # -- subplot 3: Compare --
            ax_comp = axes[2]
            ax_comp.set_title("Comparison (GT vs Pred)", fontsize=14)
            ax_comp.plot(ego_true_traj[:, 0], ego_true_traj[:, 1], color=ego_color,
                         marker='o', markersize=ms_ego,
                         markerfacecolor=ego_color, markeredgecolor=ego_color,
                         linestyle='-', linewidth=2)
            ax_comp.plot(ego_pred_traj[:, 0], ego_pred_traj[:, 1], color=ego_color,
                         marker='x', markersize=ms_ego,
                         markeredgecolor=ego_color, markeredgewidth=1.4,
                         linestyle='--', linewidth=2)
            ax_comp.scatter(ego_true_traj[0, 0], ego_true_traj[0, 1], color=ego_color,
                            marker='s', s=120, edgecolors='black', zorder=10)
            for m in range(M):
                color = color_pool[m % len(color_pool)]
                n_true = np.array(neighbors_true_traj[m])
                n_pred = np.array(neighbors_pred_traj[m])
                ax_comp.plot(n_true[:, 0], n_true[:, 1], color=color,
                             linestyle='-', marker='o', markersize=ms_nb,
                             markerfacecolor=color, markeredgecolor=color,
                             alpha=0.75)
                ax_comp.plot(n_pred[:, 0], n_pred[:, 1], color=color,
                             linestyle='--', marker='x', markersize=ms_nb,
                             markeredgecolor=color, markeredgewidth=1.4,
                             alpha=0.9)
                ax_comp.scatter(n_true[0, 0], n_true[0, 1], color=color, marker='o',
                                s=80, facecolors='none', edgecolors=color,
                                linewidth=2, zorder=10)

            for ax in axes:
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.set_xlabel("X (m)")
                ax.set_ylabel("Y (m)")
                ax.axis('equal')
                ax.legend(loc='best')
                if ax == ax_comp:
                    from matplotlib.lines import Line2D
                    legend_elements = [
                        Line2D([0], [0], color='gray', lw=2, linestyle='-',
                               marker='o', markerfacecolor='gray',
                               markeredgecolor='gray', markersize=4,
                               label='True (GT)'),
                        Line2D([0], [0], color='gray', lw=2, linestyle='--',
                               marker='x', markeredgecolor='gray',
                               markeredgewidth=1.4, markersize=4,
                               label='Prediction'),
                        Line2D([0], [0], color='limegreen', lw=3, label='Ego'),
                    ]
                    ax.legend(handles=legend_elements, loc='upper left')

            plt.tight_layout()
            plt.show()
            plt.close(fig)

            return computed_loss

        for i, sample_idx in enumerate(best_indices):
            print(f"Best {i + 1}/{len(best_indices)}: "
                  f"sample {sample_idx}, loss={sample_losses[sample_idx]:.6f}")
            plot_one(int(sample_idx), tag="best")
        for i, sample_idx in enumerate(bad_indices):
            print(f"Bad {i + 1}/{len(bad_indices)}: "
                  f"sample {sample_idx}, loss={sample_losses[sample_idx]:.6f}")
            plot_one(int(sample_idx), tag="bad")
        for i, sample_idx in enumerate(random_indices):
            if eval_flag:
                print(f"Random {i + 1}/{len(random_indices)}: "
                      f"sample {sample_idx}, loss={sample_losses[sample_idx]:.6f}")
            else:
                print(f"Random {i + 1}/{len(random_indices)}: "
                      f"sample {sample_idx}")
            plot_one(int(sample_idx), tag="random")

if __name__ == "__main__":
    collector = WM_Collector(env_path=ENV_PATH, save_path=SAVE_PATH)
    trainer = WM_Trainer(
        lr=LR,
        batch_size=BATCH_SIZE,
        predict_step=Trian_Predict_Step,
        history_step=5,
        load_latest_model=True,  # First Train: False, else: True

        r_pos_weight=R_POS_W,
        r_theta_weight=R_theta_W,
        o_pos_weight=O_POS_W,
        o_vel_weight=O_VEL_W
    )

    if COLLECT_FLAG:
        collector.collect_data()

    episodes = [0, 2, 50]
    sample_indices_to_plot = [0, 1, 3]

    if TRAIN:
        trainer.Train(epochs=EPISODES)
        trainer.Plot_Loss_Curve()
        trainer.Evaluate_and_Visualize(
            predict_steps=Visual_Predict_Step,
            best_visual_num=BEST_VISUAL_NUM,
            bad_visual_num=BAD_VISUAL_NUM,
            random_visual_num=RANDOM_VISUAL_NUM,
            eval_flag=EVAL_TOTAL_TESTDATASET
        )
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        print(f"end_train_time:{timestamp}")

    if VISUAL_MODEL:
        trainer.Evaluate_and_Visualize(
            predict_steps=Visual_Predict_Step,
            best_visual_num=BEST_VISUAL_NUM,
            bad_visual_num=BAD_VISUAL_NUM,
            random_visual_num=RANDOM_VISUAL_NUM,
            eval_flag=EVAL_TOTAL_TESTDATASET
        )