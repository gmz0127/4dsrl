# Training Run — `20260507_110350`

- **Started:** 2026-05-07 11:07:20
- **Total frames:** 10,000,000
- **Frames/batch:** 1000
- **Sub-batch / epochs:** 500 / 3
- **PPO:** γ=0.99, λ=0.95, clip ε=0.2, ent=0.01, lr=0.0003, max_grad_norm=1.0
- **Device:** `cpu`
- **Source-of-truth:** `srl_mpc/training/script/env.py` (REWARD_CONFIG + IRSimEnv class attrs at training start)

## Reward design — 4 enabled

Per-step, per-robot reward = sum over enabled components of `sign × weight × term`. Sparse terms (arrival/collision/timeout) fire one-shot per robot per episode; the rest are dense.

| Component | Sign × Weight | Description |
|---|---:|---|
| `step_penalty` | **-0.05** | per-step time penalty (small; nudges policy toward shorter trips → tighter paths) |
| `safety` | **-1** | log-barrier on min_dist coupled to current sd: penalty when min_dist<sd |
| `arrival` | **+40** | goal arrival bonus (one-shot — robot then parks at goal) |
| `collision` | **-80** | collision penalty (silent reset continues) |

## Reward design — 12 disabled

These components live in `REWARD_CONFIG` but contribute 0 to the reward at training time. Listed here so future runs can see the full menu of toggles available.

| Component | (Sign × Weight if enabled) | Description |
|---|---:|---|
| `state_cost` | (-0.01) | path deviation penalty |
| `goal_velocity` | (+0.05) | v · cos(subgoal, final_goal); 0 when no subgoal is active |
| `progress` | (+0.3) | (prev_dist - curr_dist) to final goal: rewards net approach, allows detours |
| `speed_cost` | (-0.1) | linear speed deviation penalty |
| `backward` | (-2) | backward motion penalty |
| `stall` | (-0.2) | stall penalty (|v| < 0.1) |
| `oscillation` | (-2) | direction reversal penalty |
| `param_smooth` | (-0.1) | penalize large parameter deltas |
| `detour_when_stalled` | (+0.2) | DEPRECATED — dx/dy removed from action space |
| `safety_distance_penalty` | (-0.2) | log-barrier penalty for low safety_distance (max −w at sd=SD_MIN, 0 at sd=SD_MAX) |
| `progress_velocity` | (+0.1) | rewards forward motion toward goal at any speed (creates slow-and-safe basin) |
| `timeout` | (-10) | one-shot penalty: stall_timeout reset OR episode max_steps without arrival |

## Observation (obs_dim = 79)

Per robot: `[self_obs (4-dim) | ν (75-dim flattened)]`. All values are RAW physical units — per-dim scale imbalance is absorbed by `LayerNorm` inside the policy network.

### `self_obs` (4-dim)

| Idx | Feature | Note |
|---:|---|---|
| 0 | `lin_vel` | body-frame forward speed (m/s) |
| 1 | `ws_pos` | MPC position-tracking weight (RL-tuned, needed for delta inference) |
| 2 | `wu` | MPC control-effort weight (RL-tuned, needed for delta inference) |
| 3 | `safety_distance` | MPC avoidance margin (m, RL-tuned, needed for delta inference) |

Goal direction (cos/sin of bearing), angular velocity, distance-to-goal, the v_goal product, and the closest-neighbor scalar are deliberately *not* in `self_obs` — see `srl_mpc/training/CLAUDE.md` for the full removal rationale across earlier 10/7/6/3/5-dim layouts.

### `ν` neighbor tensor (75-dim = 3·5·5)

Reshapes to `(channels=3, neighbor_num=5, T=5)`. For each `(neighbor j, horizon-step t)`:

- `ν[:, j, t] = (μ_x, μ_y, d)` — μ is the unit direction along the closest-point line from j to the ego, d is the scalar minimum distance (both produced by SRL-MPC's dual-geometric solver in `srl_mpc/core/robot.py`).
- Sorted by closest distance first; zero-padded for inactive neighbors when the ego sees fewer than `neighbor_num` peers.

`ws_theta` is **not** in the observation — it's pinned at `0.01` for all robots and would carry zero gradient.

## Action space (3-dim per-step deltas)

Each step the policy emits `(Δws_pos, Δwu, Δsafety_distance)` per robot; the value is added to the controller's current parameter and then clipped to the absolute range below.

| Action | Per-step Δ | Absolute clamp |
|---|---|---|
| `Δws_pos` | [-0.5, +0.5] | [0.01, 1.0] |
| `Δwu` | [-0.5, +0.5] | [0.1, 10.0] |
| `Δsafety_distance` | [-0.1, +0.1] m | [0.2, 1.0] m |

`ws_theta` is **fixed at 0.01** for all robots and is NOT part of the action space.

---

*Append eval results below as the trained policy is run against scenarios; existing `note.md` entries are preserved by `policy_eval*.py`'s append-only writer.*
## 2026-09-28 15:48:25 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints/20260507_110350/ppo_batch_500.pt` |
| env yaml | `/Users/han/tech/srl_mpc_prepare/scenarios/random_polygon10/env.yaml` |
| controller yaml | `saved_checkpoints/20260507_110350/config/controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `10` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 4.82 ± 1.80 s (n=10) |
| Avg robot speed (all robots)      | 0.985 ± 0.013 m/s (n=10) |
| Avg path length (arrived only)    | 4.74 ± 1.76 m (n=10) |
| Avg episode length                | 8.7 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=10) | 10 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-09-28 16:06:06 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints/20260507_110350/ppo_batch_500.pt` |
| env yaml | `/Users/han/tech/srl_mpc_prepare/scenarios/random_polygon10/env.yaml` |
| controller yaml | `saved_checkpoints/20260507_110350/config/controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `10` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 4.82 ± 1.80 s (n=10) |
| Avg robot speed (all robots)      | 0.985 ± 0.013 m/s (n=10) |
| Avg path length (arrived only)    | 4.74 ± 1.76 m (n=10) |
| Avg episode length                | 8.7 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=10) | 10 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-09-28 16:06:52 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints/20260507_110350/ppo_batch_500.pt` |
| env yaml | `/var/folders/qj/bjf2x1ps3z96s0fwt0krws6r0000gn/T/tmpy1gw3ynk.yaml` |
| controller yaml | `saved_checkpoints/20260507_110350/config/controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `25` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 10.16 ± 5.97 s (n=25) |
| Avg robot speed (all robots)      | 0.928 ± 0.045 m/s (n=25) |
| Avg path length (arrived only)    | 9.30 ± 5.33 m (n=25) |
| Avg episode length                | 26.9 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=25) | 25 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-10-04 10:59:40 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\1-SRL-MPC&DCT\src\srl_mpc_prepare\scenarios\random_polygon10\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `10` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 4.71 ± 1.68 s (n=10) |
| Avg robot speed (all robots)      | 0.984 ± 0.016 m/s (n=10) |
| Avg path length (arrived only)    | 4.63 ± 1.61 m (n=10) |
| Avg episode length                | 8.3 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=10) | 10 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-10-04 11:02:35 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\1-SRL-MPC&DCT\src\srl_mpc_prepare\scenarios\cross_geometry\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `15` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 10.25 ± 2.77 s (n=15) |
| Avg robot speed (all robots)      | 0.935 ± 0.052 m/s (n=15) |
| Avg path length (arrived only)    | 9.57 ± 2.71 m (n=15) |
| Avg episode length                | 16.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=15) | 15 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-10-04 11:04:46 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\1-SRL-MPC&DCT\src\srl_mpc_prepare\scenarios\cross_geometry\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `15` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 10.25 ± 2.77 s (n=15) |
| Avg robot speed (all robots)      | 0.935 ± 0.052 m/s (n=15) |
| Avg path length (arrived only)    | 9.57 ± 2.71 m (n=15) |
| Avg episode length                | 16.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=15) | 15 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-10-26 13:34:42 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\SRL-MPC&DCT\src\srl_mpc_prepare\scenarios\cross_geometry\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `15` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 10.25 ± 2.77 s (n=15) |
| Avg robot speed (all robots)      | 0.935 ± 0.052 m/s (n=15) |
| Avg path length (arrived only)    | 9.57 ± 2.71 m (n=15) |
| Avg episode length                | 16.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=15) | 15 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-11-05 13:42:31 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\SRL-MPC&DCT\src\srl_mpc_prepare\scenarios\cross_geometry\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `15` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 10.25 ± 2.77 s (n=15) |
| Avg robot speed (all robots)      | 0.935 ± 0.052 m/s (n=15) |
| Avg path length (arrived only)    | 9.57 ± 2.71 m (n=15) |
| Avg episode length                | 16.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=15) | 15 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-11-26 21:39:52 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpdwppz6rn.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `20` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **0.0%** (0/1) |
| Avg robot nav time (arrived only) | 0.00 ± 0.00 s (n=0) |
| Avg robot speed (all robots)      | 0.928 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 0.00 ± 0.00 m (n=0) |
| Avg episode length                | 2.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |
| Robot (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 20 --seed-strategy episode`)

- **collision** (1): `1`

---

## 2026-11-26 21:40:13 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpacc617j7.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `20` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **0.0%** (0/1) |
| Avg robot nav time (arrived only) | 0.00 ± 0.00 s (n=0) |
| Avg robot speed (all robots)      | 0.928 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 0.00 ± 0.00 m (n=0) |
| Avg episode length                | 2.1 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |
| Robot (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 20 --seed-strategy episode`)

- **collision** (1): `1`

---

## 2026-11-27 11:34:53 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpv_8d6nmn.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **0.0%** (0/1) |
| Avg robot nav time (arrived only) | 0.00 ± 0.00 s (n=0) |
| Avg robot speed (all robots)      | 0.997 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 0.00 ± 0.00 m (n=0) |
| Avg episode length                | 5.5 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |
| Robot (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `1`

---

## 2026-11-27 11:35:34 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpsxb3_lau.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 12.30 ± 0.00 s (n=1) |
| Avg robot speed (all robots)      | 0.965 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 11.87 ± 0.00 m (n=1) |
| Avg episode length                | 12.3 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-11-27 11:38:59 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpfv6nj2am.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **0.0%** (0/1) |
| Avg robot nav time (arrived only) | 0.00 ± 0.00 s (n=0) |
| Avg robot speed (all robots)      | 0.993 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 0.00 ± 0.00 m (n=0) |
| Avg episode length                | 5.8 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |
| Robot (sum=1) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `1`

---

## 2026-11-27 15:50:18 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmp3_culfp_.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `1` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **100.0%** (1/1) |
| Avg robot nav time (arrived only) | 12.30 ± 0.00 s (n=1) |
| Avg robot speed (all robots)      | 0.965 ± 0.000 m/s (n=1) |
| Avg path length (arrived only)    | 11.87 ± 0.00 m (n=1) |
| Avg episode length                | 12.3 ± 0.0 s (n=1) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=1) | 1 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-11-27 15:53:15 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmpkpntfafm.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **60.0%** (6/10) |
| Avg robot nav time (arrived only) | 12.50 ± 1.93 s (n=6) |
| Avg robot speed (all robots)      | 0.983 ± 0.025 m/s (n=10) |
| Avg path length (arrived only)    | 12.17 ± 1.46 m (n=6) |
| Avg episode length                | 10.2 ± 3.5 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 6 (60.0%) | 4 (40.0%) | 0 (0.0%) |
| Robot (sum=10) | 6 (60.0%) | 4 (40.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (4): `2`, `6`, `8`, `10`

---

## 2026-11-28 18:53:33 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `C:\Users\HP\AppData\Local\Temp\tmp45lkdm0s.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `20` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `1` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **60.0%** (6/10) |
| Avg robot nav time (arrived only) | 11.73 ± 0.69 s (n=6) |
| Avg robot speed (all robots)      | 1.001 ± 0.025 m/s (n=10) |
| Avg path length (arrived only)    | 11.77 ± 0.66 m (n=6) |
| Avg episode length                | 10.3 ± 2.6 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 6 (60.0%) | 4 (40.0%) | 0 (0.0%) |
| Robot (sum=10) | 6 (60.0%) | 4 (40.0%) | 0 (0.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 20 --seed-strategy episode`)

- **collision** (4): `1`, `2`, `4`, `7`

---

## 2026-12-01 19:08:45 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **100.0%** (10/10) |
| Avg robot nav time (arrived only) | 8.73 ± 3.21 s (n=100) |
| Avg robot speed (all robots)      | 0.976 ± 0.027 m/s (n=100) |
| Avg path length (arrived only)    | 8.51 ± 3.10 m (n=100) |
| Avg episode length                | 13.9 ± 3.7 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 10 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=100) | 100 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-12-01 19:16:26 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `5` |
| obstacles/episode | `8` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **70.0%** (7/10) |
| Avg robot nav time (arrived only) | 7.63 ± 2.93 s (n=35) |
| Avg robot speed (all robots)      | 0.946 ± 0.061 m/s (n=50) |
| Avg path length (arrived only)    | 7.27 ± 2.72 m (n=35) |
| Avg episode length                | 8.5 ± 4.9 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 7 (70.0%) | 3 (30.0%) | 0 (0.0%) |
| Robot (sum=50) | 35 (70.0%) | 3 (6.0%) | 12 (24.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (3): `6`, `8`, `9`

---

## 2026-12-01 20:23:13 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `5` |
| obstacles/episode | `5` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **90.0%** (9/10) |
| Avg robot nav time (arrived only) | 7.07 ± 3.01 s (n=45) |
| Avg robot speed (all robots)      | 0.974 ± 0.034 m/s (n=50) |
| Avg path length (arrived only)    | 6.85 ± 2.79 m (n=45) |
| Avg episode length                | 9.7 ± 3.5 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 9 (90.0%) | 1 (10.0%) | 0 (0.0%) |
| Robot (sum=50) | 45 (90.0%) | 1 (2.0%) | 4 (8.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `7`

---

## 2026-12-01 20:58:18 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\circular_polygon\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **100.0%** (10/10) |
| Avg robot nav time (arrived only) | 13.53 ± 3.28 s (n=100) |
| Avg robot speed (all robots)      | 0.932 ± 0.030 m/s (n=100) |
| Avg path length (arrived only)    | 12.61 ± 3.13 m (n=100) |
| Avg episode length                | 19.4 ± 2.1 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 10 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| Robot (sum=100) | 100 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

## 2026-12-01 21:27:10 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `5` |
| obstacles/episode | `10` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **90.0%** (9/10) |
| Avg robot nav time (arrived only) | 8.48 ± 4.74 s (n=45) |
| Avg robot speed (all robots)      | 0.951 ± 0.048 m/s (n=50) |
| Avg path length (arrived only)    | 7.96 ± 4.19 m (n=45) |
| Avg episode length                | 13.3 ± 6.3 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 9 (90.0%) | 1 (10.0%) | 0 (0.0%) |
| Robot (sum=50) | 45 (90.0%) | 1 (2.0%) | 4 (8.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `7`

---

## 2026-12-07 19:10:46 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\circular_polygon\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **90.0%** (90/100) |
| Avg robot nav time (arrived only) | 13.62 ± 3.57 s (n=900) |
| Avg robot speed (all robots)      | 0.928 ± 0.036 m/s (n=1000) |
| Avg path length (arrived only)    | 12.68 ± 3.45 m (n=900) |
| Avg episode length                | 18.3 ± 5.8 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 90 (90.0%) | 10 (10.0%) | 0 (0.0%) |
| Robot (sum=1000) | 900 (90.0%) | 21 (2.1%) | 79 (7.9%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (10): `20`, `21`, `31`, `32`, `47`, `60`, `61`, `88`, `93`, `95`

---

## 2026-12-07 21:19:10 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\circular_polygon\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **90.0%** (90/100) |
| Avg robot nav time (arrived only) | 13.62 ± 3.57 s (n=900) |
| Avg robot speed (all robots)      | 0.928 ± 0.036 m/s (n=1000) |
| Avg path length (arrived only)    | 12.68 ± 3.45 m (n=900) |
| Avg episode length                | 18.3 ± 5.8 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 90 (90.0%) | 10 (10.0%) | 0 (0.0%) |
| Robot (sum=1000) | 900 (90.0%) | 21 (2.1%) | 79 (7.9%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (10): `20`, `21`, `31`, `32`, `47`, `60`, `61`, `88`, `93`, `95`

---

## 2026-12-08 17:56:18 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `11` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **86.0%** (86/100) |
| Avg robot nav time (arrived only) | 8.63 ± 4.31 s (n=437) |
| Avg robot speed (all robots)      | 0.947 ± 0.065 m/s (n=500) |
| Avg path length (arrived only)    | 8.11 ± 3.88 m (n=437) |
| Avg episode length                | 12.6 ± 5.8 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 86 (86.0%) | 14 (14.0%) | 0 (0.0%) |
| Robot (sum=500) | 437 (87.4%) | 14 (2.8%) | 49 (9.8%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (14): `16`, `24`, `38`, `41`, `42`, `44`, `50`, `57`, `59`, `60`, `83`, `94`, `97`, `99`

---

## 2026-12-08 18:36:19 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `8` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **89.0%** (89/100) |
| Avg robot nav time (arrived only) | 7.92 ± 3.69 s (n=453) |
| Avg robot speed (all robots)      | 0.958 ± 0.072 m/s (n=500) |
| Avg path length (arrived only)    | 7.56 ± 3.38 m (n=453) |
| Avg episode length                | 11.6 ± 4.6 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 89 (89.0%) | 11 (11.0%) | 0 (0.0%) |
| Robot (sum=500) | 453 (90.6%) | 11 (2.2%) | 36 (7.2%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (11): `6`, `30`, `39`, `43`, `56`, `61`, `64`, `68`, `78`, `80`, `94`

---

## 2026-12-08 20:38:30 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **99.0%** (99/100) |
| Avg robot nav time (arrived only) | 9.15 ± 3.36 s (n=990) |
| Avg robot speed (all robots)      | 0.973 ± 0.032 m/s (n=1000) |
| Avg path length (arrived only)    | 8.88 ± 3.19 m (n=990) |
| Avg episode length                | 14.8 ± 3.6 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 99 (99.0%) | 1 (1.0%) | 0 (0.0%) |
| Robot (sum=1000) | 990 (99.0%) | 2 (0.2%) | 8 (0.8%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `47`

---

## 2026-12-25 23:46:01 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `5` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **94.0%** (94/100) |
| Avg robot nav time (arrived only) | 7.54 ± 3.52 s (n=475) |
| Avg robot speed (all robots)      | 0.969 ± 0.049 m/s (n=500) |
| Avg path length (arrived only)    | 7.27 ± 3.28 m (n=475) |
| Avg episode length                | 11.1 ± 4.1 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 94 (94.0%) | 6 (6.0%) | 0 (0.0%) |
| Robot (sum=500) | 475 (95.0%) | 6 (1.2%) | 19 (3.8%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (6): `19`, `39`, `50`, `65`, `70`, `97`

---

## 2026-12-26 00:19:17 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `10` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `10` |
| robots/episode | `5` |
| obstacles/episode | `5` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **90.0%** (9/10) |
| Avg robot nav time (arrived only) | 6.40 ± 2.48 s (n=45) |
| Avg robot speed (all robots)      | 0.977 ± 0.027 m/s (n=50) |
| Avg path length (arrived only)    | 6.23 ± 2.35 m (n=45) |
| Avg episode length                | 8.9 ± 2.8 s (n=10) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=10) | 9 (90.0%) | 1 (10.0%) | 0 (0.0%) |
| Robot (sum=50) | 45 (90.0%) | 1 (2.0%) | 4 (8.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 10 --seed-strategy episode`)

- **collision** (1): `4`

---

## 2026-12-26 12:34:32 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `5` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **97.0%** (97/100) |
| Avg robot nav time (arrived only) | 7.63 ± 3.73 s (n=489) |
| Avg robot speed (all robots)      | 0.966 ± 0.047 m/s (n=500) |
| Avg path length (arrived only)    | 7.32 ± 3.46 m (n=489) |
| Avg episode length                | 11.7 ± 4.6 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 97 (97.0%) | 3 (3.0%) | 0 (0.0%) |
| Robot (sum=500) | 489 (97.8%) | 3 (0.6%) | 8 (1.6%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (3): `19`, `39`, `70`

---

## 2026-12-26 16:18:58 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `11` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **76.0%** (76/100) |
| Avg robot nav time (arrived only) | 8.17 ± 4.04 s (n=392) |
| Avg robot speed (all robots)      | 0.948 ± 0.056 m/s (n=500) |
| Avg path length (arrived only)    | 7.69 ± 3.67 m (n=392) |
| Avg episode length                | 11.0 ± 5.9 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 76 (76.0%) | 24 (24.0%) | 0 (0.0%) |
| Robot (sum=500) | 392 (78.4%) | 25 (5.0%) | 83 (16.6%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (24): `4`, `7`, `16`, `25`, `28`, `31`, `32`, `35`, `38`, `41`, `42`, `44`, `45`, `46`, `50`, `51`, `52`, `60`, `64`, `71`, `74`, `80`, `88`, `98`

---

## 2026-12-26 17:16:11 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `11` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **76.0%** (76/100) |
| Avg robot nav time (arrived only) | 8.17 ± 4.04 s (n=392) |
| Avg robot speed (all robots)      | 0.948 ± 0.056 m/s (n=500) |
| Avg path length (arrived only)    | 7.69 ± 3.67 m (n=392) |
| Avg episode length                | 11.0 ± 5.9 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 76 (76.0%) | 24 (24.0%) | 0 (0.0%) |
| Robot (sum=500) | 392 (78.4%) | 25 (5.0%) | 83 (16.6%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (24): `4`, `7`, `16`, `25`, `28`, `31`, `32`, `35`, `38`, `41`, `42`, `44`, `45`, `46`, `50`, `51`, `52`, `60`, `64`, `71`, `74`, `80`, `88`, `98`

---

## 2026-12-26 18:09:36 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `5` |
| obstacles/episode | `8` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **91.0%** (91/100) |
| Avg robot nav time (arrived only) | 7.84 ± 3.57 s (n=456) |
| Avg robot speed (all robots)      | 0.953 ± 0.083 m/s (n=500) |
| Avg path length (arrived only)    | 7.47 ± 3.27 m (n=456) |
| Avg episode length                | 11.0 ± 4.7 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 91 (91.0%) | 9 (9.0%) | 0 (0.0%) |
| Robot (sum=500) | 456 (91.2%) | 9 (1.8%) | 35 (7.0%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (9): `5`, `6`, `8`, `30`, `39`, `58`, `67`, `78`, `94`

---

## 2026-12-26 20:40:48 — `ppo_batch_500.pt`

| Field | Value |
|---|---|
| model | `saved_checkpoints\20260507_110350\ppo_batch_500.pt` |
| env yaml | `F:\A-Work\A-My work\1-4DSRL\src\4DSRL_raw\scenarios\dynamic_obstacle\env.yaml` |
| controller yaml | `saved_checkpoints\20260507_110350\config\controller.yaml` |
| seed | `100` |
| seed strategy | `episode` |
| evaluation protocol | `fair-v3` |
| episodes | `100` |
| robots/episode | `10` |
| obstacles/episode | `0` |
| max_steps | `500` |

### Headline metrics

| Metric | Value |
|---|---:|
| method | `4DSRL_MPC` |
| **Success rate (episode-level)** | **99.0%** (99/100) |
| Avg robot nav time (arrived only) | 9.15 ± 3.36 s (n=990) |
| Avg robot speed (all robots)      | 0.973 ± 0.032 m/s (n=1000) |
| Avg path length (arrived only)    | 8.88 ± 3.19 m (n=990) |
| Avg episode length                | 14.8 ± 3.6 s (n=100) |

### Outcome breakdown

| Level | Success | Collision | Timeout |
|---|---:|---:|---:|
| Episode (sum=100) | 99 (99.0%) | 1 (1.0%) | 0 (0.0%) |
| Robot (sum=1000) | 990 (99.0%) | 2 (0.2%) | 8 (0.8%) |

### Failure episode IDs (1-based, reproducible with `--seed 100 --seed-strategy episode`)

- **collision** (1): `47`

---

