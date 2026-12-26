# Training Framework

RL-based adaptive parameter tuning for SRL-MPC using PPO. A shared per-robot policy learns to adjust MPC position/control weights (`ws_pos`, `wu`) and the avoidance margin (`safety_distance`) based on each robot's local observation. `ws_theta` is held fixed at 0.01.

## File Structure

```
training/
├── run_train.py           # Entry point
├── config/
│   ├── env.yaml           # IR-SIM environment config
│   ├── controller.yaml    # SRL-MPC controller config (initial ws/wu/sd, CBF settings)
│   └── train.yaml         # PPO hyperparameters, device, ckpt_dir
└── script/
    ├── env.py                        # IRSimEnv (TorchRL EnvBase)
    ├── policy.py                     # ActorNet, CriticNet, TanhNormal distribution
    ├── train.py                      # Trainer class (PPO training loop)
    ├── policy_eval.py                # Evaluate a trained PPO checkpoint (srl_mpc)
    ├── generate_scenario_figures.py  # Per-frame PNG + GIF dumper for paper figures
    ├── policy_eval_animation.py      # High-res MP4 animations across density grid
    ├── scene_randomizer.py           # Structured per-episode scene reseeding (scenarios with benchmark.yaml)
    ├── kinematics_utils.py           # Arrival / kinematics helpers shared by the eval scripts
    └── benchmark_protocol.py         # Shared evaluation constants (protocol version, 0.4 m arrival threshold)
```

The paper checkpoint ships in `saved_checkpoints/20260507_110350/` (`ppo_batch_500.pt` + `config/` + `note.md` + training logs); new training runs are written to `checkpoints/<timestamp>/`.

### Policy Evaluation CLI

```bash
# PPO policy evaluation
python -m srl_mpc.training.script.policy_eval                          # latest run under checkpoints/, latest checkpoint, checkpoint's saved config
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints     # shipped paper checkpoint (saved_checkpoints/20260507_110350/ppo_batch_500.pt)
python -m srl_mpc.training.script.policy_eval --best                   # ppo_best.pt (only exists when in-training eval was enabled)
python -m srl_mpc.training.script.policy_eval --model path/to/model.pt # specific checkpoint
python -m srl_mpc.training.script.policy_eval -s random_polygon10 -c saved_checkpoints   # scenarios/random_polygon10/ env + checkpoint's controller
python -m srl_mpc.training.script.policy_eval -s cross_geometry -a     # save animation
python -m srl_mpc.training.script.policy_eval --episodes 5 --max-steps 2000
python -m srl_mpc.training.script.policy_eval --ckpt-dir path/to/ckpts # base-of-runs OR a specific run folder (auto-detected)
python -m srl_mpc.training.script.policy_eval --episodes 10            # default --max-steps is 500 (matches training)
python -m srl_mpc.training.script.policy_eval --seed 100               # reproducible RNG (default 100)
python -m srl_mpc.training.script.policy_eval -n 15                    # density override: robot[0].number = 15 (temp yaml)
python -m srl_mpc.training.script.policy_eval --best --deterministic   # use mode of TanhNormal (no sample variance)
python -m srl_mpc.training.script.policy_eval --batch 500              # eval batch 500 (tries ppo_best_b500.pt first, falls back to ppo_batch_500.pt)

# Per-frame scenario figures (paper-figure dumper, separate from numerical eval)
python -m srl_mpc.training.script.generate_scenario_figures                                      # 2 episodes, latest checkpoint
python -m srl_mpc.training.script.generate_scenario_figures -c saved_checkpoints -s random_polygon10   # paper checkpoint + named scenario
python -m srl_mpc.training.script.generate_scenario_figures --episodes 4 --base-seed 200         # 4 episodes, episode k seeded with 200+k
python -m srl_mpc.training.script.generate_scenario_figures -o paper/figures/scenario_demo       # custom output dir

# High-res MP4 animations (paper supplementary; runs srl_mpc across density grid)
python -m srl_mpc.training.script.policy_eval_animation                              # n=10/15/20/25 × 2 episodes (8 MP4s)
python -m srl_mpc.training.script.policy_eval_animation --ckpt-dir saved_checkpoints -n 25 --episodes 1   # single density, single episode
python -m srl_mpc.training.script.policy_eval_animation --width 2560 --height 2560 --dpi 250  # 4K-ish
```

Arrived robots stop in place and wait until all robots reach their goals (or max-steps is reached).

**Config resolution priority (for `policy_eval.py`):**
1. `-s scenario` specified → **env.yaml** from `scenarios/<name>/env.yaml` (the test world), **controller.yaml** from the checkpoint's snapshot (keeps policy under the controller settings it was trained with — avoids out-of-distribution shift).
2. No `-s` → both yamls from the checkpoint snapshot (`checkpoints/<run>/config/`).
3. Fallback → `training/config/` defaults.

**Seeding:** `--seed` (default `100`) is deliberately offset from training seeds `0..9` so eval scenarios don't overlap with training scenarios. Seeds `irsim.make`, `torch`, and `numpy` for full reproducibility. `policy_eval.py --seed-strategy episode` independently derives the IR-SIM scene seed and stochastic-policy seed from `(seed, episode)`, which keeps benchmark cases paired even when methods have different episode lengths. `--seed-strategy training` instead seeds once at process/environment creation and consumes continuous IR-SIM and Torch RNG streams across episodes, matching `IRSimEnv` training and the paper-era evaluator for plain scenarios without `benchmark.yaml`. `--evaluation-protocol paper-20260507` selects the checkpoint-era SRL-MPC arrival bookkeeping and automatically defaults to the training/stateful seed strategy; use it with the checkpoint's frozen `env.yaml` rather than the later `scenarios/random_polygon/env.yaml`. The default `fair-v3` protocol retains episode-isolated seeding and the shared 0.4 m benchmark arrival rule. Record both protocol and strategy with every result: the same numeric seed under different settings does not identify the same scene/action sequence.

**`--max-steps` (default `500`)**: `policy_eval.py`, `generate_scenario_figures.py`, and `policy_eval_animation.py` default to `500` — matches `train.yaml: max_steps: 500` so train/eval episode horizons are identical. A shorter eval horizon (the prior `200`) silently inflated the timeout rate at deployment vs training, because robots that would have arrived at step 250–500 during training got cut off at 200.

**`--deterministic` (policy_eval.py only, default off)**: switches the `ProbabilisticActor` to `ExplorationType.DETERMINISTIC` so it returns the *mode* of the `TanhNormal` distribution instead of a sample. Matches the criterion `Trainer.evaluate()` uses to pick `ppo_best.pt`. Default RANDOM (samples) is what users intuit by "evaluate the policy"; DETERMINISTIC removes sample-variance from the train/eval gap. `policy.eval()` (PyTorch's BatchNorm/Dropout switch) is always called and is **orthogonal** — it has no behavioral effect on this network because it has no BatchNorm or Dropout, only LayerNorm.

**Robot-count override (`-n / --num-robots`)**: writes a temp env.yaml with `robot[0].number=N` and passes it to `irsim.make`. Lets you sweep density (e.g., `-n 10`, `-n 15`, `-n 20`, `-n 25`) without creating scenario files per count. The policy's observation size depends on `neighbor_num × T` (controller.yaml), not `n_robots`, so the trained policy works across densities. Available in `policy_eval.py`, `generate_scenario_figures.py`, and `policy_eval_animation.py`. Note: `-n` was previously the short form of `--no-display` — that short form was dropped; `--no-display` long form still works.

**Held-out paper scenarios (`cross_geometry`, `nonconvex_union`, `circular_polygon`, `through_traffic`)** — each ships with a `benchmark.yaml` describing a structured layout (exchange goals, a circle of radius 4.5 m, or the through-traffic bands). `policy_eval.py` applies it per episode via `scene_randomizer.reset_episode_scene`, reseeding IR-SIM and the layout generator from `(seed, episode)` (default `--seed-strategy episode`), so episode k is the same scene on every run. `generate_scenario_figures.py` and `policy_eval_animation.py` do not read `benchmark.yaml`; for videos of these scenarios use `policy_eval.py -a` or `--save-first-success-animation DIR`. `through_traffic` also declares 5 moving obstacles, which `policy_eval.py` attaches as one-way peers of the controller. Every scenario `controller.yaml` equals the paper checkpoint's controller, so `-s` runs the policy under the controller it was trained with.

**`generate_scenario_figures.py` — paper-figure dumper** (separate from numerical eval): runs the trained SRL-MPC policy for N episodes (default 2) and saves per-frame PNGs + a compiled GIF per episode. Output layout: `scenario_figures/<timestamp>/episode_{i}/{frames/, animation.gif}`. Each episode uses a different seed (`--base-seed + i`) so the env's `random` distribution rerolls geometry between episodes — useful for showing visual diversity in paper figures. Uses the same checkpoint resolution (`--model`, `--best`, `--ckpt-dir`) and per-step controller flow as `policy_eval.py`, so figures match what `policy_eval.py` would render — just persisted on disk. Implementation note: ir-sim's `path_manager` proxy is rebound by `EnvBase.__init__`, so the per-episode `ani_buffer_path` / `ani_path` overrides must be applied **after** `irsim.make()` returns (not before). The script handles this; the comment in the source documents the trap so future maintainers don't move the assignment back to "look cleaner".

**`policy_eval_animation.py` — paper supplementary MP4 dumper**: runs the trained policy with `save_ani=True` and emits one MP4 per `(num_robots × episode)` cell. Defaults: `--num-robots 10 15 20 25`, `--episodes 2` → 8 MP4s under `scenario_animations/<timestamp>/ani_srl_mpc_ep{i}_num{N}.mp4`. Title overlay mirrors `policy_eval.py`'s focus-robot display (`R{i}: t={sim_time}s wp=… wu=… sd=…  ({n_arr}/{n_total} arrived)`). Two non-obvious fixes baked in: (1) the temp env.yaml sets `world.plot.saved_figure.bbox_inches: None` and `world.plot.tight: false` to disable matplotlib's tight-cropping (otherwise frame sizes drift step-to-step as title text length changes), and (2) a custom `_compose_mp4_from_pngs` pads every frame to a common (W, H) rounded up to a multiple of 16, then writes the MP4 directly via imageio — bypasses ir-sim's `env.end()` MP4 path which assumes uniformly-sized frames. Default headless (`display=False`); `--show-window` to watch live.

### Evaluation Output

The eval script prints a summary block at the end:

```
Evaluation Summary
=======================================================
  env yaml:        <path>
  controller yaml: <path>
  model:           <path>                          # policy_eval.py only
  seed: 100                                        # policy_eval.py only
  episodes: 100, robots/episode: 20
  avg episode length: 8.4s (84 steps)
  avg robot nav time (arrived only): 4.70s (47.0 steps, n=1409)
  avg robot speed (all robots):      1.321 m/s (n=2000)
  episode outcomes (sum = 100):
    success:   52 (52.0%)
    collision: 44 (44.0%)
    timeout:    4 ( 4.0%)
  robot outcomes (sum = 2000):
    arrived:  1409 (70.5%)
    collided:   77 ( 3.9%)
    timeout:   514 (25.7%)
```

**Two levels of outcome reporting** (both always included):
- **Episode-level** — each episode is exactly one of `{success, collision, timeout}`:
  - `success`: all robots arrived before max_steps.
  - `collision`: at least one robot collided (episode loop breaks on first collision).
  - `timeout`: hit max_steps without a collision and without full success.
  - `success + collision + timeout == n_episodes` by construction.
- **Robot-level** — each of `n_robots × n_episodes` robots ended as arrived / collided / timeout:
  - Gives finer granularity — e.g., a collision-episode can still have N−1 robots that arrived before the crash.
  - `arrived + collided + timeout == n_robots × n_episodes`.

**Three per-robot averages**:
- `avg robot nav time (arrived only)` — mean time-to-goal across every arrived robot (sample size `n = total arrivals`). Measures planner efficiency independent of episode length.
- `avg robot speed (all robots)` — mean `|v_linear|` across every robot's active frames (pre-arrive / pre-collision). Cruise *fluency* — indicates whether the policy actually moves or freezes.
- `avg path length (arrived only)` — mean trajectory length traveled by arrived robots, computed as `Σ |v|·step_time` integrated over each robot's active window up to arrival. Trajectory *efficiency* — lower = more direct routes, fewer detours. Together with `nav time` it disambiguates "slow but direct" vs "fast but circuitous": `speed × nav_time ≈ path length`. A planner that cruises 5% faster but detours 10% farther is *worse* on path length even though it wins on speed.

**Progress-bar live stats** show only episode-level counts (`success=A/N col=B tout=C`), so the three numbers always sum to the episodes-run-so-far count during the bar's progression.

**Training telemetry differs**: the per-batch logs in `training_log.txt` are **robot-sum counters** (`arr=X col=Y stall=Z rate=%`) because training uses multi-reset episodes where robots get new goals mid-episode. Not directly comparable with eval's per-episode success rate. Keep this distinction in mind when reading training curves vs eval tables.

## Observation (Input)

Each robot constructs its own observation vector independently. Layout: `[self_obs, mu]`.

**All self_obs values are RAW physical units** (m, m/s, rad/s, weight values).
No manual normalization — per-dim scale imbalance is absorbed by `LayerNorm`s
inside the policy network (NavRL-style).

```
observation (per robot): (obs_dim,)
├── self_obs (4,)                        # ego speed + RL-tuned MPC params
│   ├── 0  lin_vel            (m/s)     # body-frame forward speed
│   ├── 1  ws_pos             (weight)  # current MPC position-tracking weight (RL-tuned)
│   ├── 2  wu                 (weight)  # current MPC control-effort weight (RL-tuned)
│   └── 3  safety_distance    (m)       # current MPC avoidance margin (RL-tuned)
│
└── ν (nbr_dim,)                         # neighbor-feature tensor (3-channel)
    └── [sort_mu; sort_dist] flattened   (3 * neighbor_num * T)
        # For each (neighbor, horizon-step): ν_{ij,t} = (μ_x, μ_y, d) where μ is the
        # 2D direction unit-vector along the closest-point line and d is the scalar
        # minimum distance. Sorted by distance, zero-padded for inactive neighbors.
```

**Naming**: $\mu \in \mathbb{R}^2$ is reserved for the 2D direction vector (the dual variable in the support-function formulation, see `formula.md`). The 3-channel concat that the CNN consumes is $\nu = (\mu_x, \mu_y, d) \in \mathbb{R}^3$ — distinct symbol so the 2D μ isn't confused with the 3-channel input. Code variables retain the historical name `mu_dim` (=`3·K·T`) but treat it as "neighbor-feature dim", not "μ dim".

`obs_dim = context_dim + 3 * neighbor_num * T`. With the default config
(`context_dim=4, neighbor_num=5, T=5`): `obs_dim = 4 + 75 = 79`.

**`ws_theta` is NOT in the observation** — it's pinned at `WS_THETA_FIXED=0.01`,
so including it would add a zero-gradient feature.

**Why each remaining feature is load-bearing**:
- `lin_vel` — gives the policy a clean "am I moving or stopped?" signal
  for stall-vs-cruise decisions. Although ego motion partially leaks into ν
  via per-step relative closing rates, exposing the body-frame speed
  directly removes ambiguity (a still ego with closing neighbors looks the
  same in ν as a moving ego with neighbors at fixed distance, but the
  optimal weight tuning differs).
- `ws_pos`, `wu`, `safety_distance` — the policy emits *deltas* on these,
  so a delta is undefined without seeing the current value. The policy
  can't know whether `Δsd = +0.1` means "0.2 → 0.3" or "0.9 → clamp at 1.0".

**Six features removed across cleanup passes** (10-dim → 4-dim):
- `dist_to_goal` — orphan of the disabled `progress` reward; SRL-MPC's
  reference path already knows the goal.
- `v_goal = lin_vel · cos(rel_angle)` — strictly redundant given `lin_vel`
  (still in obs) and `cos(rel_angle)` (now in ν via μ direction signals).
- `min_dist` — already inside ν's d-channel; CNN's `AdaptiveMaxPool2d(1)`
  extracts the per-channel max, which IS this scalar.
- `ang_vel` — yaw rate is recoverable from inter-step state changes.
- `cos(rel_angle)`, `sin(rel_angle)` — goal direction is consumed by
  SRL-MPC's QP via the reference path; the policy adapts weights based on
  local geometry (ν), the ego's speed (`lin_vel`), and current MPC params.

Earlier checkpoints (`context_dim` of 10, 7, 6, 3, or 5) won't load
against the current architecture and need to be retrained.

## Action (Output)

```
action (per robot): (3,)   — three delta tunings on MPC weights/margin
├── 0  Δws_pos              ∈ [-0.5, +0.5]   # delta on MPC position weight
├── 1  Δwu                  ∈ [-0.5, +0.5]   # delta on MPC control-effort weight
└── 2  Δsafety_distance     ∈ [-0.1, +0.1] m  # delta on MPC avoidance margin
```

`ws_theta` is **fixed at 0.01** and is not part of the action — heading tracking
is kept deliberately weak so MPC can turn freely during collision avoidance.

All three actions are **deltas** applied incrementally each step (`param += delta`), then clamped to absolute ranges.

| Parameter | Per-step delta | Absolute clamp | Initial value |
|---|---|---|---|
| `ws_pos` | ±0.5 | **[0.01, 1.0]** | 1.0 |
| `ws_theta` | *fixed* | 0.01 | 0.01 |
| `wu` | ±0.5 | **[0.1, 10.0]** | 1.0 |
| `safety_distance` | ±0.1 | **[0.2, 1.0]** | 0.2 |

**Why `safety_distance` is RL-tuned**: static MPC pins `safety_distance=0.2 m`
for all densities, but the optimal margin is density-conditional (smaller at
low density to allow tighter passing, larger at high density to avoid
infeasible QPs). Letting the policy modulate it per step gives a lever
manual SRL-MPC can't express.

**Why small `Δ` for safety_distance**: 0.1 m / step means traversing the full
[0.2, 1.0] range takes ~8 steps. Smooth changes prevent oscillation and
make the policy learn density-tracked margins rather than thrash.

**Note**: `ws_pos` initial (1.0) sits at the upper clamp — first-step positive
deltas get clipped. Lower the YAML init (e.g. `ws_pos: 0.5`) if you want
two-sided headroom from the start.

**Why delta actions for ws/wu/sd:** Smoother per-step transitions, the YAML defaults serve as a strong prior — the policy only learns *corrections* on top. An earlier version exposed `dx, dy` sub-waypoint offsets as additional absolute actions, but they were removed: the sub-waypoint mechanism added an extra failure mode (orbit-around-goal when `dy` mode-collapsed), introduced gctl divide-by-zero risk in degenerate geometries, and the policy got most of its leverage from the weight tuning. Action space is now strictly the 3 weight/margin deltas.

**Why ws_theta is fixed at 0.01:** The heading cost normalization bound (N_theta = w_max² · scale) is much smaller than the position bound (N_pos = (v_max + v_d)² · scale), so equal ws values make heading cost ~12× more influential than position cost. Pinning `ws_theta` at 0.01 keeps MPC free to turn aggressively during collision avoidance, and removes one dimension from the policy's action space for faster learning.

## Network Architecture

Actor and critic share the same `Encoder` weights. The encoder produces a fused
feature vector; each head maps it to a different output.

NavRL-inspired changes applied incrementally on top of the original design:

- **Two-layer Conv2d** mu encoder (3→16→32) with ReLU + ELU activations,
  giving a 5×5 receptive field over the (neighbor × horizon) grid so each
  output cell sees the entire input before pooling. Channel widths were
  bumped from the earlier 3→8→16 to give the encoder more patterns per
  cell — captures fine-grained "neighbor closing over time" patterns the
  smaller tier could miss.
- **MaxPool** instead of AvgPool — keeps the strongest collision signal per
  channel rather than averaging it away.
- **`LayerNorm`** after the mu projection (NavRL `make_mlp` pattern), so
  `mu_feat` enters the shared concat with stable scale.
- **LeakyReLU + LayerNorm** in actor/critic trunks (was `Tanh`), absorbs
  per-dim scale differences from the raw self_obs.

### Mu 2D CNN Encoding

The neighbor-feature tensor ν (μ direction vectors + scalar distances) is reshaped into
a 2D image and processed with Conv2d. Channels = 3 (μ_x, μ_y, d), spatial =
(neighbor_num, T).

```
ν (nbr_dim,) → reshape to (3, neighbor_num, T)

  Neighbor axis →
    n0   n1   n2   n3   n4
  t0 [ν] [ν] [ν] [ν] [ν]    ↑
  t1 [ν] [ν] [ν] [ν] [ν]    Time axis
  t2 [ν] [ν] [ν] [ν] [ν]    ↓
  t3 [ν] [ν] [ν] [ν] [ν]
  t4 [ν] [ν] [ν] [ν] [ν]

  Each [ν] has 3 channels: (μ_x, μ_y, d)
  Two stacked Conv2d(3→16→32, k=3, pad=1) give a 5×5 receptive field →
  every output cell sees every input cell before MaxPool.
```

### Full Architecture (current — Tier-wide)

```
obs (79,)
 │
 ├─ self_obs (4,)  ─────────────────────────────────────────┐
 │                                                          │
 └─ ν (75,) → reshape (3, 5, 5)                             │
              │                                             │
              ├─ Conv2d(3→16, k=3, pad=1) → ReLU            │
              ├─ Conv2d(16→32, k=3, pad=1) → ELU            │
              ├─ AdaptiveMaxPool2d(1)                       │
              ├─ Linear(32 → 32)                            │
              └─ LayerNorm(32) ──► mu_feat (32,)            │
                                                            │
                          cat ─────────────────────────────►┘
                                  │
                            fused (36,)        ← shared encoder
                                  │
              ┌───────────────────┴───────────────────┐
              ▼                                       ▼
         ActorHead                              CriticHead
         Linear(36 → 64)                        Linear(36 → 64)
         LeakyReLU(0.01)                        LeakyReLU(0.01)
         LayerNorm(64)                          LayerNorm(64)
         Linear(64 → 6)                         Linear(64 → 1)   ← V(s)
         → loc(3), log_scale(3)
              │
              ▼
         scale = log_scale.clamp(-5, 0).exp()    # tighter than [-5, 2] —
              │                                   # prevents tanh-saturation
              ▼                                   # mode collapse to bounds
         TanhNormal(loc, scale, low, high)
         sample → action = (Δws_pos, Δwu, Δsafety_distance)
                          ∈ ([-0.5, 0.5], [-0.5, 0.5], [-0.1, 0.1])

Capacity summary (current widths in srl_mpc/training/script/policy.py):
  mu_feat_dim  = 32   (Encoder arg, MuCNN2DEncoder feat_dim)   — was 16 (Tier-mid)
  hidden_dim   = 64   (ActorNet/CriticNet arg)                  — was 32 (Tier-mid)
  context_dim  =  4   (was 10 → 7 → 6 → 3 → 5 → 4; see Observation section)
  act_dim      =  3   (Δws_pos, Δwu, Δsafety_distance)
  fused_dim    = context_dim + mu_feat_dim = 36

Per-component parameter breakdown (~11.7 K unique trainable params):
  Conv2d(3 → 16, k=3, p=1)         :   448
  Conv2d(16 → 32, k=3, p=1)        : 4,640   ← single biggest layer
  Linear(32 → 32) + LayerNorm(32)  : 1,120
  ── Mu CNN encoder TOTAL          : 6,208   (shared between actor & critic)
  Actor head (Lin36→64 + LN + Lin64→6) : 2,886
  Critic head (Lin36→64 + LN + Lin64→1): 2,561
  ── TOTAL (encoder de-duplicated) : 11,655
```

### "RL is a light tuner on top of MPC"

The network is still small (~11.7 K unique trainable params) — MPC does
the heavy lifting; the policy only needs to nudge `(ws_pos, wu, sd)`.
The current "Tier-wide" widths (mu_feat_dim=32, hidden_dim=64, conv
3→16→32) replaced the earlier "Tier-mid" widths (mu_feat_dim=16,
hidden_dim=32, conv 3→8→16, ~3.4 K params) after sparse-reward training
plateaued at ~93% success and the policy showed signs of capacity-bound
collapse on the heading-tracking + density-conditional sd regime. The
wider tier reached 99-100% on n≤15 and 77% at n=25 with the same
sparse-only reward.

Tier history (for reference / ablation):

- **Tier-B (~1.3 K)**: mu_feat_dim=8, hidden_dim=16, conv 3→4→8 — underfit.
- **Tier-mid (~3.4 K)**: mu_feat_dim=16, hidden_dim=32, conv 3→8→16 — earlier sweet spot, plateaued at lower success rate.
- **Tier-wide (~11.7 K, current)**: mu_feat_dim=32, hidden_dim=64, conv 3→16→32 — current default.

Bumping wider (mu_feat_dim≥64 or hidden_dim≥128) did not improve eval
success and added overfitting risk under sparse reward; Tier-wide is
treated as the upper bound for "light tuner" framing.

Note: smaller network does NOT mean faster PPO convergence. Per-step
wall-clock is dominated by SRL-MPC's QP solve and diffcp's KKT backward,
not the policy forward/backward. Sample efficiency is dominated by the
critic's ability to fit V(s) under sparse-only reward — undersized
critics make advantage estimates noisier, which slows PPO regardless of
the actor's size. Treat shrinks as a paper-aesthetics / inference-cost
tool, not a training-speed lever.

## Training Flow

```
┌──────────────────────────────────────────────────────────────────┐
│  Trainer.start()                                                │
│                                                                  │
│  for each batch from Collector:                                  │
│                                                                  │
│  ┌─ 1. COLLECT ─────────────────────────────────────────────┐   │
│  │  Collector runs policy in IRSimEnv for frames_per_batch   │   │
│  │  steps. Each step:                                        │   │
│  │    env → obs(n_robots, obs_dim)                           │   │
│  │    policy(obs) → TanhNormal → sample deltas per robot     │   │
│  │    env.step: apply deltas → SRL-MPC solve → ir_env.step      │   │
│  │    env → reward(n_robots, 1), done                        │   │
│  └───────────────────────────────────────────────────────────┘   │
│                          │                                       │
│                          ▼                                       │
│  ┌─ 2. GAE (Generalized Advantage Estimation) ──────────────┐   │
│  │  Critic estimates V(s) for each transition.               │   │
│  │  Advantage_t = sum (gamma*lambda)^l * delta_{t+l}         │   │
│  │  where delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)         │   │
│  └───────────────────────────────────────────────────────────┘   │
│                          │                                       │
│                          ▼                                       │
│  ┌─ 3. FLATTEN ─────────────────────────────────────────────┐   │
│  │  (timesteps, n_robots) → individual transitions           │   │
│  │  Each robot-step is an independent training sample.       │   │
│  │  Stored in ReplayBuffer with SamplerWithoutReplacement.   │   │
│  └───────────────────────────────────────────────────────────┘   │
│                          │                                       │
│                          ▼                                       │
│  ┌─ 4. PPO UPDATE (num_epochs x mini-batches) ──────────────┐   │
│  │  Clipped surrogate loss + value loss + entropy bonus      │   │
│  │  → backprop → gradient clip → optimizer step              │   │
│  └───────────────────────────────────────────────────────────┘   │
│                          │                                       │
│                          ▼                                       │
│  ┌─ 5. LOG / EVAL / SAVE ───────────────────────────────────┐   │
│  │  - Per-robot episode rewards (R0:+4.2 R1:-52.3)          │   │
│  │  - Robot termination events (arrived/collided/timeout)    │   │
│  │  - Checkpoints + config snapshots + training_log.txt      │   │
│  │  - Periodic eval with deterministic rollouts              │   │
│  └───────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

## Training Scenario

The PPO policy is trained in a single fixed-density scenario defined by `srl_mpc/training/config/env.yaml`:

| Field | Value | Notes |
|---|---|---|
| World | 10 × 10 m | open arena, `collision_mode: stop` |
| `step_time` | 0.1 s | shared with controller and ir-sim physics |
| Number of robots | **15** | fixed; the policy generalizes to other densities at eval time (evaluate other densities with `policy_eval.py -n N`) |
| Distribution | `random` | start position + goal sampled randomly; `random=True` resets re-roll between episodes |
| Kinematics | `diff` | differential drive (linear + angular velocity, bounded) |
| Shape | random convex polygon | `avg_radius_range: [0.1, 0.4]`, `irregularity_range: [0.1, 1.0]`, `is_convex: true`; **shape re-rolls per `reset(random=True)`** |
| `vel_min / vel_max` | `[-2, -3.14] / [2, 3.14]` | linear + angular speed bounds (m/s, rad/s) |
| `goal_threshold` | 0.3 | arrival = position within 0.3 m of goal |
| `arrive_mode` | `position` | not `position+heading`, so heading at goal is unconstrained |

**Why this scenario.** Random convex polygons with heterogeneous radii give the policy exposure to (a) varying robot footprints (via `avg_radius_range`), (b) shape irregularity (via `irregularity_range`), and (c) different start–goal geometries each episode. Training on disc-only scenarios would let the policy overfit to circular VO geometry; the polygon distribution forces it to rely on the dual-geometric distance signal in the observation rather than disc-radius shortcuts. The eval scenario `scenarios/random_polygon/` is a byte-identical copy so eval matches the training distribution exactly.

**The same `controller.yaml` is used at training and eval** (saved in `checkpoints/<run>/config/`):
- SRL-MPC parameters init: `ws_pos=1.0, wu=1.0, ws_theta=0.01, safety_distance=0.2, ro_obs=100, neighbor_num=5, receding=5, desired_speed=1.0, speed_bound=[2.0, 3.14], acce_bound=[2.0, 2.0]`
- Avoidance term: `cbf=true, distance_cost=false` (HOCBF only; see "Avoidance Term Ablations" below)
- CBF knobs: `cbf_horizon=3, cbf_neighbors=3, gamma=0.9` (decay rate)

**Training-time eval scenarios** are NOT separate scenarios — `Trainer.evaluate()` runs deterministic rollouts in the SAME `IRSimEnv` instance used for collection (`train.py:533`). Standalone post-training eval (`policy_eval.py`) uses `random_polygon` (or any other scenario) with `--seed 100` to ensure non-overlap with training seeds 0..9.

## Reward, Parameters & Done

### Reward Design

Per-robot reward is the sum of enabled components. Each component has a `weight`, a `sign` (+1 for bonus, -1 for penalty), and an `enabled` flag. A component contributes `sign * weight * term` to the reward.

**Current configuration** (check `REWARD_CONFIG` in `env.py` for ground truth — all `_compute_reward` paths are gated by `enabled` flags so only the four below contribute; the paper checkpoint's `note.md` records the same set):

| Component | Formula | Type | Purpose |
|---|---|---|---|
| `arrival` | `+40.0 · 𝟙[arrived]` | sparse | one-shot per robot per episode |
| `collision` | `-80.0 · 𝟙[collided]` | sparse | one-shot, robot silently resets (Arrival : Collision = 1 : 2) |
| `step_penalty` | `-0.05` per step | dense | small time pressure → shorter trips, tighter paths |
| `safety` | `-1.0 · log(sd / min_dist) / log(SD_MAX/SD_MIN)` when `min_dist < sd` (clamped to [0, 1]) | dense | log-barrier coupled to the declared `safety_distance` — see formula block below |

**Currently disabled** (formulas kept for reference; toggle `enabled: True` in `REWARD_CONFIG` to reactivate any of these):

| Component | Formula | Note when re-enabling |
|---|---|---|
| `progress` | `+0.3 · (prev_dist − curr_dist)` to final goal | Strongest dense shaping signal; turn back on if sparse-only training stalls. |
| `progress_velocity` | `+0.1 · max(0, lin_vel · cos(rel_angle))` | Creates a "slow basin" — robots get +reward for slow forward motion. |
| `stall` | `-0.2 · 𝟙[\|v\| < 0.1]` | Anti-deadlock; pairs with timeout to plug the freeze-and-survive loophole. |
| `safety_distance_penalty` | `-0.2 · log(SD_MAX/sd) / log(SD_MAX/SD_MIN)` | Counters sd-collapse to clamp min. |
| `timeout` | `-10.0 · 𝟙[timed-out]` | Closes "freeze and ride out the clock" net-zero loophole — see "training risk" below. |
| `speed_cost` | `-0.1 · ‖v − v_ref‖` | Speed tracking — punishes intelligent slowing, leave off in dense scenes. |
| `goal_velocity` | `+0.05 · v · cos(subgoal, final_goal)` | Subgoal-alignment reward; conflicts with `progress`. |
| `state_cost` | `-0.01 · ‖pos − ref_pos‖` | Tight path tracking. |
| `backward` | `-2.0 · \|v\|` if `v < 0` | Forbid reversing. |
| `oscillation` | `-2.0 · 𝟙[sign flip]` | Suppress direction jitter. |
| `param_smooth` | `-0.1 · ‖Δaction‖` | Penalize aggressive policy outputs. |
| `detour_when_stalled` | DEPRECATED | Required `dx/dy` actions that no longer exist. |

**Why mostly sparse**: `arrival` and `collision` train the policy on the same outcome metrics the eval script reports (success / collision rates), so there is little shaping bias to tune away. The two dense terms are deliberately light — `step_penalty` adds gentle time pressure and `safety` only fires when a robot violates the margin it declared — so MPC's own QP still does the per-step shaping inside the controller.

**Training risk to watch**: the `timeout` penalty is off, so a robot that freezes for 50 consecutive steps gets silently reset (see `_done`-loop) without a one-shot penalty; only `step_penalty` (−0.05/step, i.e. −25 over a 500-step episode) discourages freezing. Diagnostic to monitor in `training_log.txt`: `batch:` outcome counts — if `s` (success) and `c` (collision) both stay near 0 while `t` (timeout) dominates for many batches, the policy has settled into the freeze basin and you may want to re-enable `timeout` (−10) and/or `progress` (+0.3) as shaping anchors.

**`safety_distance_penalty` formula** (`env.py::_compute_reward`) — log-barrier on the policy's chosen sd. *Currently disabled* (kept here as documentation for the toggle):
```python
sd_clip = max(sd, SD_MIN)
deficit = log(SD_MAX / sd_clip) / log(SD_MAX / SD_MIN)   # ∈ [0, 1]
r += -w · max(0, min(1, deficit))
```
Gentle in middle of [SD_MIN, SD_MAX], sharp as `sd → SD_MIN`. With current `SD_MIN, SD_MAX = 0.2, 1.0` and `weight = 0.2` (note: `log(SD_MAX/SD_MIN) = log(5) ≈ 1.609`):

| `safety_distance` | per-step penalty |
|---:|---:|
| 0.20 (clamp min) | **−0.200** |
| 0.30 | −0.127 |
| 0.50 | −0.073 |
| 0.70 | −0.038 |
| 1.00 (clamp max) | 0 |

**Why this exists**: with `safety_distance` as the 3rd policy-action component (`Δsafety_distance`), the policy could collapse `sd` to its minimum (0.2 m) — letting MPC plan tighter trajectories with more progress / less stall, at the cost of more collisions. This penalty discourages collapse without forbidding low sd entirely (the policy is free to drop sd briefly when there's a clear progress payoff).

**`safety` log-barrier** (`env.py::_compute_reward`) — **coupled** to the policy's current sd choice. *Currently enabled* (`weight = 1.0`):
```python
if min_dist < sd:                                     # only fires below declared margin
    md_clip = max(min_dist, 0.01)                     # numerical floor (not SD_MIN)
    deficit = log(sd / md_clip) / log(SD_MAX / SD_MIN)
    r += -w · max(0, min(1, deficit))
```
Penalty depth at `weight=1.0` across (`sd`, `min_dist`) under current `[SD_MIN, SD_MAX] = [0.2, 1.0]` (penalty fires only when `min_dist < sd`; otherwise 0):

| `min_dist` ↓ \ `sd` → | 1.0 | 0.5 | 0.3 | 0.2 |
|---:|---:|---:|---:|---:|
| 1.00 | 0 | 0 | 0 | 0 |
| 0.70 | −0.222 | 0 | 0 | 0 |
| 0.50 | −0.431 | 0 | 0 | 0 |
| 0.30 | −0.748 | −0.317 | 0 | 0 |
| **0.20** | **−1.000** | −0.569 | −0.252 | 0 |
| 0.10 | −1.000 | −1.000 | −0.683 | −0.431 |

**Coupling effect** (designed to pair with `safety_distance_penalty`, which is currently disabled):
- Declare high sd + maintain distance → no penalty (best)
- Declare high sd + actual distance low → big `safety` penalty
- Declare low sd → no `safety` penalty, BUT `safety_distance_penalty` fires for the low-sd choice itself
- Net: policy is forced to declare a sd that *matches* the clearance it actually achieves

**`timeout` one-shot** (`env.py` per-robot done loop + episode-end truncation). *Currently disabled* — see "training risk" note above:
- Per-robot stall-timeout: when `_stall_steps[i] >= STALL_TIMEOUT_THRESHOLD` (= 50) and the robot is silently reset, apply −10 on that transition step (gated by `enabled`, line 793).
- Episode-end: when `_step_count >= max_steps` and a robot hasn't arrived (and isn't being reset on this same step), apply −10 on the closing step (gated, line 840).
- The reset behavior itself is **not** gated by the reward toggle — frozen robots still get reset every 50 stall steps. Only the −10 penalty is suppressed.

**Sparse vs dense balance** (current config):
- Sparse terms: `arrival` (+40) and `collision` (−80). Arrival : Collision = **1 : 2**.
- Dense terms: `step_penalty` (−0.05/step) and the coupled `safety` log-barrier (at most 1.0/step, only when `min_dist < sd`). Both are small relative to the terminal signals, so credit assignment still rests mainly on PPO's value function backing up the sparse terminal rewards through `γ = 0.99`.
- MPC's QP shapes per-step behavior inside the controller; the policy only needs to nudge `(ws_pos, wu, sd)`.

### Reward Config (`REWARD_CONFIG` in env.py)

Toggle rewards by setting `enabled: True/False` in the dict at the top of `env.py`:

```python
REWARD_CONFIG = {
    "state_cost":    {"enabled": False,  "weight": 0.01,  "sign": -1, "desc": "path deviation penalty"},
    "goal_velocity": {"enabled": False,  "weight": 0.05,  "sign": +1, "desc": "v · cos(subgoal, final_goal)"},
    "progress":      {"enabled": False,  "weight": 0.3,   "sign": +1, "desc": "(prev_dist - curr_dist) to final goal"},
    "speed_cost":    {"enabled": False,  "weight": 0.1,   "sign": -1, "desc": "linear speed deviation penalty"},
    "backward":      {"enabled": False,  "weight": 2.0,   "sign": -1, "desc": "backward motion penalty"},
    "stall":         {"enabled": False,  "weight": 0.2,   "sign": -1, "desc": "stall penalty (|v| < 0.1)"},
    "step_penalty":  {"enabled": True,   "weight": 0.05,  "sign": -1, "desc": "per-step time penalty"},
    "oscillation":   {"enabled": False,  "weight": 2.0,   "sign": -1, "desc": "direction reversal penalty"},
    "safety":        {"enabled": True,   "weight": 1.0,   "sign": -1, "desc": "log-barrier on min_dist coupled to current sd"},
    "param_smooth":  {"enabled": False,  "weight": 0.1,   "sign": -1, "desc": "penalize large parameter deltas"},
    "detour_when_stalled":     {"enabled": False, "weight": 0.2, "sign": +1, "desc": "DEPRECATED — dx/dy removed from action space"},
    "safety_distance_penalty": {"enabled": False, "weight": 0.2, "sign": -1, "desc": "log-barrier penalty for low safety_distance"},
    "progress_velocity":       {"enabled": False, "weight": 0.1, "sign": +1, "desc": "rewards forward motion toward goal at any speed"},
    "arrival":       {"enabled": True,   "weight": 40.0,  "sign": +1, "desc": "goal arrival bonus (one-shot per robot per episode)"},
    "collision":     {"enabled": True,   "weight": 80.0,  "sign": -1, "desc": "collision penalty (robot silently resets)"},
    "timeout":       {"enabled": False,  "weight": 10.0,  "sign": -1, "desc": "one-shot on stall_timeout reset OR episode max_steps without arrival"},
}
```

The current run uses the two sparse terminal rewards (`arrival`, `collision`) plus `step_penalty` and `safety`; every other shaping term is off. After training, the per-checkpoint `note.md` (written by `Trainer._write_run_note`, see "Checkpoint Saving" below) records this snapshot exactly so historical checkpoints stay self-explanatory even if `REWARD_CONFIG` is later edited.

### Combined View: Reward + Controller Parameters

| Category | Component | Value | Sign | Enabled | Notes |
|---|---|---|---|---|---|
| **Reward (dense)** | progress | `(prev_dist − curr_dist) · 0.3` | +1 | False | Rewards net approach; re-enable if sparse-only stalls |
| | stall | `0.2 if \|v\| < 0.1` | -1 | False | Anti-deadlock pressure |
| | safety | `1.0 · log(sd / min_dist) / log(SD_MAX/SD_MIN)` when `min_dist < sd` | -1 | **True** | Coupled-to-sd log barrier on actual clearance |
| | safety_distance_penalty | `0.2 · log(SD_MAX/sd) / log(SD_MAX/SD_MIN)` | -1 | False | Log-barrier on chosen sd; counters collapse to clamp min |
| | progress_velocity | `0.1 · max(0, lin_vel · cos(rel_angle))` | +1 | False | Reward forward motion at any speed |
| | detour_when_stalled | (deprecated) | +1 | False | Required dx/dy actions which are no longer exposed |
| | speed_cost | `‖speed_err‖ * 0.1` | -1 | False | Speed tracking |
| | goal_velocity | `v · cos(sub, goal) · 0.05` | +1 | False | Alignment reward; conflicts with `progress` |
| | state_cost | `‖pos_err‖ * 0.01` | -1 | False | Path tracking |
| | step_penalty | `0.05` | -1 | **True** | Per-step time cost |
| | param_smooth | `‖action‖ * 0.1` | -1 | False | Penalize large deltas |
| | backward | `\|v\| * 2.0` | -1 | False | Reverse motion |
| | oscillation | `2.0` | -1 | False | Direction jitter |
| **Reward (sparse)** | arrival | `40.0` | +1 | **True** | Goal reached — one-shot per robot per episode |
| | collision | `80.0` | -1 | **True** | Collision (irsim physics) — 2× arrival; robot silently resets |
| | timeout | `10.0` | -1 | False | One-shot on stall_timeout reset OR episode max_steps; off in current run |
| **MPC weights (RL-tuned)** | ws_pos | init=1.0, **range=[0.01, 1.0]** | delta ±0.5/step | Position tracking |
| | wu | init=1.0, **range=[0.1, 10.0]** | delta ±0.5/step | Control effort |
| | safety_distance | init=0.2, **range=[0.2, 1.0]** | delta ±0.1/step | MPC avoidance margin (density-conditional) |
| **MPC weights (fixed)** | ws_theta | 0.01 | fixed | Heading tracking — low to allow free turning |
| | ro_obs | 100 | fixed | Collision avoidance penalty |
| | desired_speed | 1.0 m/s | fixed | Reference speed |
| | speed_bound | [2.0, 3.14] | fixed | [linear, angular] max |
| | acce_bound | [2.0, 2.0] | fixed | [linear, angular] max |
| **Solver / debug** | distribute | true | fixed | Local neighbor solving |
| | cbf | true | fixed | Soft HOCBF penalty enabled |
| | distance_cost | false | fixed | Soft distance penalty (current runs isolate CBF by disabling this) |
| | gamma | 0.9 | fixed | CBF decay rate |
| | cbf_horizon | 3 | fixed | CBF lookahead steps |
| | cbf_neighbors | 3 | fixed | CBF neighbor count |
| | neighbor_num | 5 | fixed | Neighbors for collision |
| | receding | 5 | fixed | MPC horizon |

All of `distribute`, `cbf`, `distance_cost` live in the `debug:` block of `controller.yaml` and are consumed by SRL-MPC core. The `detour` flag in older configs is now ignored (the dx/dy sub-waypoint code was removed).

Done signals are **per-robot** (independent fate) — **eval-style dynamics**:
- **Adaptive parameter state**: matching the paper evaluator, `ws_pos`, `wu`, and `safety_distance` persist across both full episode resets and the internal per-robot resets below. A newly constructed process starts from controller YAML; `ws_theta` remains fixed at `0.01`.
- **Arrived**: robot reaches goal → **stays at goal, zero velocity, waits** (arrival bonus paid once on transition). MPC solver auto-skips the QP solve for arrived robots (`if robot.arrive: return zero_action` in `mpc_solver.py`) — compute drops as robots arrive. Also avoids the `update_ipath` NaN (start≈goal would divide by zero in gctl).
- **Collided** (moving robot): irsim physics collision → silently reset to new goal, others continue. Counted in `_collide_count[i]`. The `collision` reward (−w) and the `timeout` reward (−w on stall_timeout) fire on the transition step. Path regeneration after reset is guarded against `start ≈ goal` (skips `set_ipath_with_state` if `‖new_pos − goal‖ ≤ 0.1 m`) to avoid the gctl divide-by-zero NaN.
- **Stall timeout**: `|v| < 0.1` for 50 consecutive steps → silently reset, `timeout` penalty applied. Same path-regen guard.
- **Arrived robots in persistent overlap** (two arrived robots with goals close enough that polygon boundaries intersect): handled by `_arrived_overlap_steps[i]` counter. The first overlap step is counted once (not every step — keeps `collide_count` from inflating), and ir-sim's `collision_flag` is left as-is so its `check_collision_status` (only fires on `False→True`) doesn't re-log every step. After **`ARRIVED_OVERLAP_RESET_THRESHOLD = 5`** consecutive overlap steps, the robot is **forcibly un-arrived and reset** to a fresh random start/goal — gets it out of the deadlock. Without this, two arrived robots with adjacent goals would loop forever logging warnings.
- **Truncated**: max_steps reached **OR all robots permanently arrived** → all robots truncated, episode ends. Robots that didn't arrive at episode end pay the `timeout` penalty.
- Arrival stays latched (unless un-arrived by overlap-reset); collision/stall resets are internal — `terminated` is NOT set (avoids TorchRL full env reset).
- Permanently-arrived robots contribute `reward = 0` after the arrival-step bonus; they don't accumulate stall/speed_cost while waiting.

**Batch summary (current format)**:

```
b<N>/<total>  <outcome>  batch: s=<S> c=<C> t=<T> /<N_batch>(<rate_batch>) \
                         win50: <S>/<C>/<T>/<N_win>(<rate_win>) \
                         r<reward> obj<loss_obj> crit<loss_crit> lr<lr>
```

Each completed episode is classified into exactly one of three eval-aligned labels (same as `policy_eval.py`):
- **`success`** (green): all robots permanently arrived AND zero collisions AND zero stalls.
- **`collision`** (red): at least one collision event (overrides other labels — matches eval).
- **`timeout`** (yellow): neither of the above — some robot didn't arrive at max_steps, or stall-timeout events occurred.

Fields:
- **`<outcome>`**: label of the *last completed episode* in this batch.
- **`batch: s=S c=C t=T /N(rate%)`** — counts of episodes that *finished during this batch*. Invariant: `s + c + t == N`. With current `frames_per_batch=1000, n_robots=15, max_steps=500`, a typical batch sees 0–1 completed episodes (most batches show `/0(—)`); read win50 for trend instead.
- **`win50: S/C/T/N(rate%)`** — sliding window over the **last 50 completed episodes** (`env.RECENT_WINDOW = 50`). Ramps from 0 to 50 in the first ~25–50 batches, then slides forward. Smoother — at N=50, σ ≈ 7 pp, so a ±10% change is a real trend.

**Why both:**
- `batch:` shows this batch's contribution; useful for spotting anomalies (an all-collision batch is a clear signal).
- `win50:` shows current policy quality as a stable estimate. Use this for reading training progress at a glance.

**Log files** (`Trainer._save_checkpoint` writes both per save):

- `training_log.txt` — **human-readable progress lines** mirroring the live console output:

  ```
  b1/100         — batch: s=0 c=0 t=0 /0(—) win50: 0/0/0/0(—) r-0.05 obj+0.01 crit0.18 lr3e-04
  b50/100  success batch: s=2 c=0 t=0 /2(100%) win50: 41/2/7/50(82%) r+0.18 obj+0.00 crit1.02 lr5e-05
  b76/100  timeout batch: s=0 c=0 t=1 /1(0%)   win50: 42/1/7/50(84%) r+0.09 obj+0.01 crit0.43 lr4e-05
  ```

- `training_log.tsv` — **tab-separated columnar** for analysis (`pandas.read_csv(path, sep='\t')`).
  Columns: `batch`, `reward_mean`, `last_outcome`, `done`, `collisions`, `stalls`,
  `batch_ep`, `batch_success`, `batch_collision`, `batch_timeout`, `batch_success_rate`,
  `win_n`, `win_success`, `win_collision`, `win_timeout`, `win_success_rate`,
  `ep_total`, `ep_success`, `ep_collision`, `ep_timeout`, `succ_running`,
  `loss_obj`, `loss_crit`, `loss_ent`, `lr`, plus per-robot reward sums (`robot_0` … `robot_{n-1}`).

**Why "eval-style" is the new default** (changed from the old silent-arrival-reset design):
- Matches `policy_eval.py` dynamics → no train/eval distribution shift.
- Fixes the gctl divide-by-zero NaN ("Found a NaN in A") that occurred when an arrived robot's `update_ipath_from_current_state` ran with start≈goal.
- Compute drops over the episode as robots complete — MPC solver skips arrived robots.
- Trade-off: fewer arrival events per episode (1 vs ~7), so dense-reward weights are kept small relative to `arrival=20` so the single-shot signal still dominates cumulative dense costs.

**Collision-counting subtlety**: when robot B crashes into permanently-arrived robot A, both get `collision_flag=True` in ir-sim. The old skip-arrived-robots code silently missed A's collision. Current code:
- For **moving robots** (not yet arrived): if collision detected, reset + count.
- For **arrived robots**: if collision detected (moving robot crashed into them), count the collision AND clear the flag (stays parked, no re-count on subsequent steps).
- For **arrival-step overlap** (robot arrives AND collides in same step): both events counted — rare but possible when a robot enters its goal region while touching a neighbor.

**Post-step arrival re-check** (`env.py::_step` and `policy_eval*.py`): the
controller's `arrive` flag is set by `check_arrive(states)` BEFORE
`ir_env.step()` advances the physics. Without re-checking after the step, a
robot that arrives DURING `ir_env.step()` would still have `arrive=False`
(because the pre-step check ran a moment too early). If that robot
incidentally brushes a neighbor in the same step, `ir_env.robot_list[i].collision`
becomes True and the robot gets **mis-classified as a collision**.

The current code calls `controller.robots.check_arrive(post_states)` again
after `ir_env.step()` and overwrites `info["arrive"]` in-place with the
post-step result. This affects both `_compute_reward` (correct `+arrival`
bonus instead of wrong `−collision`) and `_done` (correct episode
classification). Same fix is applied in `policy_eval.py`.

ir-sim's collision warning (`object_base.py::check_collision_status`) only
fires the FIRST step a contact is detected (`if not self.collision_flag`),
so a fleeting one-step brush at the arrival moment may flash a warning that
is easy to miss — and would silently cost the policy a misclassified
arrival without this fix.

## Visualization

- Display is enabled via `display: true` in `train.yaml`
- Title shows the **lowest-ID still-moving robot's** parameters and rolls forward as robots arrive: e.g. `R0: wp=0.35 wu=0.60 sd=0.30  (3/15 arrived)`. When robot 0 arrives the title rolls to robot 1, then robot 2, etc. Falls back to `R0` only when every robot has arrived.
- `(N_arrived/N_total arrived)` counter in the title shows progress through the episode at a glance.
- Closing the matplotlib window continues training silently.

## Checkpoint Saving

Each checkpoint save creates:

```
checkpoints/<timestamp>/
├── config/                # Snapshot of training configs
│   ├── env.yaml
│   ├── controller.yaml
│   └── train.yaml
├── note.md                # Reward design + action bounds snapshot (written once on first save)
├── training_log.txt       # Human-readable progress lines (mirrors live console)
├── training_log.tsv       # Tab-separated columnar metrics (pandas-friendly)
├── training_rewards.png   # Per-robot reward plot (generated on completion)
├── ppo_batch_10.pt        # Periodic checkpoints (every save_interval batches)
├── ppo_best.pt            # Highest eval success rate (reward as tiebreaker) — canonical name, what `--best` loads
├── ppo_best_b143.pt       # Same weights as ppo_best.pt, batch number in the filename so you can see at a glance which batch produced the best
└── ppo_final.pt           # Final model
```

`note.md` is written **once on the first checkpoint save** by `Trainer._write_run_note` and skipped on every subsequent save (so manual edits and eval-script appends are preserved). It captures everything that lives in code rather than YAML:
- Run metadata: start time, total_frames, frames_per_batch, PPO hyperparameters, device.
- **Reward design** — two tables: `enabled` components (with sign × weight + description) and `disabled` components (for visibility into which toggles were available). Source: `env.py:REWARD_CONFIG`.
- **Action space** — per-step Δ ranges and absolute clamps for `(ws_pos, wu, safety_distance)`, plus the pinned `ws_theta` value. Source: `env.py:IRSimEnv.{WS,WU,SD}_{MIN,MAX}` and `WS_THETA_FIXED`.

Why this matters: `REWARD_CONFIG` and the WS/WU/SD class attrs aren't in any YAML, so the existing `config/` snapshot doesn't capture them. Without `note.md` you'd need to `git blame` against the training start timestamp to learn which reward components were active for a given checkpoint. After training completes, `policy_eval*.py` runs append their evaluation summaries below the design block, so `note.md` becomes a self-contained log of "what this checkpoint is + how it has been evaluated".

## Configuration (train.yaml)

```yaml
# Environment
max_steps: 500            # Max episode length (env steps). Eval-style: each robot arrives
                          # once and waits, so theoretical max arrivals/episode == n_robots.
                          # Episode ends early when all arrived. All four eval scripts
                          # default to --max-steps 500 to match this — train/eval horizon
                          # parity is critical (a shorter eval horizon inflates timeouts).
display: true             # Show visualization (closeable without stopping training)
device: cpu               # 'cpu' or 'cuda'
ckpt_dir: null            # Checkpoint dir (null = auto-timestamped)
seed: 0                   # Fixed training seed for reproducibility (PPO has high seed
                          # variance; use 0/1/2 for variance sweeps, keep eval seeds 100+)

# Training schedule
total_frames: 10000000    # frames = env_steps × n_robots. With frames_per_batch=1000
                          # that's ~10,000 PPO batches.
frames_per_batch: 1000    # 1000 frames / n_robots(15) ≈ 67 env steps per batch.
                          # Lower than max_steps means a typical batch sees 0–1 completed
                          # episodes; the win50 sliding window smooths this out.
sub_batch_size: 500       # Mini-batch size for PPO (must divide frames_per_batch).
num_epochs: 3             # PPO passes per batch (was 1; bumped to give the wider
                          # Tier-wide net more reuse of each batch's gradient signal —
                          # standard PPO uses 3–10 epochs per batch).

# PPO hyperparameters
gamma: 0.99               # Discount factor
lambda: 0.95              # GAE lambda (bias-variance trade-off)
clip_epsilon: 0.2         # PPO clip range
entropy_coeff: 0.01       # Entropy bonus coefficient
lr: 0.0003                # Initial learning rate (3e-4)
lr_step_size: 300         # StepLR: multiply LR by lr_decay_factor every N batches
lr_decay_factor: 0.8      # 3e-4 → 2.4e-4 at b300 → 1.92e-4 at b600 → 1.54e-4 at b900
                          # → 9.83e-5 at b1500 → 3.22e-5 at b3000. Long non-zero tail
                          # so PPO can still fine-tune late in training.
max_grad_norm: 1.0        # Gradient clipping norm

# Evaluation
eval_interval: 0          # 0 = in-training eval disabled (no ppo_best.pt); set e.g. 50 to enable
save_interval: 50         # Save checkpoint every N batches
eval_rollout_steps: 500   # Max steps for eval episodes (matches max_steps; was 200 — that
                          # let "stall-and-survive" win the best-checkpoint race because
                          # short episodes hide stalling).
```

### Best-checkpoint selection (`Trainer.evaluate` + `Trainer.start`)

`ppo_best.pt` is updated when an eval beats the current best. The selection criterion is **success rate first, mean total reward as tiebreaker** (`train.py:start`). Pure-reward selection lets a stall-and-survive policy win — it skips the −80 collision penalty, only pays −10 timeout, and the policy collapses to `wu→0.1` (control unconstrained but no goal-tracking pressure either, so MPC freezes). Success-rate-first selection rewards actual arrivals.

**Best-batch tagging**: alongside `ppo_best.pt` (canonical filename, never changes — what every downstream `--best` resolver looks up), the trainer also writes `ppo_best_b<N>.pt` where `<N>` is the 1-based batch number that produced the current best. The previous tagged snapshot is **deleted** when a new best is set, so the directory contains exactly one `ppo_best_b*.pt` at any time. This way you can `ls` the run dir and immediately see which batch the policy peaked at — without having to grep `training_log.txt` for the last `(best)` annotation. The training-complete summary line also reports `Best eval — success: X%, reward: ±Y, from batch N`.

`Trainer.evaluate(n_episodes=10)` (was `3`) runs that many deterministic rollouts of `eval_rollout_steps=500` env steps each. Returns `(mean_reward, success_rate, n_eval_ep, n_eval_succ)`. Success is counted against the env's running `_total_episodes` / `_total_success` counters via pre/post deltas, so the success classification matches `policy_eval.py` exactly (collision > timeout > success ordering, stall-timeouts disqualify success). Eval rollouts spill into the env's running counters since the env state is shared — accept the small bookkeeping contamination rather than spinning up a separate eval env.

### Episodes vs batches — alignment math

```
env_steps_per_batch = frames_per_batch / n_robots = 1000 / 15 ≈ 67
max_episode_length  = max_steps                   = 500
→ Episodes/batch ≈ 0–1 (each batch typically covers a fraction of an episode).
→ Many in-progress batches show /0(—); win50 sliding window smooths the noise.
```

If `frames_per_batch` and `max_steps × n_robots` get out of balance, you'll see
many `batch: /0(—)` lines (in-progress episodes). With the current ~67 env steps/batch vs 500 max_steps episode, this is expected — read win50 for trend.

## Avoidance Term Ablations (`debug.cbf` × `debug.distance_cost`)

Both terms are soft penalties in the ego cost, independently toggled. The repo enforces `cbf or distance_cost` (at least one must be on).

- **Formulation** (`srl_mpc/core/robot.py:distributed_ego_problem_formulation`):
  - `distance_cost: true` adds soft distance penalty `0.5·ro_obs·‖neg(h)‖²` — direct safety floor, all horizon steps × neighbors.
  - `cbf: true` adds soft HOCBF penalty `0.5·ro_obs · ‖neg(ψ₁(t+1) − (1−α₂)·ψ₁(t))‖²` over `cbf_horizon` × `cbf_neighbors` — lookahead that lets the ego turn rather than just brake.
- **HOCBF**: Second-order CBF reasons about future safety (ω_t → θ_{t+1} → p_{t+2}), so the policy can learn to turn earlier. Standard (degree-1) CBF would only constrain position and miss this.
- **Current training config** (`distance_cost: false, cbf: true`) — isolates the CBF term. Use `cbf: true, distance_cost: true` to stack both; `cbf: false, distance_cost: true` is the plain soft-avoidance baseline.
- **gamma**: Fixed at construction time (not runtime-adjustable due to DPP constraint).
- **Deployment**: For real-world safety, prefer `cbf: true` (stacked or alone). Disabling both is rejected by assertion.
