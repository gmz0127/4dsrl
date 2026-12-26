"""PPO Trainer for adaptive SRL_MPC parameter tuning.

Main training loop that collects experience from IRSimEnv via TorchRL's
Collector, computes GAE advantages, and updates a shared per-robot
policy using clipped PPO.

Training pipeline (each batch iteration):
  1. Collector rolls out the policy in the env for `frames_per_batch` steps
  2. GAE computes per-robot advantages from the collected transitions
  3. Data is flattened and fed into a replay buffer
  4. For `num_epochs` epochs, sample mini-batches and do PPO gradient updates
  5. Periodically evaluate with deterministic rollouts and save checkpoints

Usage:
    from srl_mpc.training.script.train import Trainer
    trainer = Trainer.from_config(env_yaml, controller_yaml, train_yaml)
    trainer.start()
"""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn, MofNCompleteColumn

import torch
import torch.nn as nn
import yaml
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer, SamplerWithoutReplacement
from torchrl.envs import TransformedEnv, StepCounter
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from srl_mpc.configure import Project_Root
from srl_mpc.training.script.env import IRSimEnv, REWARD_CONFIG
from srl_mpc.training.script.policy import make_policy_and_critic


class Trainer:
    """PPO trainer for multi-robot adaptive SRL_MPC weight tuning.

    The trainer manages the full lifecycle:
      - Environment (IRSimEnv) creation with StepCounter transform
      - Actor-Critic policy construction (dims derived from env)
      - Collector for on-policy rollouts
      - ClipPPOLoss + GAE for PPO optimization
      - Periodic evaluation and checkpoint saving
    """

    def __init__(
        self,
        env: IRSimEnv,
        train_config: dict,
    ):
        device = train_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.train_config = train_config

        # --- PPO Hyperparameters ---
        self.total_frames = train_config.get("total_frames", 1_000_000)
        self.frames_per_batch = train_config.get("frames_per_batch", 2000)
        self.sub_batch_size = train_config.get("sub_batch_size", 256)
        self.num_epochs = train_config.get("num_epochs", 10)
        self.gamma = train_config.get("gamma", 0.99)
        self.lmbda = train_config.get("lambda", 0.95)
        self.clip_epsilon = train_config.get("clip_epsilon", 0.2)
        self.entropy_coeff = train_config.get("entropy_coeff", 0.01)
        self.lr = train_config.get("lr", 3e-4)
        # StepLR: multiply LR by `lr_decay_factor` every `lr_step_size` batches.
        self.lr_step_size = train_config.get("lr_step_size", 300)
        self.lr_decay_factor = train_config.get("lr_decay_factor", 0.8)
        self.max_grad_norm = train_config.get("max_grad_norm", 1.0)
        self.eval_interval = train_config.get("eval_interval", 50)
        self.save_interval = train_config.get("save_interval", 50)
        self.eval_rollout_steps = train_config.get("eval_rollout_steps", 200)

        # --- Checkpoint directory ---
        ckpt_dir = train_config.get("ckpt_dir", None)
        if ckpt_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ckpt_dir = Project_Root.parent / "checkpoints" / timestamp
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Config paths (set by from_config, used for checkpoint saving)
        self._config_paths: dict[str, Path] = {}
        # Training log: list of per-batch metrics dicts
        self._training_log: list[dict] = []

        # --- Environment ---
        # StepCounter adds a "step_count" key to each transition, useful for
        # logging how many steps episodes last and for truncation detection.
        self.env = TransformedEnv(env, StepCounter())

        # --- Policy & Critic (shared encoder) ---
        # Actor and critic share the same Encoder weights.
        # Dims are derived from env (_mu_dim, _context_dim).
        self.policy, self.critic = make_policy_and_critic(env, device=self.device)

        # Optional policy-only warm start.  Checkpoints produced by this
        # Trainer contain ``policy.state_dict()`` but not the optimizer,
        # scheduler, or critic value head, so this is deliberately described
        # as fine-tuning rather than an exact training resume.  Load before the
        # loss/optimizer/Collector are constructed so every downstream object
        # observes the initialized weights.
        # warm start热启动，加载之前训练好的权重
        initial_policy = train_config.get("initial_policy_checkpoint")
        self.initial_policy_checkpoint: Path | None = None
        if initial_policy:
            initial_path = Path(initial_policy).expanduser().resolve()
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

        # --- GAE (Generalized Advantage Estimation) ---
        # Computes advantage = r + γV(s') - V(s) with λ-weighted multi-step
        # returns. This reduces variance of the policy gradient at the cost of
        # some bias (controlled by λ). average_gae=True normalizes advantages
        # across the batch for training stability.
        self.advantage_module = GAE(
            gamma=self.gamma,
            lmbda=self.lmbda,
            value_network=self.critic,
            average_gae=True,
        )

        # --- PPO Loss ---
        # ClipPPOLoss implements the clipped surrogate objective:
        #   L = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
        # where ratio = π_new(a|s) / π_old(a|s).
        # Also includes a value function loss and entropy bonus.
        self.loss_module = ClipPPOLoss(
            actor_network=self.policy,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coeff,
            normalize_advantage=True,
        )

        # --- Optimizer & Scheduler ---
        self.optimizer = torch.optim.Adam(self.loss_module.parameters(), lr=self.lr)
        # StepLR: LR ← LR × lr_decay_factor every lr_step_size batches.
        # With defaults (step_size=300, factor=0.8), the curve is:
        #   batch    0 - 299 : 3e-4
        #   batch  300 - 599 : 2.4e-4
        #   batch  600 - 899 : 1.92e-4
        #   batch  900-1199  : 1.54e-4
        #   batch 1500-1799  : 9.83e-5
        # Tail stays non-zero so PPO can still fine-tune late in training.
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.lr_step_size,
            gamma=self.lr_decay_factor,
        )

        # --- Data Collector ---
        # Collector runs the policy in the env synchronously, collecting
        # `frames_per_batch` transitions per iteration. It handles env resets
        # automatically when episodes end. Each call to the collector yields
        # a TensorDict batch of shape (frames_per_batch, n_robots, ...).
        self.collector = Collector(
            self.env,
            self.policy,
            frames_per_batch=self.frames_per_batch,
            total_frames=self.total_frames,
            device=self.device,
        )

        # --- Replay Buffer ---
        # Stores one batch of transitions. SamplerWithoutReplacement ensures
        # each transition is used exactly once per epoch (no duplicates within
        # an epoch, but resampled across epochs).
        self.replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(self.frames_per_batch),
            sampler=SamplerWithoutReplacement(),
            batch_size=self.sub_batch_size,
        )

    def _save_checkpoint(self, name: str, batch_idx: int):
        """Save model weights, config files, and training log to ckpt_dir."""
        # Save model
        ckpt_path = self.ckpt_dir / f"{name}.pt"
        torch.save(self.policy.state_dict(), ckpt_path)

        # Copy config files (once, on first save)
        config_dir = self.ckpt_dir / "config"
        if not config_dir.exists() and self._config_paths:
            config_dir.mkdir(parents=True, exist_ok=True)
            for fname, src in self._config_paths.items():
                if src.exists():
                    shutil.copy2(src, config_dir / fname)

        # Snapshot reward design + action bounds (once). Source-of-truth values
        # live in env.py module constants and IRSimEnv class attrs — copying
        # them here means a future reader of the checkpoint can reconstruct
        # which reward components were active without having to git-blame
        # the training timestamp back to the env.py state.
        self._write_run_note()

        # Save training log — two files:
        #   training_log.txt  : human-readable progress lines (mirrors the
        #                       console output, plain ASCII without color codes)
        #   training_log.tsv  : tab-separated columnar metrics (analysis-friendly,
        #                       loadable with pandas.read_csv(..., sep='\t'))
        if self._training_log:
            # TorchRL rounds frames_per_batch up to a whole number of batched
            # environment steps.  With 15 robots, a request for 1000 frames
            # yields 67 x 15 = 1005 agent-frames, so the collector length is
            # the authoritative number of PPO update batches.
            total_batches = len(self.collector)
            win_size = getattr(self.env.base_env, "RECENT_WINDOW", 0)

            # --- 1. Human-readable progress lines ---
            log_path = self.ckpt_dir / "training_log.txt"
            with open(log_path, "w") as f:
                for entry in self._training_log:
                    b = entry["batch"]
                    batch_ep = entry.get("batch_ep", 0)
                    win_n = entry.get("win_n", 0)
                    # Outcome label only meaningful when an episode closed in the batch.
                    outcome = entry["last_outcome"] if (batch_ep and entry.get("last_outcome")) else "—"
                    batch_rate = (f"{entry['batch_success_rate']:.0%}"
                                  if batch_ep > 0 else "—")
                    win_rate = (f"{entry['win_success_rate']:.0%}"
                                if win_n > 0 else "—")
                    f.write(
                        f"b{b+1}/{total_batches}  {outcome:>9s} "
                        f"batch: s={entry.get('batch_success', 0)} "
                        f"c={entry.get('batch_collision', 0)} "
                        f"t={entry.get('batch_timeout', 0)} "
                        f"/{batch_ep}({batch_rate}) "
                        f"win{win_size}: "
                        f"{entry.get('win_success', 0)}/"
                        f"{entry.get('win_collision', 0)}/"
                        f"{entry.get('win_timeout', 0)}/"
                        f"{win_n}({win_rate}) "
                        f"r{entry['reward_mean']:+.2f} "
                        f"obj{entry['loss_obj']:+.2f} "
                        f"crit{entry['loss_crit']:.2f} "
                        f"lr{entry['lr']:.0e}\n"
                    )

            # --- 2. TSV for analysis (kept; previously was the only format) ---
            tsv_path = self.ckpt_dir / "training_log.tsv"
            with open(tsv_path, "w") as f:
                keys = list(self._training_log[0].keys())
                f.write("\t".join(keys) + "\n")
                for entry in self._training_log:
                    cols = []
                    for k in keys:
                        v = entry[k]
                        if v is None:
                            cols.append("")
                        elif isinstance(v, float):
                            cols.append(f"{v:.6f}")
                        else:
                            cols.append(str(v))
                    f.write("\t".join(cols) + "\n")

        print(f"  >> checkpoint saved: {name}.pt")

    def _write_best_checkpoint_metadata(
        self,
        *,
        training_batch: int,
        eval_reward: float,
        eval_success_rate: float,
        eval_episodes: int,
        eval_successes: int,
    ) -> Path:
        """Record where ``ppo_best.pt`` came from without changing its format.

        Downstream evaluators expect ``ppo_best.pt`` to be a plain policy
        state_dict, so checkpoint provenance lives in a YAML sidecar instead
        of being embedded into the ``.pt`` payload.
        """
        minibatches_per_epoch = self.frames_per_batch // self.sub_batch_size
        collected_frames_per_batch = int(
            getattr(
                self.collector,
                "requested_frames_per_batch",
                self.frames_per_batch,
            )
        )
        checkpoint_path = self.ckpt_dir / "ppo_best.pt"
        checkpoint_digest = hashlib.sha256()
        with checkpoint_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checkpoint_digest.update(chunk)
        metadata = {
            "schema_version": 1,
            "checkpoint": "ppo_best.pt",
            "checkpoint_sha256": checkpoint_digest.hexdigest(),
            "batch_tagged_checkpoint": f"ppo_best_b{training_batch}.pt",
            "training_batch": training_batch,
            "total_training_batches": len(self.collector),
            "ppo_epochs_per_batch": self.num_epochs,
            "cumulative_ppo_epochs": training_batch * self.num_epochs,
            "minibatches_per_epoch": minibatches_per_epoch,
            "cumulative_optimizer_steps": (
                training_batch * self.num_epochs * minibatches_per_epoch
            ),
            "requested_frames_per_batch": self.frames_per_batch,
            "collected_frames_per_batch": collected_frames_per_batch,
            "cumulative_collected_agent_frames": (
                training_batch * collected_frames_per_batch
            ),
            "selection": {
                "criterion": (
                    "validation success rate primary; mean total reward "
                    "tiebreaker"
                ),
                "validation_success_rate": float(eval_success_rate),
                "validation_mean_total_reward": float(eval_reward),
                "validation_episodes": int(eval_episodes),
                "validation_successes": int(eval_successes),
            },
            "terminology_note": (
                "training_batch is the checkpoint-selection iteration; "
                "cumulative_ppo_epochs counts full PPO passes over collected "
                "batches. Report the batch in the paper to avoid ambiguity."
            ),
        }
        metadata_path = self.ckpt_dir / "ppo_best_metadata.yaml"
        temporary = metadata_path.with_suffix(".yaml.tmp")
        temporary.write_text(
            yaml.safe_dump(metadata, sort_keys=False),
            encoding="utf-8",
        )
        temporary.replace(metadata_path)
        return metadata_path

    def _write_run_note(self) -> None:
        """Write `<ckpt_dir>/note.md` snapshotting the policy's I/O contract.

        Captures the three pieces that live in code rather than YAML and
        therefore aren't covered by the existing `ckpt_dir/config/` snapshot:
            1. Observation layout — self_obs feature list + ν shape.
            2. Action space — per-step Δ ranges + absolute clamps.
            3. REWARD_CONFIG — which terms were enabled with what weights.

        Written ONCE on the first checkpoint save and skipped on every
        subsequent call — the I/O contract doesn't change during a training
        run, and overwriting would also nuke any human notes / eval results
        that subsequent `policy_eval*.py` calls have appended to the file.

        Without this note, reproducing a checkpoint's I/O contract after
        env.py / policy.py have been edited requires `git blame` against
        the training-start timestamp.
        """
        note_path = self.ckpt_dir / "note.md"
        if note_path.exists():
            return  # written on a previous save; do not overwrite

        enabled = [(k, v) for k, v in REWARD_CONFIG.items() if v.get("enabled")]
        disabled = [(k, v) for k, v in REWARD_CONFIG.items() if not v.get("enabled")]

        with open(note_path, "w") as f:
            f.write(f"# Training Run — `{self.ckpt_dir.name}`\n\n")
            f.write(f"- **Started:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"- **Total frames:** {self.total_frames:,}\n")
            f.write(f"- **Frames/batch:** {self.frames_per_batch}\n")
            f.write(f"- **Sub-batch / epochs:** {self.sub_batch_size} / {self.num_epochs}\n")
            f.write(f"- **PPO:** γ={self.gamma}, λ={self.lmbda}, "
                    f"clip ε={self.clip_epsilon}, ent={self.entropy_coeff}, "
                    f"lr={self.lr}, max_grad_norm={self.max_grad_norm}\n")
            f.write(f"- **Device:** `{self.device}`\n")
            f.write(f"- **Source-of-truth:** `srl_mpc/training/script/env.py` "
                    f"(REWARD_CONFIG + IRSimEnv class attrs at training start)\n\n")

            f.write(f"## Reward design — {len(enabled)} enabled\n\n")
            f.write("Per-step, per-robot reward = sum over enabled components of "
                    "`sign × weight × term`. Sparse terms (arrival/collision/timeout) "
                    "fire one-shot per robot per episode; the rest are dense.\n\n")
            f.write("| Component | Sign × Weight | Description |\n")
            f.write("|---|---:|---|\n")
            for k, v in enabled:
                sw = v["sign"] * v["weight"]
                f.write(f"| `{k}` | **{sw:+g}** | {v['desc']} |\n")
            f.write("\n")

            f.write(f"## Reward design — {len(disabled)} disabled\n\n")
            f.write("These components live in `REWARD_CONFIG` but contribute 0 to "
                    "the reward at training time. Listed here so future runs can "
                    "see the full menu of toggles available.\n\n")
            f.write("| Component | (Sign × Weight if enabled) | Description |\n")
            f.write("|---|---:|---|\n")
            for k, v in disabled:
                sw = v["sign"] * v["weight"]
                f.write(f"| `{k}` | ({sw:+g}) | {v['desc']} |\n")
            f.write("\n")

            # ---- Observation layout (read live from the env so this snapshot
            # ---- auto-tracks any future obs-design change) -------------------
            base_env = self.env.base_env
            ctx = int(base_env._context_dim)
            mu_dim = int(base_env._mu_dim)
            obs_dim = int(base_env._obs_dim)
            ego = base_env.controller.robots[0]
            K = int(ego.neighbor_num)
            T = int(ego.T)

            # The current 4-dim self_obs layout. If you change `_get_obs` in
            # env.py, update this list to match — the dim count itself is
            # checked at runtime against `_context_dim` and the writer raises
            # if they disagree, so a stale list won't silently mislabel.
            SELF_OBS_LAYOUT = [
                ("lin_vel",         "body-frame forward speed (m/s)"),
                ("ws_pos",          "MPC position-tracking weight (RL-tuned, needed for delta inference)"),
                ("wu",              "MPC control-effort weight (RL-tuned, needed for delta inference)"),
                ("safety_distance", "MPC avoidance margin (m, RL-tuned, needed for delta inference)"),
            ]
            assert len(SELF_OBS_LAYOUT) == ctx, (
                f"SELF_OBS_LAYOUT in train.py:_write_run_note is out of date — "
                f"hardcoded {len(SELF_OBS_LAYOUT)} fields but env._context_dim={ctx}. "
                f"Update the list in train.py to match env.py:_get_obs."
            )

            f.write(f"## Observation (obs_dim = {obs_dim})\n\n")
            f.write(
                f"Per robot: `[self_obs ({ctx}-dim) | ν ({mu_dim}-dim flattened)]`. "
                f"All values are RAW physical units — per-dim scale imbalance is "
                f"absorbed by `LayerNorm` inside the policy network.\n\n"
            )

            f.write(f"### `self_obs` ({ctx}-dim)\n\n")
            f.write("| Idx | Feature | Note |\n")
            f.write("|---:|---|---|\n")
            for i, (name, note) in enumerate(SELF_OBS_LAYOUT):
                f.write(f"| {i} | `{name}` | {note} |\n")
            f.write("\n")
            f.write(
                "Goal direction (cos/sin of bearing), angular velocity, "
                "distance-to-goal, the v_goal product, and the closest-neighbor "
                "scalar are deliberately *not* in `self_obs` — see "
                "`srl_mpc/training/CLAUDE.md` for the full removal rationale "
                "across earlier 10/7/6/3/5-dim layouts.\n\n"
            )

            f.write(f"### `ν` neighbor tensor ({mu_dim}-dim = 3·{K}·{T})\n\n")
            f.write(
                f"Reshapes to `(channels=3, neighbor_num={K}, T={T})`. For each "
                f"`(neighbor j, horizon-step t)`:\n\n"
            )
            f.write("- `ν[:, j, t] = (μ_x, μ_y, d)` — μ is the unit direction along "
                    "the closest-point line from j to the ego, d is the scalar "
                    "minimum distance (both produced by SRL_MPC's dual-geometric "
                    "solver in `srl_mpc/core/robot.py`).\n")
            f.write("- Sorted by closest distance first; zero-padded for inactive "
                    "neighbors when the ego sees fewer than `neighbor_num` peers.\n\n")
            f.write("`ws_theta` is **not** in the observation — it's pinned at "
                    f"`{IRSimEnv.WS_THETA_FIXED}` for all robots and would carry "
                    "zero gradient.\n\n")

            f.write("## Action space (3-dim per-step deltas)\n\n")
            f.write("Each step the policy emits `(Δws_pos, Δwu, Δsafety_distance)` "
                    "per robot; the value is added to the controller's current "
                    "parameter and then clipped to the absolute range below.\n\n")
            f.write("| Action | Per-step Δ | Absolute clamp |\n")
            f.write("|---|---|---|\n")
            f.write(f"| `Δws_pos` | [-0.5, +0.5] | "
                    f"[{IRSimEnv.WS_MIN}, {IRSimEnv.WS_MAX}] |\n")
            f.write(f"| `Δwu` | [-0.5, +0.5] | "
                    f"[{IRSimEnv.WU_MIN}, {IRSimEnv.WU_MAX}] |\n")
            f.write(f"| `Δsafety_distance` | [-0.1, +0.1] m | "
                    f"[{IRSimEnv.SD_MIN}, {IRSimEnv.SD_MAX}] m |\n\n")
            f.write(f"`ws_theta` is **fixed at {IRSimEnv.WS_THETA_FIXED}** for all "
                    f"robots and is NOT part of the action space.\n\n")
            f.write("---\n\n")
            f.write("*Append eval results below as the trained policy is run "
                    "against scenarios; existing `note.md` entries are preserved "
                    "by `policy_eval*.py`'s append-only writer.*\n")

        print(f"  >> run note saved (obs / action / reward snapshot): {note_path}")

    def _plot_training_rewards(self, n_robots: int):
        """Plot per-robot rewards and mean reward over training batches."""
        if not self._training_log:
            return

        batches = [e["batch"] for e in self._training_log]
        reward_mean = [e["reward_mean"] for e in self._training_log]

        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Top: per-robot episode rewards
        ax1 = axes[0]
        for i in range(n_robots):
            key = f"robot_{i}"
            values = [e.get(key, None) for e in self._training_log]
            # Filter out None entries
            valid = [(b, v) for b, v in zip(batches, values) if v is not None]
            if valid:
                bs, vs = zip(*valid)
                ax1.plot(bs, vs, label=f"Robot {i}", alpha=0.7)
        ax1.set_ylabel("Episode Reward")
        ax1.set_title("Per-Robot Episode Reward")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color="k", linewidth=0.5)

        # Bottom: mean reward per step
        ax2 = axes[1]
        ax2.plot(batches, reward_mean, color="black", label="Mean reward/step")
        ax2.set_xlabel("Batch")
        ax2.set_ylabel("Mean Reward / Step")
        ax2.set_title("Average Reward per Step")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color="k", linewidth=0.5)

        plt.tight_layout()
        fig_path = self.ckpt_dir / "training_rewards.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"  >> reward plot saved: {fig_path}")

    def start(self):
        """Main PPO training loop.

        For each batch from the collector:
          1. Compute GAE advantages using the critic's value estimates
          2. Flatten (timesteps × robots) into individual transitions
          3. For num_epochs: sample mini-batches → compute PPO loss → gradient step
          4. Log metrics, evaluate, and save checkpoints periodically
        """
        console = Console()
        # Use the collector's real length rather than total_frames // the
        # requested frames_per_batch. TorchRL rounds each batch up to a whole
        # number of batched-environment steps (for example, 1000 requested
        # frames become 1005 with 15 parallel robots).
        total_batches = len(self.collector)

        console.rule("[bold]PPO Training — Shared Per-Robot Policy")
        obs_dim = self.env.base_env._obs_dim
        mu_dim = self.env.base_env._mu_dim
        ctx_dim = self.env.base_env._context_dim
        n_robots = self.env.base_env.n_robots
        max_steps = self.env.base_env.max_steps
        # Under eval-style "arrive and wait" dynamics, each robot arrives at
        # most once per episode, so the theoretical max is just n_robots.
        theoretical_max_arrivals = n_robots

        console.print(f"device: {self.device} | total_batches: {total_batches} | frames_per_batch: {self.frames_per_batch}")
        console.print(f"per-robot obs: ({obs_dim},) = ctx:{ctx_dim} + mu:{mu_dim}")
        console.print(f"theoretical max arrivals/episode: {theoretical_max_arrivals} (eval-style: each robot arrives once and waits, max_steps={max_steps})")
        console.print(f"checkpoint dir: {self.ckpt_dir}")
        console.print()

        best_eval_reward = float("-inf")
        best_eval_succ = -1.0   # fraction in [0, 1]; -1 marks "no eval yet"
        best_eval_batch = None  # 1-based batch index that produced the current best.
                                # Used to suffix `ppo_best_b<N>.pt` so the filename
                                # records WHICH batch the best came from at a glance,
                                # without breaking the canonical `ppo_best.pt` that
                                # every downstream eval-script resolver looks up.

        # Per-batch episode counters — snapshot the env's cumulative totals at
        # the start of each batch and compute deltas so the log shows newest
        # performance, not since training started. Each completed episode is
        # classified by env.py into exactly one of {success, collision,
        # timeout} (see env.py:_reset). "timeout" covers both max-steps
        # timeouts and stall-triggered failures. By construction:
        #   batch_succ + batch_col + batch_tout == batch_ep
        prev_total_ep = 0
        prev_total_succ = 0
        prev_total_col = 0
        prev_total_tout = 0

        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        )

        with progress:
            task = progress.add_task("Training", total=total_batches)
            for batch_idx, tensordict_data in enumerate(self.collector):
                # --- Step 1: Compute advantages 计算优势值 ---
                with torch.no_grad():
                    self.advantage_module(tensordict_data)

                # --- Step 2: Flatten into individual transitions ---
                data_view = tensordict_data.reshape(-1)
                self.replay_buffer.extend(data_view.cpu())

                # --- Step 3: PPO updates ---
                for _ in range(self.num_epochs):
                    for _ in range(self.frames_per_batch // self.sub_batch_size):
                        subdata = self.replay_buffer.sample().to(self.device)
                        loss_vals = self.loss_module(subdata)
                        loss = (
                            loss_vals["loss_objective"]
                            + loss_vals["loss_critic"]
                            + loss_vals["loss_entropy"]
                        )
                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.loss_module.parameters(), self.max_grad_norm)
                        self.optimizer.step()

                self.scheduler.step()

                # --- Step 4: Logging ---
                reward_all = tensordict_data["next", "reward"]
                n_robots = self.env.base_env.n_robots

                reward_mean = reward_all.mean().item()

                # Per-robot batch reward: sum over all steps in the batch (used in log file only)
                reward_per_robot = reward_all.reshape(-1, n_robots, 1).sum(dim=0).squeeze(-1)  # (n_robots,)

                # Per-robot arrival/collision counts from last episode
                arrive_counts = self.env.base_env.last_episode_arrive_count or [0] * n_robots
                collide_counts = self.env.base_env.last_episode_collide_count or [0] * n_robots
                stall_counts = self.env.base_env.last_episode_stall_count or [0] * n_robots
                perm_arrived = self.env.base_env.last_episode_permanently_arrived or [False] * n_robots
                total_arrivals = sum(arrive_counts)
                total_collisions = sum(collide_counts)
                total_stalls = sum(stall_counts)
                total_perm_arrived = sum(1 for x in perm_arrived if x)

                # Eval-aligned outcome classification (matches policy_eval.py).
                # Read labels / running counts from the env (computed on each
                # episode completion in env._reset).
                total_ep = self.env.base_env._total_episodes
                total_succ = self.env.base_env._total_success
                total_col_ep = self.env.base_env._total_collision
                total_tout_ep = self.env.base_env._total_timeout
                running_success_rate = total_succ / max(total_ep, 1)

                # Per-batch delta: only episodes that *finished* during this
                # batch. With frames_per_batch < max_steps some batches finish
                # zero episodes — show "—" in that case so the rate isn't
                # misread as 0%.
                batch_ep = total_ep - prev_total_ep
                batch_succ = total_succ - prev_total_succ
                batch_col = total_col_ep - prev_total_col
                batch_tout = total_tout_ep - prev_total_tout
                prev_total_ep = total_ep
                prev_total_succ = total_succ
                prev_total_col = total_col_ep
                prev_total_tout = total_tout_ep
                if batch_ep > 0:
                    batch_rate_str = f"{batch_succ/batch_ep:.0%}"
                else:
                    batch_rate_str = "—"

                # Outcome label: only the LAST episode that closed during THIS
                # batch. Without this guard the previous batch's label stays
                # visible across many in-progress batches, misleadingly
                # implying repeat outcomes (e.g. "collision" displayed for 6
                # batches when only one collision actually occurred).
                if batch_ep > 0:
                    last_outcome = self.env.base_env.last_episode_outcome or "—"
                else:
                    last_outcome = "—"

                # Sliding-window breakdown over the last N completed episodes.
                # Smooths per-batch noise when only 1-2 episodes close per batch.
                recent = self.env.base_env._recent_outcomes
                win_n = len(recent)
                win_succ = sum(1 for o in recent if o == "success")
                win_col  = sum(1 for o in recent if o == "collision")
                win_tout = sum(1 for o in recent if o == "timeout")
                win_rate_str = f"{win_succ/win_n:.0%}" if win_n > 0 else "—"

                # Color-code outcome for quick visual scanning
                outcome_color = {
                    "success":   "green",
                    "collision": "red",
                    "timeout":   "yellow",
                }.get(last_outcome, "white")

                # Compact batch summary — shows last episode's eval-style
                # outcome label, the per-batch episode breakdown (succ + col
                # + tout must equal N, the total episodes finished in this
                # batch), and the running success rate for the batch.
                progress.console.print(
                    f"[bold]b{batch_idx+1}/{total_batches}[/] "
                    f"[{outcome_color}]{last_outcome:>9s}[/] "
                    f"[bold]batch:[/] "
                    f"[green]s={batch_succ}[/] "
                    f"[red]c={batch_col}[/] "
                    f"[yellow]t={batch_tout}[/] "
                    f"[bold green]/{batch_ep}({batch_rate_str})[/] "
                    f"[bold]win{self.env.base_env.RECENT_WINDOW}:[/] "
                    f"[green]{win_succ}[/]/"
                    f"[red]{win_col}[/]/"
                    f"[yellow]{win_tout}[/]/"
                    f"[bold green]{win_n}({win_rate_str})[/] "
                    f"r[cyan]{reward_mean:+.2f}[/] "
                    f"obj[yellow]{loss_vals['loss_objective'].item():+.2f}[/] "
                    f"crit[yellow]{loss_vals['loss_critic'].item():.2f}[/] "
                    f"lr{self.scheduler.get_last_lr()[0]:.0e}",
                    overflow="ellipsis", no_wrap=True,
                    crop=True,
                )

                # Accumulate training log — eval-aligned columns.
                # `last_outcome` is the 3-way label for the last episode in this
                # batch (success/collision/timeout). `succ_running` is the
                # cumulative success rate across every episode seen so far in
                # this training run — directly comparable to eval's success
                # rate on a held-out set (modulo training-vs-eval distribution).
                log_entry = {
                    "batch": batch_idx,
                    "reward_mean": reward_mean,
                    "last_outcome": last_outcome,
                    "done": total_perm_arrived,
                    "collisions": total_collisions,
                    "stalls": total_stalls,
                    # Per-batch breakdown: succ + col + tout == batch_ep.
                    "batch_ep": batch_ep,
                    "batch_success": batch_succ,
                    "batch_collision": batch_col,
                    "batch_timeout": batch_tout,
                    # 0.0 when batch_ep == 0; pair with `batch_ep` to distinguish
                    # "no episodes finished this batch" from "a real 0% batch".
                    "batch_success_rate": (batch_succ / batch_ep) if batch_ep > 0 else 0.0,
                    # Sliding window over last N completed episodes (smoother signal).
                    "win_n": win_n,
                    "win_success": win_succ,
                    "win_collision": win_col,
                    "win_timeout": win_tout,
                    "win_success_rate": (win_succ / win_n) if win_n > 0 else 0.0,
                    "ep_total": total_ep,
                    "ep_success": total_succ,
                    "ep_collision": total_col_ep,
                    "ep_timeout": total_tout_ep,
                    "succ_running": running_success_rate,
                    "loss_obj": loss_vals["loss_objective"].item(),
                    "loss_crit": loss_vals["loss_critic"].item(),
                    "loss_ent": loss_vals["loss_entropy"].item(),
                    "lr": self.scheduler.get_last_lr()[0],
                }
                for i in range(n_robots):
                    log_entry[f"robot_{i}"] = reward_per_robot[i].item()
                self._training_log.append(log_entry)

                # --- Step 5: Save checkpoint ---
                if (batch_idx + 1) % self.save_interval == 0:
                    self._save_checkpoint(f"ppo_batch_{batch_idx + 1}", batch_idx)

                # --- Step 6: Evaluate ---
                # `eval_interval = 0` disables eval entirely (no rollouts,
                # no `ppo_best.pt` selection). Use the periodic
                # `ppo_batch_*.pt` snapshots and run policy_eval.py
                # offline if you want post-hoc evaluation.
                if self.eval_interval > 0 and (batch_idx + 1) % self.eval_interval == 0:
                    eval_reward, eval_succ, eval_ep, eval_n_succ = self.evaluate()
                    tag = ""
                    # Selection: success rate is primary, reward is tiebreaker.
                    # Pure-reward selection lets a "stall-and-survive" policy
                    # win because avoiding the -80 collision penalty more than
                    # makes up for missing +20 arrivals — the policy then
                    # collapses wu→0.1 and sits stationary. Success-rate-first
                    # selection rewards actual arrivals.
                    is_better = (
                        eval_succ > best_eval_succ
                        or (eval_succ == best_eval_succ and eval_reward > best_eval_reward)
                    )
                    if is_better:
                        best_eval_succ = eval_succ
                        best_eval_reward = eval_reward
                        # Remove the previous `ppo_best_b<N>.pt` snapshot so only
                        # ONE batch-tagged file exists at a time (the directory
                        # otherwise grows by one .pt per new best). The canonical
                        # `ppo_best.pt` is overwritten by `_save_checkpoint`.
                        if best_eval_batch is not None:
                            old_snap = self.ckpt_dir / f"ppo_best_b{best_eval_batch}.pt"
                            if old_snap.exists():
                                old_snap.unlink()
                        best_eval_batch = batch_idx + 1   # 1-based, matches console "b{idx+1}/{total}" format
                        tag = f" [bold green](best @ batch {best_eval_batch})[/]"
                        self._save_checkpoint("ppo_best", batch_idx)
                        # Snapshot with batch-number suffix — at-a-glance "this
                        # checkpoint's best policy came from batch N" without
                        # having to grep training_log.txt.
                        torch.save(
                            self.policy.state_dict(),
                            self.ckpt_dir / f"ppo_best_b{best_eval_batch}.pt",
                        )
                        best_metadata_path = self._write_best_checkpoint_metadata(
                            training_batch=best_eval_batch,
                            eval_reward=best_eval_reward,
                            eval_success_rate=best_eval_succ,
                            eval_episodes=eval_ep,
                            eval_successes=eval_n_succ,
                        )
                        cumulative_epochs = best_eval_batch * self.num_epochs
                        tag = (
                            f" [bold green](best @ batch {best_eval_batch}; "
                            f"PPO epoch {cumulative_epochs})[/]"
                        )
                        progress.console.print(
                            f"  >> best metadata: {best_metadata_path.name}"
                        )
                    progress.console.print(
                        f"  >> eval succ: {eval_succ:.0%} ({eval_n_succ}/{eval_ep})  "
                        f"reward: {eval_reward:+.3f}{tag}"
                    )

                progress.advance(task)

        self.collector.shutdown()
        self.env.close()

        # Final save: model + configs + full training log
        self._save_checkpoint("ppo_final", batch_idx)

        console.print()
        console.rule("[bold green]Training Complete")
        best_batch_str = f", from batch {best_eval_batch}" if best_eval_batch is not None else ""
        console.print(
            f"Best eval — success: {best_eval_succ:.0%}, "
            f"reward: {best_eval_reward:+.3f}{best_batch_str}"
        )
        console.print(f"Checkpoints saved to: {self.ckpt_dir}")

        # Plot per-robot rewards
        self._plot_training_rewards(n_robots)

    def evaluate(self, n_episodes: int = 10) -> tuple[float, float, int, int]:
        """Run deterministic rollouts to measure policy quality.

        Uses ExplorationType.DETERMINISTIC so ProbabilisticActor returns the
        mode of the TanhNormal (most likely action) instead of sampling.

        Returns:
            (mean_reward, success_rate, n_eval_ep, n_eval_succ).
            success_rate uses the same eval-aligned classification as
            policy_eval.py (success = all_arrived AND no stall-timeouts AND
            no collisions). Bumped from 3 → 10 episodes to cut variance —
            with too few episodes "stall-and-survive" policies can win on
            reward (no -80 collision) over policies that actually arrive.
        """
        n_robots = self.env.base_env.n_robots
        all_per_robot = []  # list of (n_robots,) tensors
        total_rewards = []

        # Snapshot running episode counters BEFORE eval. The env updates
        # _total_episodes / _total_success in its own _reset(), so we read
        # the deltas after rollout to compute eval-only success rate without
        # contaminating training stats with eval outcomes (the env state is
        # shared, so we accept the small bookkeeping spillover).
        pre_total_ep = self.env.base_env._total_episodes
        pre_total_succ = self.env.base_env._total_success

        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            for _ in range(n_episodes):
                td = self.env.rollout(
                    max_steps=self.eval_rollout_steps,
                    policy=self.policy,
                )
                reward = td["next", "reward"]
                reward = reward.reshape(-1, n_robots, 1)  # (steps, n_robots, 1)
                per_robot = reward.sum(dim=0).squeeze(-1)  # (n_robots,) episode total
                all_per_robot.append(per_robot)
                total_rewards.append(reward.sum().item())

        n_eval_ep = self.env.base_env._total_episodes - pre_total_ep
        n_eval_succ = self.env.base_env._total_success - pre_total_succ
        succ_rate = (n_eval_succ / n_eval_ep) if n_eval_ep > 0 else 0.0

        # Average per-robot rewards across episodes
        avg_per_robot = torch.stack(all_per_robot).mean(dim=0)  # (n_robots,)

        header = "  " + " | ".join(f"{'Robot '+str(i):>10s}" for i in range(n_robots))
        values = "  " + " | ".join(f"{avg_per_robot[i].item():+10.2f}" for i in range(n_robots))
        print(f"  eval per-robot reward (avg over {n_episodes} rollouts, "
              f"finished episodes={n_eval_ep}, success={n_eval_succ}/{n_eval_ep} "
              f"= {succ_rate:.0%}):")
        print(f"  {'─' * (13 * n_robots)}")
        print(header)
        print(f"  {'─' * (13 * n_robots)}")
        print(values)
        print(f"  {'─' * (13 * n_robots)}")

        return sum(total_rewards) / len(total_rewards), succ_rate, n_eval_ep, n_eval_succ

    @classmethod
    def from_config(
        cls,
        env_yaml: str | Path,
        controller_yaml: str | Path,
        train_yaml: str | Path,
    ) -> "Trainer":
        """Create a Trainer from YAML config files.

        Args:
            env_yaml: Path to IR-SIM environment config.
            controller_yaml: Path to SRL_MPC controller config.
            train_yaml: Path to training hyperparameters config.
              device and ckpt_dir are read from train_yaml.
        """
        with open(train_yaml, "r") as f:
            train_config = yaml.safe_load(f) or {}

        env = IRSimEnv(str(env_yaml), str(controller_yaml), str(train_yaml))

        trainer = cls(env, train_config)
        trainer._config_paths = {
            "env.yaml": Path(env_yaml),
            "controller.yaml": Path(controller_yaml),
            "train.yaml": Path(train_yaml),
        }
        return trainer
