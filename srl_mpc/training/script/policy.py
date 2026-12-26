"""Actor-Critic policy for adaptive SRL_MPC parameter tuning.

Shared per-robot policy that outputs 5 actions via a clamped Gaussian:
  Δws_pos, Δwu      ∈ [-2, 2]    — accumulate, clip to [0.01, 1.0] / [0.1, 10.0]
  Δsafety_distance  ∈ [-0.1, 0.1] — accumulate, clip to [0.2, 1.0]
ws_theta stays fixed at 0.01 (not in action space).

All network dimensions are derived from the IRSimEnv instance — no hardcoded
robot counts or observation sizes.

Usage:
    from srl_mpc.training.script.policy import make_policy_and_critic

    env = IRSimEnv(env_yaml, controller_yaml, train_yaml)
    policy, critic = make_policy_and_critic(env, device=device)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator


class ACPolicy(nn.Module):
    """Actor-Critic policy with shared encoder for adaptive SRL_MPC parameter tuning."""

    def __init__(self, env):
        super().__init__()
        self.actor, self.critic = make_policy_and_critic(env)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

# neighbor observation -- CNN
class MuCNN2DEncoder(nn.Module):
    """2D CNN over mu: (..., neighbor_num, T, 3) -> (..., feat_dim).

    Treats mu as a 2D image: spatial dims = (neighbor_num, T), channels = 3 (μ_x, μ_y, distance).
    Conv2d captures patterns across both neighbors and timesteps.

    Step 4 (NavRL-style): two stacked Conv2d layers (3→8, 8→16) with kernel
    3×3 pad 1. Two layers give a 5×5 receptive field so each output cell
    before the pool can see every (neighbor × horizon) cell of the 5×5
    input — captures "neighbor closing over time" AND "multi-neighbor
    convergence" jointly, where the single-layer version could only see
    one or the other. 2nd layer uses ELU (NavRL CNN stack uses ELU).
    """

    def __init__(self, neighbor_num: int, T: int, feat_dim: int = 32):
        super().__init__()
        self.neighbor_num = neighbor_num
        self.T = T
        # Capacity tier "wide": conv channels 3 → 16 → 32 (was 3 → 8 → 16).
        # Doubled both layers' channel widths to give the mu encoder more
        # patterns per cell — captures fine-grained "neighbor closing over
        # time" patterns the previous tier could miss. Two 3×3 layers
        # preserved for the full 5×5 receptive field.
        # MaxPool (not Avg) keeps the strongest collision signal per channel.
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.AdaptiveMaxPool2d(1),
        )
        # proj input widened to 32 to match the new conv output.
        self.proj = nn.Sequential(
            nn.Linear(32, feat_dim),
            nn.LayerNorm(feat_dim),
        )

    def forward(self, mu):
        # mu: (..., 3 * neighbor_num * T)
        leading = mu.shape[:-1]
        x = mu.reshape(-1, 3, self.neighbor_num, self.T)  # (B, 3, N, T)
        x = self.conv(x).reshape(x.shape[0], -1)          # (B, 16)
        x = self.proj(x)                                   # (B, feat_dim)
        return x.reshape(*leading, -1)                     # (..., feat_dim)


class Encoder(nn.Module):
    """Shared encoder: obs (..., obs_dim) -> fused features (..., fused_dim).

    Splits observation into [self_obs, mu], encodes mu via 2D CNN,
    and concatenates raw self_obs with mu features.
    """

    def __init__(self, mu_dim: int, context_dim: int, mu_feat_dim: int = 32,
                 neighbor_num: int = None, T: int = None):
        super().__init__()
        # total_neighbor_observation dimension
        self.mu_dim = mu_dim
        # self observation dimension
        self.context_dim = context_dim
        self.fused_dim = context_dim + mu_feat_dim

        # Infer neighbor_num and T from mu_dim if not provided
        # mu_dim = 3 * neighbor_num * T (direction x,y + distance)
        self.neighbor_num = neighbor_num
        self.T = T

        self.mu_encoder = MuCNN2DEncoder(neighbor_num, T, mu_feat_dim)

    def forward(self, obs):
        # Observation layout: [self_obs(context_dim), mu(mu_dim)]
        # Obs: [self_obs(context_dim), neighbor_obs(mu_dim)]4维自观测+邻居观测，现在拆出来
        # self observation
        self_obs = obs[..., :self.context_dim]
        # neighbor observation
        mu_raw = obs[..., self.context_dim:]
        # CNN deal with neighbor observation
        mu_feat = self.mu_encoder(mu_raw)

        # 把CNN提取到的特征与self observation融合成1xmu_feat向量，后续分别输入到ActorNetmCriticNet
        return torch.cat([self_obs, mu_feat], dim=-1)


class ActorNet(nn.Module):
    """Per-robot policy: (..., obs_dim) -> (loc, scale) for Gaussian.

    Uses a shared encoder to produce fused features, then outputs
    mean and std for a Gaussian distribution over (ws, wu).

    Head block follows NavRL's `make_mlp` pattern: LeakyReLU + LayerNorm
    after the hidden Linear. LayerNorm stabilizes the pre-activation
    distribution so the output-head sees a well-conditioned feature
    vector regardless of raw-obs scale variations (dist ~10 m vs ws_pos ~1).
    """

    def __init__(self, encoder: Encoder, act_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.fused_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, act_dim * 2),  # 三个均值和三标准差loc + scale
        )
        self.act_dim = act_dim

    def forward(self, obs):
        fused = self.encoder(obs)
        out = self.head(fused)

        loc, log_scale = out.chunk(2, dim=-1)
        # Clamp log_scale tighter than the textbook [-5, 2] to prevent
        # tanh-saturation mode collapse: at log_scale=2, scale=e²≈7.4, which
        # makes most samples land at ±1 (the action bounds) regardless of loc,
        # so the policy degenerates to "always output extremes". Capping at
        # log_scale=0 (scale ≤ 1) keeps the distribution narrow enough that
        # extreme samples are rare unless `loc` itself drifts to a bound.
        scale = log_scale.clamp(-5, 0).exp()
        return loc, scale


class CriticNet(nn.Module):
    """Per-robot value function: (..., obs_dim) -> (..., 1).

    Uses the same shared encoder as the actor. Same LeakyReLU + LayerNorm
    block as ActorNet — see its docstring for rationale.
    """

    def __init__(self, encoder: Encoder, hidden_dim: int = 64):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(encoder.fused_dim, hidden_dim),
            nn.LeakyReLU(0.01),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs):
        fused = self.encoder(obs)
        return self.head(fused)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------
def make_policy_and_critic(env, device=None):
    """Build actor (ProbabilisticActor) and critic (ValueOperator) with a shared encoder.

    Args:
        env: IRSimEnv with _mu_dim, _context_dim, _obs_dim attributes.
        device: torch device (defaults to env.device).

    Returns:
        (policy, critic) tuple sharing the same Encoder weights.
    """
    if device is None:
        device = env.device

    obs_dim = env._obs_dim
    mu_dim = env._mu_dim
    context_dim = env._context_dim

    # Derive neighbor_num and T from mu_dim and env attributes
    if hasattr(env, 'controller'):
        _r = env.controller.robots[0]
        neighbor_num = _r.neighbor_num
        T = _r.T
    elif hasattr(env, 'neighbor_num'):
        neighbor_num = env.neighbor_num
        T = env.T
    else:
        # Fallback: assume mu_dim = 2 * neighbor_num * T, try common defaults
        # This handles lightweight _EnvSpec objects from policy_eval
        T = getattr(env, 'T', 5)
        neighbor_num = mu_dim // (3 * T)

    encoder = Encoder(mu_dim, context_dim, neighbor_num=neighbor_num, T=T)

    # --- Actor ---
    # 3 actions: Δws_pos, Δwu, Δsafety_distance. ws_theta stays fixed at
    # WS_THETA_FIXED=0.01 (not in action space). dx/dy detour was removed.
    act_dim = 3
    actor_net = ActorNet(encoder, act_dim=act_dim)
    # init actor_network's weights
    with torch.no_grad():
        actor_net(torch.randn(1, obs_dim))

    # 组装PPO的ACTOR模块
    actor_module = TensorDictModule(
        actor_net,
        # ppo datas structure is dict, now indict the input keys is observation
        in_keys=["observation"],
        # output's keys
        out_keys=["loc", "scale"],
    )

    # action's bound
    act_low = env.action_spec.space.low[0]   # (act_dim,)
    act_high = env.action_spec.space.high[0]  # (act_dim,)

    # 获取policy实例，可以与环境交互的智能体
    policy = ProbabilisticActor(
        module=actor_module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,  # 高斯分布
        distribution_kwargs={"low": act_low, "high": act_high},
        return_log_prob=True,
    ).to(device)

    # --- Critic (shares encoder with actor) ---
    critic_net = CriticNet(encoder)
    with torch.no_grad():
        critic_net(torch.randn(1, obs_dim))

    critic = ValueOperator(
        module=critic_net,
        in_keys=["observation"],
    ).to(device)

    return policy, critic
