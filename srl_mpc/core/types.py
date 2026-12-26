"""
Type definitions and configuration dataclasses for SRL_MPC.

This module provides:
- Type aliases for common array types (State, Action, Trajectory)
- Configuration dataclasses for solver, adjustment, and path settings
- Type hints compatible with numpy arrays and torch tensors

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han <hanrh@connect.hku.hk>
"""

from dataclasses import dataclass, field
from typing import Literal, Union, List, Tuple, Optional, TypeAlias
import numpy as np
import torch

# =============================================================================
# Type Aliases
# =============================================================================

# Single robot state [x, y, theta]
State: TypeAlias = np.ndarray  # Shape: (3,)

# Single robot action [v, omega] for diff drive, [v, steering] for acker
Action: TypeAlias = np.ndarray  # Shape: (2,)

# State trajectory over receding horizon
StateTrajectory: TypeAlias = np.ndarray  # Shape: (3, T+1)

# Action trajectory over receding horizon
ActionTrajectory: TypeAlias = np.ndarray  # Shape: (2, T)

# Tensor versions for differentiable optimization
StateTensor: TypeAlias = torch.Tensor  # Shape: (3, T+1)
ActionTensor: TypeAlias = torch.Tensor  # Shape: (2, T)

# Shape types for robots
ShapeType: TypeAlias = Literal['circle', 'rectangle', 'polygon']

# Kinematics types
KinematicsType: TypeAlias = Literal['diff', 'acker', 'omni']

# Distance solver methods
DistanceMethod: TypeAlias = Literal['opt', 'shapely']

# Cone types for support function computation
ConeType: TypeAlias = Literal['norm2', 'Rpositive']


# =============================================================================
# Configuration Dataclasses
# =============================================================================

@dataclass
class SolverConfig:
    """Configuration for the MPC solver.

    Attributes:
        distribute: Whether to use distributed solving (per-robot) vs centralized
        iter_num: Number of MPC iterations per timestep
        extero_solver_method: Method for computing inter-robot distances ('opt' or 'shapely')
        poly_solver_method: Method for polygon distance computation
        use_layer: Whether to use CvxpyLayer for differentiable optimization
        solver_method: CVXPY solver backend (e.g., 'SCS', 'ECOS', 'OSQP')
    """
    distribute: bool = False
    iter_num: int = 2
    extero_solver_method: DistanceMethod = 'shapely'
    poly_solver_method: DistanceMethod = 'shapely'
    use_layer: bool = True
    solver_method: str = 'SCS'

    @classmethod
    def from_dict(cls, d: dict) -> 'SolverConfig':
        """Create config from dictionary (for YAML loading)."""
        return cls(
            distribute=d.get('distribute', False),
            iter_num=d.get('iter_num', 2),
            extero_solver_method=d.get('extero_solver_method', 'shapely'),
            poly_solver_method=d.get('poly_solver_method', 'shapely'),
            use_layer=d.get('use_layer', True),
            solver_method=d.get('solver_method', 'SCS'),
        )


@dataclass
class AdjustConfig:
    """Configuration for MPC cost function weights and constraints.

    These parameters can be learned via RL for adaptive behavior.

    Attributes:
        ro_obs: Collision avoidance penalty weight (higher = more conservative)
        ws: State tracking weight (range: 0-2)
        wu: Control input weight (smoothness) (range: 0-2)
        safety_distance: Minimum separation distance between robots
        desired_speed: Reference speed for trajectory tracking
        speed_bound: [linear_vel_max, angular_vel_max]
        acce_bound: [linear_acce_max, angular_acce_max]
        neighbor_num: Number of neighbors to consider in distributed mode
    """
    ro_obs: float = 400.0
    ws: float = 1.0
    wu: float = 0.2
    safety_distance: float = 0.4
    desired_speed: float = 1.0
    speed_bound: List[float] = field(default_factory=lambda: [2.0, 3.14])
    acce_bound: List[float] = field(default_factory=lambda: [2.0, 1.0])
    neighbor_num: int = 4

    def __post_init__(self):
        """Validate and clamp ws and wu to the 0-2 range."""
        self.ws = max(0.0, min(2.0, self.ws))
        self.wu = max(0.0, min(2.0, self.wu))

    @classmethod
    def from_dict(cls, d: dict) -> 'AdjustConfig':
        """Create config from dictionary (for YAML loading)."""
        ws = max(0.0, min(2.0, d.get('ws', 1.0)))
        wu = max(0.0, min(2.0, d.get('wu', 0.2)))
        return cls(
            ro_obs=d.get('ro_obs', 400.0),
            ws=ws,
            wu=wu,
            safety_distance=d.get('safety_distance', 0.4),
            desired_speed=d.get('desired_speed', 1.0),
            speed_bound=d.get('speed_bound', [2.0, 3.14]),
            acce_bound=d.get('acce_bound', [2.0, 1.0]),
            neighbor_num=d.get('neighbor_num', 4),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for parameter updates."""
        return {
            'ro_obs': self.ro_obs,
            'ws': self.ws,
            'wu': self.wu,
            'safety_distance': self.safety_distance,
            'desired_speed': self.desired_speed,
            'speed_bound': self.speed_bound,
            'acce_bound': self.acce_bound,
            'neighbor_num': self.neighbor_num,
        }


@dataclass
class IPathConfig:
    """Configuration for initial/reference path generation.

    Attributes:
        curve_style: Path interpolation method ('line', 'dubins', 'reeds_shepp')
        arrive_threshold: Distance threshold for goal arrival detection
        update_ipath: Whether to dynamically recompute paths
        loop: Whether to loop back to start after reaching goal
    """
    curve_style: Literal['line', 'dubins', 'reeds_shepp'] = 'line'
    arrive_threshold: float = 0.1
    update_ipath: bool = False
    loop: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> 'IPathConfig':
        """Create config from dictionary (for YAML loading)."""
        return cls(
            curve_style=d.get('curve_style', 'line'),
            arrive_threshold=d.get('arrive_threshold', 0.1),
            update_ipath=d.get('update_ipath', False),
            loop=d.get('loop', False),
        )


@dataclass
class CBFConfig:
    """Configuration for Control Barrier Function constraints.

    CBF ensures safety by enforcing: h(x_{k+1}) >= (1-gamma) * h(x_k)
    where h(x) is the barrier function (distance - safety_margin).

    Attributes:
        gamma: CBF decay rate in (0, 1]. Lower = more conservative.
        alpha_class_k: Class-K function parameter for CBF
        safety_margin: Additional safety buffer beyond robot geometries
        use_soft_constraint: If True, use penalty instead of hard constraint
        soft_weight: Weight for soft constraint penalty
    """
    gamma: float = 0.5
    alpha_class_k: float = 1.0
    safety_margin: float = 0.4
    use_soft_constraint: bool = False
    soft_weight: float = 10.0

    @classmethod
    def from_dict(cls, d: dict) -> 'CBFConfig':
        """Create config from dictionary."""
        return cls(
            gamma=d.get('gamma', 0.5),
            alpha_class_k=d.get('alpha_class_k', 1.0),
            safety_margin=d.get('safety_margin', 0.4),
            use_soft_constraint=d.get('use_soft_constraint', False),
            soft_weight=d.get('soft_weight', 10.0),
        )


# =============================================================================
# Result Types
# =============================================================================

@dataclass
class DistanceResult:
    """Result from distance computation between two robots.

    Attributes:
        mu: Separation direction vector (2, T)
        sigma_k1: Support value for first robot (T,)
        sigma_k2: Support value for second robot (T,)
        distance: Signed distance (positive = separated) (T,)
    """
    mu: np.ndarray
    sigma_k1: np.ndarray
    sigma_k2: np.ndarray
    distance: Optional[np.ndarray] = None


@dataclass
class MPCResult:
    """Result from MPC solve step.

    Attributes:
        states: Predicted state trajectories for all robots
        actions: Planned action trajectories for all robots
        arrive: Arrival status for each robot
        solve_time: Time taken for optimization (seconds)
    """
    states: List[StateTrajectory]
    actions: List[ActionTrajectory]
    arrive: List[bool]
    solve_time: Optional[float] = None
