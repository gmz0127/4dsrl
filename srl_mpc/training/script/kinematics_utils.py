"""Shared kinematics helpers for mixed diff-drive/omni evaluations."""

import math

import numpy as np

from srl_mpc.training.script.benchmark_protocol import BENCHMARK_GOAL_THRESHOLD


def is_omni(obj) -> bool:
    return getattr(obj, "kinematics", None) == "omni"


def world_to_omni_action(obj, vx: float, vy: float) -> np.ndarray:
    """Convert world-frame velocity to IR-SIM's omni body-frame action."""
    theta = float(np.asarray(obj.state).reshape(-1)[2])
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    forward = cos_theta * vx + sin_theta * vy
    lateral = -sin_theta * vx + cos_theta * vy

    vel_min = np.asarray(obj.vel_min).reshape(-1)
    vel_max = np.asarray(obj.vel_max).reshape(-1)
    return np.array(
        [
            [float(np.clip(forward, vel_min[0], vel_max[0]))],
            [float(np.clip(lateral, vel_min[1], vel_max[1]))],
        ]
    )


def project_holonomic_to_diff(
    target_vx: float,
    target_vy: float,
    theta: float,
    v_max: float,
    omega_max: float,
) -> np.ndarray:
    """Apply the benchmark's shared holonomic-to-unicycle projection."""
    speed = math.hypot(target_vx, target_vy)
    if speed < 1e-6:
        return np.zeros((2, 1))

    target_heading = math.atan2(target_vy, target_vx)
    delta = math.atan2(
        math.sin(target_heading - theta),
        math.cos(target_heading - theta),
    )
    v_lin = float(np.clip(speed * max(0.0, math.cos(delta)), 0.0, v_max))
    omega = float(np.clip(3.0 * delta, -omega_max, omega_max))
    return np.array([[v_lin], [omega]])


def has_arrived(obj, threshold: float | None = None) -> bool:
    """Use one simulator-compatible arrival predicate for every method."""
    limit = BENCHMARK_GOAL_THRESHOLD if threshold is None else float(threshold)
    if hasattr(obj, "check_arrive"):
        return bool(obj.check_arrive(obj.goal, threshold=limit))
    state = np.asarray(obj.state, dtype=float).reshape(-1)
    goal = np.asarray(obj.goal, dtype=float).reshape(-1)
    return float(np.linalg.norm(state[:2] - goal[:2])) < limit


def align_mpc_arrival_thresholds(
    controller,
    objects,
    threshold: float = BENCHMARK_GOAL_THRESHOLD,
) -> None:
    """Make SRL_MPC's internal stop rule match the shared evaluator predicate."""
    for robot, _ in zip(controller.robots, objects):
        robot.ipath.arrive_threshold = float(threshold)


def action_speed(obj, action: np.ndarray) -> float:
    """Return translational speed for either native action convention."""
    flat = np.asarray(action).reshape(-1)
    if is_omni(obj):
        return float(np.linalg.norm(flat[:2]))
    return float(abs(flat[0]))


def action_velocity_xy(obj, action: np.ndarray) -> np.ndarray:
    """Convert an object's action to world-frame translational velocity."""
    flat = np.asarray(action).reshape(-1)
    theta = float(np.asarray(obj.state).reshape(-1)[2])
    if is_omni(obj):
        forward, lateral = float(flat[0]), float(flat[1])
        return np.array(
            [
                math.cos(theta) * forward - math.sin(theta) * lateral,
                math.sin(theta) * forward + math.cos(theta) * lateral,
            ]
        )
    return np.array([flat[0] * math.cos(theta), flat[0] * math.sin(theta)])


def current_velocity_xy(obj) -> np.ndarray:
    """Read IR-SIM's current velocity in world coordinates."""
    velocity_xy = getattr(obj, "velocity_xy", None)
    if velocity_xy is not None:
        return np.asarray(velocity_xy, dtype=float).reshape(-1)[:2]
    velocity = getattr(obj, "velocity", None)
    if velocity is not None:
        return action_velocity_xy(obj, velocity)
    return np.zeros(2)
