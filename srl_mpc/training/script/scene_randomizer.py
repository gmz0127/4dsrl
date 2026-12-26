"""Deterministic structured-layout randomization for benchmark scenarios."""

from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def _set_pose_and_goal(obj, state: np.ndarray, goal: np.ndarray) -> None:
    obj.set_state(state.tolist())
    obj.set_goal(goal.tolist())
    obj.set_velocity(np.zeros((obj.vel_dim, 1)))


def _opposite_heading(state_xy: np.ndarray, goal_xy: np.ndarray) -> float:
    delta = goal_xy - state_xy
    return float(np.arctan2(delta[1], delta[0]))


def _exchange_layout(env, rng: np.random.Generator, cfg: dict) -> None:
    """Assign each random start to a distant peer start as its goal."""
    robots = list(env.robot_list)
    positions = np.vstack(
        [np.asarray(robot.state, dtype=float).reshape(-1)[:2] for robot in robots]
    )
    order = rng.permutation(len(robots))
    shuffled = positions[order]
    distances = np.linalg.norm(shuffled[:, None, :] - shuffled[None, :, :], axis=2)

    # Binary-search the largest distance threshold admitting a perfect
    # bipartite matching. This maximizes the shortest start-goal distance.
    thresholds = np.unique(distances[distances > 0])
    low, high = 0, len(thresholds) - 1
    assignment = None
    while low <= high:
        middle = (low + high) // 2
        candidate = maximum_bipartite_matching(
            csr_matrix(distances >= thresholds[middle]),
            perm_type="column",
        )
        if np.all(candidate >= 0):
            assignment = candidate
            low = middle + 1
        else:
            high = middle - 1
    if assignment is None:
        raise RuntimeError("Unable to assign nontrivial exchange goals")

    for source_index, target_index in enumerate(assignment):
        robot_idx = order[source_index]
        robot = robots[robot_idx]
        state = np.asarray(robot.state, dtype=float).reshape(-1)[:3]
        goal_xy = shuffled[target_index]
        _set_pose_and_goal(
            robot,
            state,
            np.array([*goal_xy, state[2]]),
        )


def _cross_layout(env, rng: np.random.Generator, cfg: dict) -> None:
    robots = list(env.robot_list)
    lane_low, lane_high = cfg.get("lane_range", [2.0, 8.0])
    boundary = float(cfg.get("boundary", 0.8))
    opposite = float(cfg.get("opposite_boundary", 9.2))
    jitter = float(cfg.get("jitter", 0.12))

    direction_groups = [[i for i in range(len(robots)) if i % 4 == d] for d in range(4)]
    for direction, indices in enumerate(direction_groups):
        lanes = np.linspace(lane_low, lane_high, len(indices))
        lanes += rng.uniform(-jitter, jitter, size=len(indices))
        for lane, robot_idx in zip(lanes, indices):
            if direction == 0:
                start_xy, goal_xy = np.array([boundary, lane]), np.array([opposite, lane])
            elif direction == 1:
                start_xy, goal_xy = np.array([opposite, lane]), np.array([boundary, lane])
            elif direction == 2:
                start_xy, goal_xy = np.array([lane, boundary]), np.array([lane, opposite])
            else:
                start_xy, goal_xy = np.array([lane, opposite]), np.array([lane, boundary])
            heading = _opposite_heading(start_xy, goal_xy)
            _set_pose_and_goal(
                robots[robot_idx],
                np.array([*start_xy, heading]),
                np.array([*goal_xy, heading]),
            )


def _circular_layout(env, rng: np.random.Generator, cfg: dict) -> None:
    robots = list(env.robot_list)
    center = np.asarray(cfg.get("center", [5.0, 5.0]), dtype=float)
    radius = float(cfg.get("radius", 4.1))
    radius_jitter = float(cfg.get("radius_jitter", 0.15))
    angle_offset = rng.uniform(0.0, 2.0 * np.pi)

    for i, robot in enumerate(robots):
        angle = angle_offset + 2.0 * np.pi * i / len(robots)
        local_radius = radius + rng.uniform(-radius_jitter, radius_jitter)
        start_xy = center + local_radius * np.array([np.cos(angle), np.sin(angle)])
        goal_xy = center - local_radius * np.array([np.cos(angle), np.sin(angle)])
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            robot,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )


def _traffic_layout(env, rng: np.random.Generator, cfg: dict) -> None:
    diff_robots = [robot for robot in env.robot_list if robot.kinematics == "diff"]
    omni_robots = [robot for robot in env.robot_list if robot.kinematics == "omni"]
    boundary = float(cfg.get("boundary", 0.8))
    opposite = float(cfg.get("opposite_boundary", 9.2))
    jitter = float(cfg.get("jitter", 0.12))
    lane_low, lane_high = cfg.get("lane_range", [1.2, 8.8])

    diff_lanes = np.linspace(lane_low, lane_high, len(diff_robots))
    diff_lanes += rng.uniform(-jitter, jitter, size=len(diff_robots))
    for lane, robot in zip(diff_lanes, diff_robots):
        start_xy = np.array([boundary, lane])
        goal_xy = np.array([opposite, lane])
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            robot,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )

    omni_lanes = np.linspace(2.5, 7.5, len(omni_robots))
    omni_lanes += rng.uniform(-jitter, jitter, size=len(omni_robots))
    for lane, robot in zip(omni_lanes, omni_robots):
        start_xy = np.array([lane, boundary])
        goal_xy = np.array([lane, opposite])
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            robot,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )


def _sample_separated_positions(
    count: int,
    rng: np.random.Generator,
    low: float | np.ndarray,
    high: float | np.ndarray,
    min_separation: float,
    max_attempts: int,
) -> np.ndarray:
    positions: list[np.ndarray] = []
    for _ in range(max_attempts):
        candidate = rng.uniform(low, high, size=2)
        if all(
            np.linalg.norm(candidate - existing) >= min_separation
            for existing in positions
        ):
            positions.append(candidate)
            if len(positions) == count:
                return np.vstack(positions)
    raise RuntimeError(
        f"Unable to sample {count} positions with minimum separation "
        f"{min_separation} m"
    )


def _random_exchange_layout(env, rng: np.random.Generator, cfg: dict) -> None:
    """Sample random starts and assign distant starts as collision-free goals."""
    robots = list(env.robot_list)
    boundary = float(cfg.get("boundary", 0.8))
    opposite = float(cfg.get("opposite_boundary", 9.2))
    min_separation = float(cfg.get("min_separation", 0.9))
    min_route_distance = float(cfg.get("min_route_distance", 3.0))
    max_attempts = int(cfg.get("max_attempts", 10000))
    layout_attempts = int(cfg.get("layout_attempts", 100))

    for _ in range(layout_attempts):
        positions = _sample_separated_positions(
            len(robots),
            rng,
            boundary,
            opposite,
            min_separation,
            max_attempts,
        )
        distances = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :],
            axis=2,
        )

        # Random row/column order avoids a fixed kinematics-to-goal pattern.
        row_order = rng.permutation(len(robots))
        column_order = rng.permutation(len(robots))
        candidate = maximum_bipartite_matching(
            csr_matrix(
                distances[np.ix_(row_order, column_order)]
                >= min_route_distance
            ),
            perm_type="column",
        )
        if np.all(candidate >= 0):
            assignment = np.empty(len(robots), dtype=int)
            assignment[row_order] = column_order[candidate]
            break
    else:
        raise RuntimeError(
            "Unable to sample a random mixed-dynamics layout with a valid "
            "distant-goal assignment"
        )

    for robot_index, robot in enumerate(robots):
        start_xy = positions[robot_index]
        goal_xy = positions[assignment[robot_index]]
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            robot,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )


def _random_through_traffic_layout(
    env,
    rng: np.random.Generator,
    cfg: dict,
) -> None:
    """Randomize left-to-right robots and central wandering obstacles."""
    robots = list(env.robot_list)
    obstacles = [
        obstacle
        for obstacle in getattr(env, "obstacle_list", [])
        if getattr(obstacle, "kinematics", None)
    ]
    y_low, y_high = cfg.get("y_range", [0.8, 9.2])
    start_x_low, start_x_high = cfg.get("robot_start_x_range", [0.8, 2.0])
    goal_x_low, goal_x_high = cfg.get("robot_goal_x_range", [8.0, 9.2])
    obstacle_x_low, obstacle_x_high = cfg.get(
        "obstacle_x_range",
        [3.0, 7.0],
    )
    min_separation = float(cfg.get("min_separation", 0.9))
    max_attempts = int(cfg.get("max_attempts", 10000))

    robot_starts = _sample_separated_positions(
        len(robots),
        rng,
        np.array([start_x_low, y_low]),
        np.array([start_x_high, y_high]),
        min_separation,
        max_attempts,
    )
    robot_goals = _sample_separated_positions(
        len(robots),
        rng,
        np.array([goal_x_low, y_low]),
        np.array([goal_x_high, y_high]),
        min_separation,
        max_attempts,
    )
    robot_goals = robot_goals[rng.permutation(len(robots))]

    obstacle_starts = _sample_separated_positions(
        len(obstacles),
        rng,
        np.array([obstacle_x_low, y_low]),
        np.array([obstacle_x_high, y_high]),
        min_separation,
        max_attempts,
    )
    obstacle_goals = _sample_separated_positions(
        len(obstacles),
        rng,
        np.array([obstacle_x_low, y_low]),
        np.array([obstacle_x_high, y_high]),
        min_separation,
        max_attempts,
    )

    for robot, start_xy, goal_xy in zip(robots, robot_starts, robot_goals):
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            robot,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )

    for obstacle, start_xy, goal_xy in zip(
        obstacles,
        obstacle_starts,
        obstacle_goals,
    ):
        heading = _opposite_heading(start_xy, goal_xy)
        _set_pose_and_goal(
            obstacle,
            np.array([*start_xy, heading]),
            np.array([*goal_xy, heading]),
        )


_LAYOUTS = {
    "exchange": _exchange_layout,
    "cross": _cross_layout,
    "circular": _circular_layout,
    "traffic": _traffic_layout,
    "random_exchange": _random_exchange_layout,
    "random_through_traffic": _random_through_traffic_layout,
}


def _reroll_colliding_random_starts(env, max_attempts: int = 100) -> None:
    """Reject rare random layouts whose extended footprints already overlap."""
    for _ in range(max_attempts):
        env.refresh()
        if not any(bool(getattr(robot, "collision", False)) for robot in env.robot_list):
            return
        env.reset(random=True)
    raise RuntimeError(
        f"Unable to sample a collision-free start layout after {max_attempts} attempts"
    )


def episode_scene_seed(seed: int, episode: int) -> int:
    """Return the stable IR-SIM seed for one benchmark episode."""
    sequence = np.random.SeedSequence([int(seed), int(episode)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def reset_episode_scene(env, env_yaml: str, seed: int, episode: int) -> bool:
    """Reset and randomize one episode without cross-episode RNG leakage.

    IR-SIM uses a stateful project RNG for random shapes and wandering goals.
    Reseeding before every rebuild ensures a method's previous episode length
    cannot change the next episode's geometry.
    """
    env.set_random_seed(episode_scene_seed(seed, episode))
    env.reset(random=True)
    return randomize_episode_scene(env, env_yaml, seed, episode)


def randomize_episode_scene(env, env_yaml: str, seed: int, episode: int) -> bool:
    """Apply a scenario's structured randomization, if configured.

    Use :func:`reset_episode_scene` for benchmark evaluation so both IR-SIM's
    random shapes and these structured starts/goals depend only on
    ``(seed, episode)``.
    """
    benchmark_path = Path(env_yaml).resolve().parent / "benchmark.yaml"
    if not benchmark_path.exists():
        return False

    config = yaml.safe_load(benchmark_path.read_text()) or {}
    layout = config.get("layout")
    if layout not in _LAYOUTS:
        raise ValueError(f"Unsupported benchmark layout {layout!r} in {benchmark_path}")

    scene_seed = np.random.SeedSequence([int(seed), int(episode)])
    rng = np.random.default_rng(scene_seed)
    if layout == "exchange":
        _reroll_colliding_random_starts(env)
    _LAYOUTS[layout](env, rng, config)
    env.refresh()
    return True
