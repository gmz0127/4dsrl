"""
Formulation of optimization problems and distance solvers for SRL_MPC.

This module provides:
- dual_geometric_problem_formulation: Creates differentiable optimization layers
- DistanceSolver: Abstract base for computing signed distances between robot shapes
- CircleDistanceSolver: Closed-form solution for circle-circle pairs
- RectangleDistanceSolver: Optimization-based for rectangles
- ShapelyDistanceSolver: Universal solver using Shapely library

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han <hanrh@connect.hku.hk>
"""

from abc import ABC, abstractmethod
from typing import Tuple, List, Optional, TYPE_CHECKING
import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
import shapely

from .types import DistanceResult, ConeType, ShapeType

if TYPE_CHECKING:
    from .robot import Robot

# For tensor conversion
from srl_mpc.configure import np_to_tensor, tensor_to_np


def dual_geometric_problem_formulation(cone1: str, cone2: str, max_vertices: int=4, number: int=1) -> CvxpyLayer:

    """
    Formulate the dual geometric problem for two convex sets.

    Args:
        cone1: str, cone type of the first convex set; ['Rpositive', 'norm2']
        cone2: str, cone type of the second convex set; ['Rpositive', 'norm2']
        max_vertices: int, maximum number of vertices of the convex set for 'Rpositive' cone
        number: int, number of the coupled convex sets
    """

    mu = cp.Variable((2, number), name="mu")
    para_delta_p = cp.Parameter((2, number), name="delta_p")  # pi - pj

    if cone1 == "Rpositive":
        para_H1 = cp.Parameter(
            (2, max_vertices*number),
            name="H1",
            value=np.zeros((2, max_vertices*number)),
        )

        sigma_k1_list = []

        for i in range(number):
            para_H1_i = para_H1[:, i*max_vertices:(i+1)*max_vertices]
            sigma_k1_list.append(cp.max(para_H1_i.T @ mu[:, i:i+1]))

        sigma_k1 = cp.hstack(sigma_k1_list)

    elif cone1 == "norm2":
        para_H1 = cp.Parameter((number,), name="H1", value=np.zeros((number,)))
        sigma_k1 = cp.norm(cp.multiply(para_H1, mu), 2, axis=0)

    if cone2 == "Rpositive":
        para_H2 = cp.Parameter(
            (2, max_vertices*number),
            name="H2",
            value=np.zeros((2, max_vertices*number)),
        )

        sigma_k2_list = []

        for i in range(number):
            para_H2_i = para_H2[:, i*max_vertices:(i+1)*max_vertices]
            sigma_k2_list.append(cp.max(para_H2_i.T @ mu[:, i:i+1]))

        sigma_k2 = cp.hstack(sigma_k2_list)

    elif cone2 == "norm2":
        para_H2 = cp.Parameter((number,), name="H2", value=np.zeros((number,)))
        sigma_k2 = cp.norm(cp.multiply(para_H2, mu), 2, axis=0)

    cost = cp.sum(cp.diag(mu.T @ para_delta_p) - sigma_k1 - sigma_k2)
    const: list[cp.Constraint] = [cp.norm(mu, 2, axis=0) <= 1]

    prob = cp.Problem(cp.Maximize(cost), const)

    assert prob.is_dpp()

    para_list = [para_delta_p, para_H1, para_H2]
    indep_list = [mu]

    prob_layer = CvxpyLayer(prob, para_list, indep_list)

    return prob_layer


# =============================================================================
# Distance Solver Abstractions
# =============================================================================

class DistanceSolver(ABC):
    """Abstract base class for computing signed distance between robot shapes.

    Distance solvers compute the separation direction (mu) and support function
    values (sigma) that define the signed distance between two convex sets:

        distance = mu^T(p_i - p_j) - sigma_k1 - sigma_k2

    Different implementations handle different shape combinations efficiently.
    """

    @abstractmethod
    def solve(
        self,
        robot_i: 'Robot',
        robot_j: 'Robot',
        T: int
    ) -> DistanceResult:
        """Compute separation direction and support values.

        Args:
            robot_i: First robot
            robot_j: Second robot
            T: Number of timesteps in horizon

        Returns:
            DistanceResult containing mu, sigma_k1, sigma_k2, and distance
        """
        pass

    @abstractmethod
    def solve_batch(
        self,
        robot_list: List['Robot'],
        combo_list: List[Tuple[int, int]],
        T: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute separation for multiple robot pairs.

        Args:
            robot_list: List of all robots
            combo_list: List of (i, j) pair indices
            T: Number of timesteps

        Returns:
            Tuple of (mu, sigma_k1, sigma_k2) arrays
            - mu: (2, T * num_pairs)
            - sigma_k1: (T * num_pairs,)
            - sigma_k2: (T * num_pairs,)
        """
        pass


class CircleDistanceSolver(DistanceSolver):
    """Closed-form distance solver for circle-circle pairs.

    For circles, the optimal separation direction is simply the
    normalized position difference, and support values are the radii.

    This is O(1) per timestep and does not require optimization.
    """

    def solve(
        self,
        robot_i: 'Robot',
        robot_j: 'Robot',
        T: int
    ) -> DistanceResult:
        """Compute circle-circle distance.

        Args:
            robot_i: First circular robot
            robot_j: Second circular robot
            T: Number of timesteps

        Returns:
            DistanceResult with mu, sigma_k1 (radius_i), sigma_k2 (radius_j)
        """
        # Position trajectories (excluding t=0)
        nom_pi = robot_i.nom_s[:2, 1:]
        nom_pj = robot_j.nom_s[:2, 1:]

        delta_p = nom_pi - nom_pj
        norms = np.linalg.norm(delta_p, 2, axis=0)

        # Avoid division by zero
        norms = np.maximum(norms, 1e-6)

        mu = delta_p / norms
        sigma_k1 = robot_i.support_H  # Radius for circles
        sigma_k2 = robot_j.support_H

        # Compute actual distance
        mu_pi = np.diag(mu.T @ nom_pi)
        mu_pj = np.diag(mu.T @ nom_pj)
        distance = mu_pi - mu_pj - sigma_k1 - sigma_k2

        return DistanceResult(
            mu=mu,
            sigma_k1=sigma_k1,
            sigma_k2=sigma_k2,
            distance=distance
        )

    def solve_batch(
        self,
        robot_list: List['Robot'],
        combo_list: List[Tuple[int, int]],
        T: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute circle-circle distances for multiple pairs.

        Args:
            robot_list: List of circular robots
            combo_list: List of pair indices
            T: Number of timesteps

        Returns:
            Tuple of (mu, sigma_k1, sigma_k2)
        """
        # Stack position differences
        delta_p = np.hstack([
            robot_list[combo[0]].nom_s[:2, 1:] - robot_list[combo[1]].nom_s[:2, 1:]
            for combo in combo_list
        ])

        norms = np.linalg.norm(delta_p, 2, axis=0)
        norms = np.maximum(norms, 1e-6)
        mu = delta_p / norms

        sigma_k1 = np.hstack([
            robot_list[combo[0]].support_H
            for combo in combo_list
        ])

        sigma_k2 = np.hstack([
            robot_list[combo[1]].support_H
            for combo in combo_list
        ])

        return mu, sigma_k1, sigma_k2


class RectangleDistanceSolver(DistanceSolver):
    """Optimization-based distance solver for rectangle-rectangle pairs.

    Uses a CvxpyLayer to solve for the optimal separation direction
    that maximizes the signed distance between two rectangles.
    """

    def __init__(self, max_vertices: int = 4):
        """Initialize rectangle solver.

        Args:
            max_vertices: Maximum vertices per rectangle (default 4)
        """
        self.max_vertices = max_vertices
        self._layer_cache: dict = {}

    def _get_layer(self, num_pairs: int, T: int) -> CvxpyLayer:
        """Get or create CvxpyLayer for given problem size."""
        key = (num_pairs, T)
        if key not in self._layer_cache:
            self._layer_cache[key] = dual_geometric_problem_formulation(
                "Rpositive", "Rpositive",
                self.max_vertices,
                num_pairs * T
            )
        return self._layer_cache[key]

    def solve(
        self,
        robot_i: 'Robot',
        robot_j: 'Robot',
        T: int
    ) -> DistanceResult:
        """Compute rectangle-rectangle distance."""
        # This delegates to solve_batch for single pair
        result = self.solve_batch([robot_i, robot_j], [(0, 1)], T)
        return DistanceResult(
            mu=result[0],
            sigma_k1=result[1],
            sigma_k2=result[2]
        )

    def solve_batch(
        self,
        robot_list: List['Robot'],
        combo_list: List[Tuple[int, int]],
        T: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute rectangle-rectangle distances for multiple pairs.

        Args:
            robot_list: List of rectangle robots
            combo_list: List of pair indices
            T: Number of timesteps

        Returns:
            Tuple of (mu, sigma_k1, sigma_k2)
        """
        num_pairs = len(combo_list)
        layer = self._get_layer(num_pairs, T)

        # Prepare inputs
        delta_p = np.hstack([
            robot_list[combo[0]].nom_s[:2, 1:] - robot_list[combo[1]].nom_s[:2, 1:]
            for combo in combo_list
        ])

        H1 = np.hstack([
            robot_list[combo[0]].support_H
            for combo in combo_list
        ])

        H2 = np.hstack([
            robot_list[combo[1]].support_H
            for combo in combo_list
        ])

        # Convert to tensors and solve
        delta_p_tensor = np_to_tensor(delta_p)
        H1_tensor = np_to_tensor(H1)
        H2_tensor = np_to_tensor(H2)

        solution = layer(delta_p_tensor, H1_tensor, H2_tensor)
        mu_tensor = solution[0]
        mu = tensor_to_np(mu_tensor)

        # Compute support values from optimal mu
        sigma_k1_list = []
        sigma_k2_list = []

        for idx, combo in enumerate(combo_list):
            for t in range(T):
                i = idx * T + t
                H1_t = H1[:, i * self.max_vertices:(i + 1) * self.max_vertices]
                H2_t = H2[:, i * self.max_vertices:(i + 1) * self.max_vertices]
                mu_t = mu[:, i:i+1]

                sigma_k1_list.append(np.max(-H1_t.T @ mu_t))
                sigma_k2_list.append(np.max(H2_t.T @ mu_t))

        sigma_k1 = np.array(sigma_k1_list)
        sigma_k2 = np.array(sigma_k2_list)

        return mu, sigma_k1, sigma_k2


class ShapelyDistanceSolver(DistanceSolver):
    """Universal distance solver using Shapely library.

    Works with any convex shape (circles, rectangles, polygons) by
    using Shapely's shortest_line function to find the separation.

    This is more general but slower than specialized solvers.
    """

    def solve(
        self,
        robot_i: 'Robot',
        robot_j: 'Robot',
        T: int
    ) -> DistanceResult:
        """Compute distance using Shapely shortest_line.

        Args:
            robot_i: First robot (any shape)
            robot_j: Second robot (any shape)
            T: Number of timesteps

        Returns:
            DistanceResult with mu, sigma_k1, sigma_k2
        """
        # Get geometry lists for all timesteps
        geom_list_i = robot_i.geometry_list
        geom_list_j = robot_j.geometry_list

        # Compute shortest lines in batch
        lines = shapely.shortest_line(geom_list_i, geom_list_j)

        mu_list = []
        sigma_k1_list = []
        sigma_k2_list = []

        for t in range(T):
            line = lines[t]
            line_coords = line.coords._coords
            line_vector = line_coords[0] - line_coords[1]
            line_length = np.linalg.norm(line_vector, 2)

            if line_length > 1e-6:
                mu = (line_vector / line_length).reshape(2, 1)
            else:
                # Shapes are overlapping - use arbitrary direction
                mu = np.array([[1.0], [0.0]])

            sigma_k1 = robot_i.get_sigma(t, mu, 'k1')
            sigma_k2 = robot_j.get_sigma(t, mu, 'k2')

            mu_list.append(mu)
            sigma_k1_list.append(np.asarray(sigma_k1).reshape(1,))
            sigma_k2_list.append(np.asarray(sigma_k2).reshape(1,))

        mu = np.hstack(mu_list)
        sigma_k1 = np.hstack(sigma_k1_list)
        sigma_k2 = np.hstack(sigma_k2_list)

        # Compute distance
        mu_pi = np.diag(mu.T @ robot_i.nom_s[:2, 1:])
        mu_pj = np.diag(mu.T @ robot_j.nom_s[:2, 1:])
        distance = mu_pi - mu_pj - sigma_k1 - sigma_k2

        return DistanceResult(
            mu=mu,
            sigma_k1=sigma_k1,
            sigma_k2=sigma_k2,
            distance=distance
        )

    def solve_batch(
        self,
        robot_list: List['Robot'],
        combo_list: List[Tuple[int, int]],
        T: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute distances for multiple pairs using Shapely.

        Args:
            robot_list: List of robots (any shapes)
            combo_list: List of pair indices
            T: Number of timesteps

        Returns:
            Tuple of (mu, sigma_k1, sigma_k2)
        """
        mu_list = []
        sigma_k1_list = []
        sigma_k2_list = []

        for combo in combo_list:
            robot_i = robot_list[combo[0]]
            robot_j = robot_list[combo[1]]

            result = self.solve(robot_i, robot_j, T)
            mu_list.append(result.mu)
            sigma_k1_list.append(result.sigma_k1)
            sigma_k2_list.append(result.sigma_k2)

        mu = np.hstack(mu_list)
        sigma_k1 = np.hstack(sigma_k1_list)
        sigma_k2 = np.hstack(sigma_k2_list)

        return mu, sigma_k1, sigma_k2


def get_distance_solver(shapes_type: str) -> DistanceSolver:
    """Factory function to get appropriate distance solver.

    Args:
        shapes_type: One of 'all_circle', 'all_rectangle', 'all_polygon', 'mixed'

    Returns:
        Appropriate DistanceSolver instance
    """
    if shapes_type == 'all_circle':
        return CircleDistanceSolver()
    elif shapes_type == 'all_rectangle':
        return RectangleDistanceSolver()
    else:
        # Polygon or mixed shapes - use universal Shapely solver
        return ShapelyDistanceSolver()


