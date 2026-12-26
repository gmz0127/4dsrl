"""
Unit tests for distance solver abstractions.

Tests:
- CircleDistanceSolver closed-form solution
- ShapelyDistanceSolver with various shapes
- RectangleDistanceSolver optimization
- Factory function get_distance_solver()
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, PropertyMock


class MockCircleRobot:
    """Mock circular robot for testing."""

    def __init__(self, position: np.ndarray, radius: float = 0.2, T: int = 10):
        self.T = T
        self.radius = radius
        self.shape = 'circle'

        # Nominal state trajectory (stationary for simplicity)
        self._nom_s = np.zeros((3, T + 1))
        self._nom_s[0, :] = position[0]
        self._nom_s[1, :] = position[1]

        # Support function for circle is just radius
        self._support_H = radius * np.ones(T)

    @property
    def nom_s(self):
        return self._nom_s

    @property
    def support_H(self):
        return self._support_H


class MockPolygonRobot:
    """Mock polygon robot for testing."""

    def __init__(self, position: np.ndarray, vertices: np.ndarray, T: int = 10):
        self.T = T
        self.shape = 'polygon'
        self.position = position
        self.original_vertices = vertices

        # Nominal state
        self._nom_s = np.zeros((3, T + 1))
        self._nom_s[0, :] = position[0]
        self._nom_s[1, :] = position[1]

        # Support H for rectangles: rotated vertices
        num_verts = vertices.shape[0]
        self._support_H = np.tile(vertices.T, T)

    @property
    def nom_s(self):
        return self._nom_s

    @property
    def support_H(self):
        return self._support_H

    def get_sigma(self, t: int, mu: np.ndarray, k: str) -> float:
        """Compute support function value."""
        if k == 'k1':
            return float(np.max(-self.original_vertices @ mu))
        else:
            return float(np.max(self.original_vertices @ mu))

    @property
    def geometry_list(self):
        """Return mock geometry list."""
        import shapely
        # Create simple square geometry
        return [
            shapely.box(
                self.position[0] - 0.2,
                self.position[1] - 0.2,
                self.position[0] + 0.2,
                self.position[1] + 0.2
            )
            for _ in range(self.T)
        ]


class TestCircleDistanceSolver:
    """Tests for CircleDistanceSolver."""

    def test_import(self):
        """Test module can be imported."""
        from srl_mpc.core.formulation import CircleDistanceSolver
        assert CircleDistanceSolver is not None

    def test_separated_circles(self):
        """Test distance between separated circles."""
        from srl_mpc.core.formulation import CircleDistanceSolver

        T = 5
        robot1 = MockCircleRobot(np.array([0.0, 0.0]), radius=0.2, T=T)
        robot2 = MockCircleRobot(np.array([2.0, 0.0]), radius=0.2, T=T)

        solver = CircleDistanceSolver()
        result = solver.solve(robot1, robot2, T)

        # Check shapes
        assert result.mu.shape == (2, T)
        assert result.sigma_k1.shape == (T,)
        assert result.sigma_k2.shape == (T,)
        assert result.distance.shape == (T,)

        # Direction should point from robot2 to robot1 (normalized)
        expected_mu = np.array([[-1.0], [0.0]])
        assert np.allclose(result.mu[:, 0:1], expected_mu, atol=1e-5)

        # Distance should be positive (2.0 - 0.2 - 0.2 = 1.6)
        expected_distance = 2.0 - 0.2 - 0.2
        assert np.allclose(result.distance, expected_distance, atol=1e-5)

    def test_overlapping_circles(self):
        """Test distance between overlapping circles."""
        from srl_mpc.core.formulation import CircleDistanceSolver

        T = 5
        robot1 = MockCircleRobot(np.array([0.0, 0.0]), radius=0.3, T=T)
        robot2 = MockCircleRobot(np.array([0.4, 0.0]), radius=0.3, T=T)

        solver = CircleDistanceSolver()
        result = solver.solve(robot1, robot2, T)

        # Distance should be negative (overlapping)
        expected_distance = 0.4 - 0.3 - 0.3  # = -0.2
        assert np.allclose(result.distance, expected_distance, atol=1e-5)

    def test_batch_solve(self):
        """Test batch solving for multiple pairs."""
        from srl_mpc.core.formulation import CircleDistanceSolver

        T = 5
        robots = [
            MockCircleRobot(np.array([0.0, 0.0]), T=T),
            MockCircleRobot(np.array([2.0, 0.0]), T=T),
            MockCircleRobot(np.array([0.0, 2.0]), T=T),
        ]
        combo_list = [(0, 1), (0, 2), (1, 2)]

        solver = CircleDistanceSolver()
        mu, sigma_k1, sigma_k2 = solver.solve_batch(robots, combo_list, T)

        # Check shapes
        num_pairs = len(combo_list)
        assert mu.shape == (2, T * num_pairs)
        assert sigma_k1.shape == (T * num_pairs,)
        assert sigma_k2.shape == (T * num_pairs,)


class TestShapelyDistanceSolver:
    """Tests for ShapelyDistanceSolver."""

    def test_import(self):
        """Test module can be imported."""
        from srl_mpc.core.formulation import ShapelyDistanceSolver
        assert ShapelyDistanceSolver is not None

    def test_polygon_distance(self):
        """Test distance between polygon shapes."""
        from srl_mpc.core.formulation import ShapelyDistanceSolver

        T = 3  # Small T for faster test

        # Create square robots
        vertices = np.array([
            [-0.2, -0.2],
            [0.2, -0.2],
            [0.2, 0.2],
            [-0.2, 0.2]
        ])

        robot1 = MockPolygonRobot(np.array([0.0, 0.0]), vertices, T=T)
        robot2 = MockPolygonRobot(np.array([2.0, 0.0]), vertices, T=T)

        solver = ShapelyDistanceSolver()
        result = solver.solve(robot1, robot2, T)

        # Check shapes
        assert result.mu.shape == (2, T)
        assert result.sigma_k1.shape == (T,)
        assert result.sigma_k2.shape == (T,)

    def test_batch_solve_polygons(self):
        """Test batch solving for polygon pairs."""
        from srl_mpc.core.formulation import ShapelyDistanceSolver

        T = 3
        vertices = np.array([
            [-0.2, -0.2],
            [0.2, -0.2],
            [0.2, 0.2],
            [-0.2, 0.2]
        ])

        robots = [
            MockPolygonRobot(np.array([0.0, 0.0]), vertices, T=T),
            MockPolygonRobot(np.array([2.0, 0.0]), vertices, T=T),
            MockPolygonRobot(np.array([0.0, 2.0]), vertices, T=T),
        ]
        combo_list = [(0, 1), (0, 2)]

        solver = ShapelyDistanceSolver()
        mu, sigma_k1, sigma_k2 = solver.solve_batch(robots, combo_list, T)

        num_pairs = len(combo_list)
        assert mu.shape == (2, T * num_pairs)
        assert sigma_k1.shape == (T * num_pairs,)
        assert sigma_k2.shape == (T * num_pairs,)


class TestDistanceSolverFactory:
    """Tests for get_distance_solver factory function."""

    def test_circle_solver_selection(self):
        """Test factory returns CircleDistanceSolver for circles."""
        from srl_mpc.core.formulation import get_distance_solver, CircleDistanceSolver

        solver = get_distance_solver('all_circle')
        assert isinstance(solver, CircleDistanceSolver)

    def test_rectangle_solver_selection(self):
        """Test factory returns RectangleDistanceSolver for rectangles."""
        from srl_mpc.core.formulation import get_distance_solver, RectangleDistanceSolver

        solver = get_distance_solver('all_rectangle')
        assert isinstance(solver, RectangleDistanceSolver)

    def test_mixed_solver_selection(self):
        """Test factory returns ShapelyDistanceSolver for mixed shapes."""
        from srl_mpc.core.formulation import get_distance_solver, ShapelyDistanceSolver

        solver = get_distance_solver('mixed')
        assert isinstance(solver, ShapelyDistanceSolver)

    def test_polygon_solver_selection(self):
        """Test factory returns ShapelyDistanceSolver for polygons."""
        from srl_mpc.core.formulation import get_distance_solver, ShapelyDistanceSolver

        solver = get_distance_solver('all_polygon')
        assert isinstance(solver, ShapelyDistanceSolver)


class TestDistanceResult:
    """Tests for DistanceResult dataclass."""

    def test_creation(self):
        """Test DistanceResult can be created."""
        from srl_mpc.core.types import DistanceResult

        result = DistanceResult(
            mu=np.array([[1.0], [0.0]]),
            sigma_k1=np.array([0.2]),
            sigma_k2=np.array([0.2]),
            distance=np.array([1.6])
        )

        assert result.mu.shape == (2, 1)
        assert result.sigma_k1.shape == (1,)
        assert result.distance is not None

    def test_optional_distance(self):
        """Test DistanceResult with optional distance."""
        from srl_mpc.core.types import DistanceResult

        result = DistanceResult(
            mu=np.array([[1.0], [0.0]]),
            sigma_k1=np.array([0.2]),
            sigma_k2=np.array([0.2])
        )

        assert result.distance is None


class TestDistanceSolverInterface:
    """Tests for DistanceSolver abstract interface."""

    def test_abstract_methods(self):
        """Test DistanceSolver cannot be instantiated directly."""
        from srl_mpc.core.formulation import DistanceSolver

        with pytest.raises(TypeError):
            DistanceSolver()

    def test_subclass_requirements(self):
        """Test subclass must implement abstract methods."""
        from srl_mpc.core.formulation import DistanceSolver

        class IncompleteDistanceSolver(DistanceSolver):
            pass

        with pytest.raises(TypeError):
            IncompleteDistanceSolver()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
