"""Regression tests for the paper's stateful adaptive-parameter protocol."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from srl_mpc.core.robot import Robot
from srl_mpc.srl_mpc import SRL_MPC


def test_robot_reset_preserves_policy_controlled_parameters() -> None:
    robot = object.__new__(Robot)
    robot.ipath = SimpleNamespace(
        point_index=7,
        curve_index=8,
        arrive_flag=True,
    )
    robot.cur_vel_array = np.ones((2, 3))
    robot.arrive = True
    robot.min_distance = 0.0
    robot.object = SimpleNamespace(state=np.array([[1.0], [2.0], [3.0]]))
    robot.ws_pos = 0.12
    robot.ws_theta = 0.01
    robot.wu = 8.0
    robot.safety_distance = 0.9

    robot.reset()

    assert robot.ws_pos == 0.12
    assert robot.ws_theta == 0.01
    assert robot.wu == 8.0
    assert robot.safety_distance == 0.9
    assert robot.ipath.point_index == 0
    assert robot.ipath.curve_index == 0
    assert robot.ipath.arrive_flag is False
    np.testing.assert_array_equal(robot.cur_vel_array, np.zeros((2, 3)))


def test_srl_mpc_reset_uses_paper_carryover_robot_reset() -> None:
    robot = Mock()
    robot.update_ipath_from_current_state = Mock()
    controller = object.__new__(SRL_MPC)
    controller.solver = SimpleNamespace(robots=[robot])
    controller.info = {}
    new_object = object()

    controller.reset([new_object])

    robot.reset.assert_called_once_with(new_object)
    robot.update_ipath_from_current_state.assert_called_once_with()
