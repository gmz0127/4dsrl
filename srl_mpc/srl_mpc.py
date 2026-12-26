from typing import Optional
from srl_mpc.core.mpc_solver import MPCSolver
import inspect
import numpy as np
import yaml
from irsim.util import time_it2, file_check
from irsim.world import ObjectBase
import srl_mpc.configure as configure
import torch

class SRL_MPC:
    def __init__(self, robot_list: list[ObjectBase], receding: int = 10, step_time: float = 0.1, time_print: bool = False, device='cpu', ipath_kwargs: dict = dict(), adjust_kwargs: dict = dict(), solver_kwargs: dict = dict(), debug_kwargs: dict = dict()) -> None:
        
        configure.device = torch.device(device)
        self.solver = MPCSolver(robot_list, receding, step_time, time_print, solver_kwargs, ipath_kwargs, adjust_kwargs, debug_kwargs)
        
        self.info = dict()
        self.time_print = time_print

        self.update_ipath = ipath_kwargs.get("update_ipath", True)

        # debug flags
        self.cbf = debug_kwargs.get("cbf", False)

    def __call__(self, state_list: list[np.ndarray]):
        return self.control(state_list)

    @time_it2("SRL_MPC forward")
    def control(self, state_list: list[np.ndarray]):

        '''
        Read the current state and velocity of the objects and generate the control input for the objects

        Args:
            state_list: list[np.ndarray]

        Returns:
            control_input: list[np.ndarray]
        '''

        self.robots.check_arrive(state_list)

        if self.update_ipath:
            self.update_robots_ipath_from_current_state()

        receding_state_list, receding_action_list = self.solver(state_list)

        # Clip actions to be within valid range
        receding_action_list = [a[:, 0:1] for a in receding_action_list]

        self.info['robots_states'] = receding_state_list
        self.info['robots_actions'] = receding_action_list
        self.info['arrive'] = [robot.arrive for robot in self.robots]

        return receding_action_list, self.info

    # def read_robots(self, robot_list: Optional[list[ObjectBase]] = None, **kwargs):
    #     '''
    #     Read the robots from the list
    #     '''

    #     if robot_list is None:
    #         raise ValueError("robot_list is None")
        
    #     self.solver.read_robots(robot_list, self.ipath_kwargs, self.adjust_kwargs, **kwargs)

    @classmethod
    def init_from_yaml(cls, robot_list: list[ObjectBase], yaml_file, **kwargs):
        abs_path = file_check(yaml_file)

        if abs_path is None:
            raise FileNotFoundError(f"YAML file not found: {yaml_file}")

        with open(abs_path, "r") as f:
            config = yaml.safe_load(f)
            for key, val in kwargs.items():
                if isinstance(val, dict) and isinstance(config.get(key), dict):
                    config[key].update(val)
                else:
                    config[key] = val

        config["ipath_kwargs"] = config.pop("ipath", dict())
        config["adjust_kwargs"] = config.pop("adjust", dict())
        config["solver_kwargs"] = config.pop("solver", dict())
        config["debug_kwargs"] = config.pop("debug", dict())

        # Drop any top-level keys SRL_MPC.__init__ doesn't accept — lets controller.yaml
        # carry policy/RL-side settings (e.g. `detour`) that env.py / policy_eval.py
        # read directly without crashing SRL_MPC construction.
        accepted = set(inspect.signature(cls.__init__).parameters)
        config = {k: v for k, v in config.items() if k in accepted}

        return cls(robot_list, **config)

    def set_adjust_params(self, robot_id: int, **kwargs):
        self.robots.set_adjust_params(robot_id, **kwargs)

    def update_robots_ipath_from_current_state(self):
        for robot in self.robots:
            robot.update_ipath_from_current_state()

    def reset(self, env_robot_list: list[ObjectBase] | None = None):

        if env_robot_list is None: 
            for robot in self.robots:
                robot.reset()
        else:
            for i, robot in enumerate(self.robots):
                robot.reset(env_robot_list[i])

        self.info["stop"] = [False for _ in self.robots]
        self.info["arrive"] = [False for _ in self.robots]
        self.update_robots_ipath_from_current_state()

    @property
    def robots(self):
        return self.solver.robots

    @property
    def arrive(self):
        return self.solver.arrive

    @property
    def distribute(self):
        return self.solver.distribute




   
