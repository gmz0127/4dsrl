from srl_mpc.core.robots import Robots
from srl_mpc.core.robot import Robot
from irsim.world import ObjectBase
import numpy as np
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer
from srl_mpc.configure import np_to_tensor, tensor_to_np, value_to_tensor
import torch
from srl_mpc.core.formulation import dual_geometric_problem_formulation
import shapely
from irsim.util import time_it2
import time
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

class MPCSolver:
    def __init__(
        self,
        robot_list: list[ObjectBase],
        receding: int = 10,
        step_time: float = 0.1,
        time_print: bool = False,
        solver_kwargs: dict = dict(),
        ipath_kwargs: dict = dict(),
        adjust_kwargs: dict = dict(),
        debug_kwargs: dict = dict(),
    ) -> None:
        """
        MPC solver for the multiple robots

        Args:
            objects: list[np.ndarray]
            receding: int
            step_time: float
            time_print: bool

        Returns:
            robot_action_list: list[np.ndarray], receding horizon action of the robots
            robot_state_list: list[np.ndarray], receding horizon state of the robots
        """

        
        self.iter_num = solver_kwargs.get("iter_num", 2)
        self.solver_method = solver_kwargs.get("solver_method", "SCS")
        self.solver_args = {'solve_method': self.solver_method}
        self.poly_solver_method = solver_kwargs.get("poly_solver_method", 'shapely') # 'shapely' or 'opt'
        self.use_layer = solver_kwargs.get("use_layer", True)

        self.distribute = debug_kwargs.get("distribute", True)
        self.extero_solver_method = debug_kwargs.get("extero_solver_method", 'shapely') # 'opt', 'shapely', or 'neural'

        max_neighbor_num = len(robot_list) - 1
        self.robots = Robots(
            robot_list, receding, step_time, time_print, self.distribute, max_neighbor_num, ipath_kwargs, adjust_kwargs, debug_kwargs, solver_kwargs
        )

        self.T = receding
        self.dt = step_time
        self.time_print = time_print

        self.safety_distance = adjust_kwargs.get("safety_distance", 0.4)

        # Thread pool for distributed solve.
        # Note: CvxpyLayers holds the GIL during Python/PyTorch setup,
        # so threading only helps if the solver's C code dominates.
        # Set to None to disable if no speedup is observed.
        self._thread_pool = None

        self.problem_formulation()
        

    def problem_formulation(self):

        self.ego_problem_formulation()

        if self.combo_num >= 1:
            self.extero_problem_formulation()
    
    def __call__(self, state_list: list[np.ndarray]):
        solver = (
            self.distributed_solve(state_list)
            if self.distribute
            else self.center_solve(state_list)
        )
        return solver

    def center_solve(self, state_list: list[np.ndarray]):
        """
        Solve the MPC problem for the center robot.

        Args:
            state_list: list[np.ndarray], current state of the robots

        Returns:
            agent_action_list: list[np.ndarray], receding horizon action of the robots
            agent_state_list: list[np.ndarray], receding horizon state of the robots
        """

        for i in range(self.iter_num):

            self.robots.update_nom_states(state_list)

            if self.combo_num >= 1:
                mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.center_extero_problem_solve()
                self._update_min_distances(mu_tensor, sigma_k1_tensor, sigma_k2_tensor)
                receding_state_list, receding_action_list = self.center_ego_problem_solve(mu_tensor, sigma_k1_tensor, sigma_k2_tensor)
            else:
                receding_state_list, receding_action_list = self.center_ego_problem_solve(None, None, None)

            self.robots.set_vel(receding_action_list)

        return receding_state_list, receding_action_list
    

    @time_it2("- Center solve ego problem")
    def center_ego_problem_solve(self, mu_tensor: torch.Tensor, sigma_k1_tensor: torch.Tensor, sigma_k2_tensor: torch.Tensor):
        
        ego_para_value_list = self.generate_ego_para_value()

        if self.combo_num >= 1:
            extero_para_value_list = self.generate_extero_para_value(mu_tensor, sigma_k1_tensor, sigma_k2_tensor)
        else:
            extero_para_value_list = []

        total_para_value_list = ego_para_value_list + extero_para_value_list

        if self.use_layer:
            solutions = self.ego_problem_layer(*total_para_value_list, solver_args=self.solver_args)

            receding_state_list = [tensor_to_np(solutions[2*i]) for i in range(self.robot_num)]
            receding_action_list = [tensor_to_np(solutions[2*i + 1]) for i in range(self.robot_num)]
        
        else:
            for i, value in enumerate(total_para_value_list):
                self.ego_problem_para[i].value = tensor_to_np(value)

            self.ego_problem.solve(solver=cp.MPAX)
            # self.ego_problem.solve(solver=cp.SCS)

            receding_state_list = [self.ego_indep_list[2*i].value for i in range(self.robot_num)]
            receding_action_list = [self.ego_indep_list[2*i+1].value for i in range(self.robot_num)]

        for i in range(self.robot_num):

            if self.robots[i].arrive:
                receding_state_list[i] = self.robots[i].nom_s
                receding_action_list[i] = np.zeros((2, self.T))
                continue

            else:
                self.robots[i].nom_s = receding_state_list[i]
                self.robots[i].cur_vel_array = receding_action_list[i]
            
        return receding_state_list, receding_action_list

    @time_it2("- Center solve extero problem")
    def center_extero_problem_solve(self):

        """
        Solve the distance problem for two convex sets. Support function is used to calculate the distance.


        delta_p: np.ndarray, difference of the position of the combination of two robots
        support_H1: np.ndarray, support function of the first robot
        support_H2: np.ndarray, support function of the second robot

        Args:
            method:
                'opt': use optimization method to solve the distance problem
                'shapely': use shapely library to solve the distance problem

        Returns:
            mu_tensor: torch.Tensor, direction of the separation vector
            sigma_k1_tensor: torch.Tensor, sigma_k1 of the first robot
            sigma_k2_tensor: torch.Tensor, sigma_k2 of the second robot
        """

        if self.extero_solver_method == 'opt':

            delta_p = np.hstack(
                [
                    self.robots[combo[0]].nom_s[:2, 1:] - self.robots[combo[1]].nom_s[:2, 1:]
                    for combo in self.combo_list
                ]
            )

            support_H1 = np.hstack(
                [
                    self.robots[combo[0]].support_H
                    for combo in self.combo_list
                ]
            )

            support_H2 = np.hstack(
                [
                    self.robots[combo[1]].support_H
                    for combo in self.combo_list
                ]
            )

            if all(shape=='circle' for shape in self.robots.shapes):
                mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_norm_norm(delta_p, support_H1, support_H2)
    
            elif self.robots.shapes_type == 'all_rectangle':

                if self.poly_solver_method == 'shapely':
                    mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_shapely(self.robots, self.combo_list)

                elif self.poly_solver_method == 'opt':
                    mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_rect_rect(delta_p, support_H1, support_H2)

                else:
                    raise ValueError(f"Unknown poly solver method: {self.poly_solver_method}")
                
            elif all(shape=='polygon' for shape in self.robots.shapes):
                mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_shapely(self.robots, self.combo_list)

            else:
                mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_shapely(self.robots, self.combo_list)
    
        
        elif self.extero_solver_method == 'shapely':
            mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_shapely(self.robots, self.combo_list)

        # elif self.extero_solver_method == 'neural':
        #     mu_tensor, sigma_k1_tensor, sigma_k2_tensor = self.solve_mu_neural(self.robots, self.combo_list)

        else:
            raise ValueError(f"Unknown extero_solver_method: {self.extero_solver_method}. Use 'opt', 'shapely', or 'neural'.")

        return mu_tensor, sigma_k1_tensor, sigma_k2_tensor

    def _update_min_distances(self, mu_tensor, sigma_k1_tensor, sigma_k2_tensor):
        """Update per-robot min_distance from centralized extero solve results."""
        mu = tensor_to_np(mu_tensor)
        sigma_k1 = tensor_to_np(sigma_k1_tensor)
        sigma_k2 = tensor_to_np(sigma_k2_tensor)

        # Per-robot minimum across all combos and timesteps
        robot_min = [float('inf')] * self.robot_num

        for idx, combo in enumerate(self.combo_list):
            ind = slice(idx * self.T, (idx + 1) * self.T)

            pi = self.robots[combo[0]].nom_s[:2, 1:]
            pj = self.robots[combo[1]].nom_s[:2, 1:]
            mu_ij = mu[:, ind]

            dist = np.diag(mu_ij.T @ (pi - pj)) - sigma_k1[ind] - sigma_k2[ind]
            min_d = float(np.min(dist))

            robot_min[combo[0]] = min(robot_min[combo[0]], min_d)
            robot_min[combo[1]] = min(robot_min[combo[1]], min_d)

        for i, robot in enumerate(self.robots):
            robot.min_distance = robot_min[i]

    def save_interaction_data(self,last_state, action, next_state):
        pass

    def distributed_solve(self, state_list: list[np.ndarray]):
        t_start = time.perf_counter()

        for i in range(self.iter_num):
            t0 = time.perf_counter()
            # Based on the previous control parameters and the dynamic model,
            # calculate the future trajectory of each  and obstacle
            self.robots.update_nom_states(state_list)
            t_update = time.perf_counter() - t0

            # Solve each robot's extero + ego problem
            results = [None] * self.robot_num
            _t_extero = []
            _t_ego = []

            def _solve_robot(j):
                robot = self.robots[j]
                if robot.arrive:
                    return j, robot.nom_s, np.zeros((2, self.T)), 0.0, 0.0

                te0 = time.perf_counter()
                # Calculate GSF for each robot
                robot.distributed_extero_problem_solve(self.robots)
                te1 = time.perf_counter()

                # Computational control quantity
                receding_state, receding_action = robot.distributed_ego_problem_solve()
                te2 = time.perf_counter()

                state_np = tensor_to_np(receding_state)
                action_np = tensor_to_np(receding_action)
                robot.set_vel(action_np)
                return j, state_np, action_np, te1 - te0, te2 - te1

            if self._thread_pool is not None:
                for j, state_np, action_np, t_ext, t_eg in self._thread_pool.map(_solve_robot, range(self.robot_num)):
                    results[j] = (state_np, action_np)
                    _t_extero.append(t_ext)
                    _t_ego.append(t_eg)
            else:
                for j in range(self.robot_num):
                    _, state_np, action_np, t_ext, t_eg = _solve_robot(j)
                    results[j] = (state_np, action_np)
                    _t_extero.append(t_ext)
                    _t_ego.append(t_eg)

            receding_state_list = [r[0] for r in results]
            receding_action_list = [r[1] for r in results]

        if self.time_print:
            t_total = time.perf_counter() - t_start
            ext_total = sum(_t_extero) * 1000
            ego_total = sum(_t_ego) * 1000
            ext_avg = ext_total / max(len(_t_extero), 1)
            ego_avg = ego_total / max(len(_t_ego), 1)
            print(f"  Distributed solve [{self.robot_num} robots × {self.iter_num} iter]: {t_total * 1000:.1f}ms")
            print(f"    update_nom: {t_update*1000:.1f}ms | "
                  f"extero: {ext_avg:.1f}ms avg, {ext_total:.0f}ms sum | "
                  f"ego: {ego_avg:.1f}ms avg, {ego_total:.0f}ms sum")

        return receding_state_list, receding_action_list

    
    def distributed_extero_problem_solve(self):
        
        for i in range(self.robot_num):
            robot = self.robots[i]
            if robot.arrive:
                continue
            
            robot.distributed_extero_problem_solve(self.robots)
            robot.distributed_ego_problem_solve()
            pass

            

    def solve_mu_poly_poly(self, robot1: Robot, robot2: Robot):
        pass

    def solve_mu_norm_norm(self, delta_p: np.ndarray, support_H1: np.ndarray, support_H2: np.ndarray):

        """
        Args:
            delta_p: (2, T*self.combo_num) np.ndarray, difference of the position of the combination of two robots
            support_H1: (T*self.combo_num) np.ndarray, support function of the first circular robot (radius)
            support_H2: (T*self.combo_num) np.ndarray, support function of the second circular robot (radius)
        
        Returns:
            mu_tensor: torch.Tensor, (2, T*self.combo_num) direction of the separation vector
            sigma_k1_tensor: torch.Tensor, (T*self.combo_num) sigma_k1 of the first robot
            sigma_k2_tensor: torch.Tensor, (T*self.combo_num) sigma_k2 of the second robot
        """

        mu = delta_p / np.maximum(np.linalg.norm(delta_p, 2, axis=0), 1e-6)
        sigma_k1 = support_H1
        sigma_k2 = support_H2

        return np_to_tensor(mu), np_to_tensor(sigma_k1), np_to_tensor(sigma_k2)

    def solve_mu_rect_rect(self, delta_p: np.ndarray, support_H1: np.ndarray, support_H2: np.ndarray):

        '''
        center solve the distance problem for two rectangles.

        return
            mu_tensor: torch.Tensor, (2, T*self.combo_num) direction of the separation vector
            sigma_k1_tensor: torch.Tensor, (T*self.combo_num) sigma_k1 of the first robot
            sigma_k2_tensor: torch.Tensor, (T*self.combo_num) sigma_k2 of the second robot
        '''

        delta_p_tensor = np_to_tensor(delta_p)
        support_H1_tensor = np_to_tensor(support_H1)
        support_H2_tensor = np_to_tensor(support_H2)

        solution = self.rect_layer(delta_p_tensor, support_H1_tensor, support_H2_tensor)

        mu_tensor = solution[0]

        sigma_k1_list = []
        sigma_k2_list = []

        max_v = self.robots.max_vertices

        for i in range(self.combo_num*self.T):
            H1_i = support_H1_tensor[:, i*max_v:(i+1)*max_v]
            H2_i = support_H2_tensor[:, i*max_v:(i+1)*max_v]
            sigma_k1_list.append(torch.max(-H1_i.T @ mu_tensor[:, i:i+1]))
            sigma_k2_list.append(torch.max(H2_i.T @ mu_tensor[:, i:i+1]))

        sigma_k1_tensor = torch.hstack(sigma_k1_list)
        sigma_k2_tensor = torch.hstack(sigma_k2_list)

        return mu_tensor, sigma_k1_tensor, sigma_k2_tensor

    def solve_mu_poly_norm(self, robot1: ObjectBase, robot2: ObjectBase):
        pass
    
    @time_it2("- Center solve mu shapely")
    def solve_mu_shapely(self, robot_list: list[ObjectBase], combo_list: list[tuple[int, int]]):

        # Cache geometry_list per robot to avoid recomputation
        geo_cache = {}
        for combo in combo_list:
            for idx in combo:
                if idx not in geo_cache:
                    geo_cache[idx] = robot_list[idx].geometry_list

        # Build flat arrays for vectorized shapely call
        geoms_a = []
        geoms_b = []
        for combo in combo_list:
            gl1 = geo_cache[combo[0]]
            gl2 = geo_cache[combo[1]]
            geoms_a.extend(gl1)
            geoms_b.extend(gl2)

        # Single vectorized C call for all pairs × all timesteps
        lines = shapely.shortest_line(geoms_a, geoms_b)

        # Extract mu vectors in bulk
        total = len(lines)
        mu_array = np.empty((2, total))
        for k in range(total):
            coords = lines[k].coords._coords
            vec = coords[0] - coords[1]
            length = np.linalg.norm(vec, 2)
            if length > 0:
                mu_array[:, k] = vec / length
            else:
                mu_array[:, k] = [1.0, 0.0]

        # Compute sigma values per combo
        sigma_k1_array = np.empty(total)
        sigma_k2_array = np.empty(total)
        k = 0
        for combo in combo_list:
            robot1 = robot_list[combo[0]]
            robot2 = robot_list[combo[1]]
            for i in range(self.T):
                mu = mu_array[:, k:k+1]
                sigma_k1_array[k] = robot1.get_sigma(i, mu, 'k1')
                sigma_k2_array[k] = robot2.get_sigma(i, mu, 'k2')
                k += 1

        return np_to_tensor(mu_array), np_to_tensor(sigma_k1_array), np_to_tensor(sigma_k2_array)

    def _init_neural_solver(self, solver_kwargs: dict):
        """
        Initialize the neural distance solver.

        Neural solver configuration in YAML:
            solver:
              extero_solver_method: neural
              neural_model_path: checkpoints/mu_predictor_mixed_position.pt  # relative to SRL_MPC root
              neural_model_type: position  # 'simple', 'standard', or 'position'
              neural_max_vertices: 8
              neural_device: null  # 'cuda', 'cpu', or null for auto
        """
        from srl_mpc.shapely_neural_solve import NeuralDistanceSolver
        from pathlib import Path

        model_path = solver_kwargs.get("neural_model_path", None)
        if model_path is None:
            raise ValueError(
                "Neural solver requires 'neural_model_path' in solver config. "
                "Example: neural_model_path: checkpoints/mu_predictor_mixed_position.pt"
            )

        # Resolve path relative to SRL_MPC project root
        model_path = Path(model_path)
        if not model_path.is_absolute():
            # SRL_MPC root is two levels up from srl_mpc/core/
            srl_mpc_root = Path(__file__).parent.parent.parent
            model_path = srl_mpc_root / model_path

        model_type = solver_kwargs.get("neural_model_type", "position")
        max_vertices = solver_kwargs.get("neural_max_vertices", 8)
        device = solver_kwargs.get("neural_device", None)

        self.neural_solver = NeuralDistanceSolver(
            model_path=str(model_path),
            max_vertices=max_vertices,
            model_type=model_type,
            device=device,
        )
        print(f"Neural distance solver initialized with model: {model_path}")

    @time_it2("- Center solve mu neural")
    def solve_mu_neural(self, robot_list: list[ObjectBase], combo_list: list[tuple[int, int]]):
        """
        Solve the separation direction mu using neural network.

        Args:
            robot_list: list of Robot instances
            combo_list: list of (i, j) pair indices

        Returns:
            mu_tensor: torch.Tensor, (2, T*combo_num) direction of the separation vector
            sigma_k1_tensor: torch.Tensor, (T*combo_num) sigma_k1 of the first robot
            sigma_k2_tensor: torch.Tensor, (T*combo_num) sigma_k2 of the second robot
        """
        mu_list = []
        sigma_k1_list = []
        sigma_k2_list = []

        for combo in combo_list:
            robot1 = robot_list[combo[0]]
            robot2 = robot_list[combo[1]]

            # Use neural solver to predict mu
            mu, sigma_k1, sigma_k2, _ = self.neural_solver.solve(robot1, robot2, self.T)

            mu_list.append(mu)
            sigma_k1_list.append(sigma_k1)
            sigma_k2_list.append(sigma_k2)

        mu_array = np.hstack(mu_list)
        sigma_k1_array = np.hstack(sigma_k1_list)
        sigma_k2_array = np.hstack(sigma_k2_list)

        return np_to_tensor(mu_array), np_to_tensor(sigma_k1_array), np_to_tensor(sigma_k2_array)

    def generate_ego_para_value(self):

        for robot in self.robots:
            robot.generate_ego_para_value()

        ego_para_value_list = [tensor for robot in self.robots for tensor in robot.ego_tensor_list]

        return ego_para_value_list

    def generate_extero_para_value(self, mu_tensor: torch.Tensor, sigma_k1_tensor: torch.Tensor, sigma_k2_tensor: torch.Tensor):

        return [mu_tensor, sigma_k1_tensor+sigma_k2_tensor, value_to_tensor(self.safety_distance)]

    
    def ego_problem_formulation(self):

        self.ego_problem_layer, self.ego_problem = (
            self.distributed_ego_problem_formulation()
            if self.distribute
            else self.center_ego_problem_formulation()
        )

    def center_ego_problem_formulation(self):

        ego_para_list = self.robots.ego_para_list
        self.ego_indep_list = self.robots.ego_indep_list

        ego_cost = self.robots.ego_cost
        ego_const = self.robots.ego_const

        if self.combo_num >= 1:
            extero_cost, extero_para_list = self.robots.extero_regularizer()
        else:
            extero_cost = 0
            extero_para_list = []

        prob = cp.Problem(cp.Minimize(ego_cost + extero_cost), ego_const)

        assert prob.is_dpp()

        self.ego_problem_para = ego_para_list + extero_para_list

        prob_layer = CvxpyLayer(prob, ego_para_list + extero_para_list, self.ego_indep_list)

        return prob_layer, prob

    def distributed_ego_problem_formulation(self):

        distributed_ego_prob_layer_list, distributed_ego_prob_list = zip(*[robot.distributed_ego_problem_formulation() for robot in self.robots])

        return distributed_ego_prob_layer_list, distributed_ego_prob_list
    
    def extero_problem_formulation(self):
        """
        Formulate the distance problem for two convex sets. Support function is used to calculate the distance.
        """

        if self.distribute:
            for robot in self.robots:
                robot.distributed_extero_problem_formulation()
        else:   
            if self.robots.shapes_type == 'all_circle':
                self.circle_layer = dual_geometric_problem_formulation("norm2", "norm2", number=self.combo_num*self.T)
            elif self.robots.shapes_type == 'all_rectangle':
                self.rect_layer = dual_geometric_problem_formulation("Rpositive", "Rpositive", self.robots.max_vertices, self.combo_num*self.T)
            elif self.robots.shapes_type == 'all_polygon':
                self.poly_layer = dual_geometric_problem_formulation("Rpositive", "Rpositive", self.robots.max_vertices, self.combo_num*self.T)
            elif self.robots.shapes_type == 'mixed':
                self.mixed_layer = dual_geometric_problem_formulation("Rpositive", "norm2", self.robots.max_vertices, self.combo_num*self.T)
            else:
                raise ValueError(f"Unknown shape type: {self.robots.shapes_type}")
    
    @property
    def arrive(self):
        return all(robot.arrive for robot in self.robots)

    @property
    def combo_list(self):
        return self.robots.combo_list

    @property
    def combo_num(self):
        return self.robots.combo_num

    @property
    def robot_num(self):
        return len(self.robots)
