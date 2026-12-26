from typing import Optional
from irsim.world import ObjectBase
import numpy as np
from .robot import Robot
import cvxpy as cp
from itertools import combinations

class Robots:
    def __init__(self, object_list: Optional[list[ObjectBase]] = None, receding: int = 10, step_time: float = 0.1, time_print: bool = False, distribute: bool = True, max_neighbor_num: int = 4, ipath_kwargs: dict = dict(), adjust_kwargs: dict = dict(), debug_kwargs: dict = dict(), solver_kwargs: dict = dict()) -> None:

        self.T = receding
        self.dt = step_time

        self.safety_distance = adjust_kwargs.get('safety_distance', 0.4)
        self.ro_obs = adjust_kwargs.get('ro_obs', 400)

        self.robot_list = [Robot(obj, receding, step_time, distribute, max_neighbor_num, ipath_kwargs, adjust_kwargs, debug_kwargs, solver_kwargs, time_print) for obj in (object_list or [])]
        self.robot_index_list = [i for i in range(len(self.robot_list))]

        self.combo_list = list(combinations(self.robot_index_list, 2))
        self.combo_num = len(self.combo_list)

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, index):
        return self.robot_list[index]
    
    def __iter__(self):
        return iter(self.robot_list)

    def check_arrive(self, state_list: list[np.ndarray]):

        for robot, state in zip(self.robot_list, state_list):
            robot.check_arrive(state)

    def extero_regularizer(self):
        
        '''
        exteroceptive regularizer to avoid collision
        '''

        cost = 0

        self.para_mu = cp.Parameter((2, self.T*self.combo_num), name='mu', value=np.zeros((2, self.T*self.combo_num))) # mu
        self.para_sigma_k1_k2 = cp.Parameter((self.T*self.combo_num), name='sigma_k1_k2', value=np.zeros((self.T*self.combo_num))) # sigma_k1 + sigma_k2
        self.para_distance = cp.Parameter(name='min_distance', nonneg=True, value=self.safety_distance) # safety distance

        expr_list = []

        for index, combo in enumerate(self.combo_list):

            ind_range = slice(index*self.T, index*self.T+self.T)

            robot1 = self.robot_list[combo[0]]
            robot2 = self.robot_list[combo[1]]

            mu_i = self.para_mu[:, ind_range]

            pi = robot1.indep_s[:2, 1:]
            pj = robot2.indep_s[:2, 1:]

            expr = cp.minimum(cp.diag(mu_i.T @ (pi-pj)) - self.para_sigma_k1_k2[ind_range] - self.para_distance, 0)
            expr_list.append(expr)

        expr_stack = cp.hstack(expr_list)
        # cost += -cp.sum(expr_stack)
        cost += 0.5 * self.ro_obs * cp.sum_squares(cp.neg(expr_stack))
        
        para_list = [self.para_mu, self.para_sigma_k1_k2, self.para_distance]
        
        return cost, para_list


    def update_nom_states(self, state_list: list[np.ndarray]):

        for robot, state in zip(self.robot_list, state_list):
            robot.update_nom_state(state)

    def set_vel(self, action_list: list[np.ndarray]):

        for robot, action in zip(self.robot_list, action_list):
            robot.cur_vel_array = action

    def set_adjust_params(self, robot_id: int, **kwargs):
        self.robot_list[robot_id].set_adjust_params(**kwargs)

    @property
    def ego_para_list(self):
        return [para for robot in self.robot_list for para in robot.ego_para_list]
    
    @property
    def ego_indep_list(self):
        return [indep for robot in self.robot_list for indep in robot.ego_indep_list]

    @property
    def ego_cost(self):
        return sum([robot.ego_cost for robot in self.robot_list])

    @property
    def ego_const(self):
        return sum([robot.ego_const for robot in self.robot_list], [])

    @property
    def shapes(self):
        return [robot.object.shape for robot in self.robot_list]

    @property
    def shapes_type(self):

        '''
        Check the shape type of the robots
        
        Returns:
            str, all_circle, all_rectangle, all_polygon, mixed
        '''

        if all(shape == 'circle' for shape in self.shapes):
            return 'all_circle'
        elif all(shape == 'rectangle' for shape in self.shapes):
            return 'all_rectangle'
        elif all(shape == 'polygon' for shape in self.shapes):
            return 'all_polygon'
        else:
            return 'mixed'

    @property
    def max_vertices(self):
        return max(robot.vertices.shape[1] for robot in self.robot_list)


    

    

    
