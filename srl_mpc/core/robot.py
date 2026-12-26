from srl_mpc.core.initial_path import InitialPath
import cvxpy as cp
import numpy as np
from math import sin, cos, tan
from srl_mpc.configure import np_to_tensor, tensor_to_np, to_device, value_to_tensor
import torch
from cvxpylayers.torch import CvxpyLayer
from .formulation import dual_geometric_problem_formulation
from irsim.util.util import geometry_transform
import shapely
import sys
import os
from srl_mpc import configure
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from DopplerLidar.doppler_lidar import DPLIDAR

class Robot:
    def __init__(self, robot_object, receding: int = 10, step_time: float = 0.1, distribute: bool = True, max_neighbor_num: int = 4, ipath_kwargs: dict = dict(), adjust_kwargs: dict = dict(), debug_kwargs:dict=dict(), solver_kwargs: dict = dict(), time_print: bool = False):

        self.object = robot_object
        self.T = receding
        self.dt = step_time
        self.distribute = distribute

        # debug
        self.cbf = debug_kwargs.get('cbf', False)
        self.distance_cost = debug_kwargs.get('distance_cost', True)
        assert self.distance_cost or self.cbf, "At least one of debug.distance_cost or debug.cbf must be True"

        shapely.prepare(self.geometry)

        # adjust parameters
        ws = adjust_kwargs.get('ws', 1.0)
        self.ws_pos   = adjust_kwargs.get('ws_pos', ws)
        self.ws_theta = adjust_kwargs.get('ws_theta', ws)
        self.wu = adjust_kwargs.get('wu', 1.0)
        self.desired_speed = adjust_kwargs.get('desired_speed', 1.0)
        self.neighbor_num = adjust_kwargs.get('neighbor_num', 3)
        self.max_neighbor_num = max_neighbor_num
        self.ro_obs = adjust_kwargs.get('ro_obs', 400)
        self.gamma = adjust_kwargs.get('gamma', 0.5)
        if not np.isfinite(self.gamma) or not 0.0 <= self.gamma <= 1.0:
            raise ValueError("adjust.gamma must lie in [0, 1]")
        self.cbf_horizon = adjust_kwargs.get('cbf_horizon', 1)   # default: 1 constraint (max: T-2 for HOCBF)
        self.cbf_neighbors = adjust_kwargs.get('cbf_neighbors', None)        # default: all neighbors
        self._hocbf_steps = min(self.cbf_horizon, self.T - 2)
        self._hocbf_neighbors = (
            self.neighbor_num
            if self.cbf_neighbors is None
            else min(self.cbf_neighbors, self.neighbor_num)
        )
    
        # self.solver_method = solver_kwargs.get("solver_method", "CLARABEL")
        self.solver_method = solver_kwargs.get("solver_method", None)
        self.solver_args = solver_kwargs.get("solver_args", dict()) 
        
        self.ipath = InitialPath(
            receding,
            step_time,
            self.desired_speed,
            self.object,
            waypoints=[self.goal_state],
            name=self.name,
            **ipath_kwargs,
        )

        self.ipath.set_ipath_with_state(self.object.state[0:3])
        self.cur_vel_array = np.zeros((self.control_dim, self.T))
        self.min_distance = float('inf')

        # D-Kalmannet predictor for each robot
        self.predictor = (
            DPLIDAR(self.object, receding, step_time)
            if getattr(self.object, "role", "robot") == "robot"
               and self.object.lidar is not None
            else None
        )

        # Pre-initialize the sorted neighbor signals so any caller that reads
        # them before the first extero solve (e.g. policy obs construction at
        # the start of an episode where this robot's random spawn already
        # satisfies `arrive`, so the distributed solver short-circuits and
        # `solve_mu_*` never runs) sees zeros rather than AttributeError.
        # Shape conventions match `solve_mu_*` outputs.
        self.sort_mu = np.zeros((2, self.neighbor_num * self.T))
        self.sort_mu_pj = np.zeros(self.neighbor_num * self.T)
        self.sort_sigma_k1 = np.zeros(self.neighbor_num * self.T)
        self.sort_sigma_k2 = np.zeros(self.neighbor_num * self.T)
        self.sort_dist_all = np.zeros(self.neighbor_num * self.T)
        
        # The checkpoint's second speed bound is angular velocity for
        # differential drive, not lateral speed for omnidirectional robots.
        speed_bound = (
            self.object.info.vel_max
            if self.object.kinematics == "omni"
            else adjust_kwargs.get('speed_bound', self.object.info.vel_max)
        )
        self.speed_bound = np.array(speed_bound).reshape(2, 1)
        self.acce_bound = np.array(adjust_kwargs.get('acce_bound', self.object.info.acce * self.dt)).reshape(2, 1)
        self.safety_distance = adjust_kwargs.get('safety_distance', 0.4)
        self.dist_horizon = adjust_kwargs.get('dist_horizon', 1)

        self.arrive = False

        self.state = self.object.state[0:3]

        self.time_print = time_print

        # Define the variables, cost function, and constraints in convex optimization.
        self.variable_define()
        self.parameter_define()
        self.cost_define()
        self.constraint_define()

 
    def distributed_ego_problem_formulation(self):

        cost = self.ego_cost_define()
        constraint = self.ego_constraint_define()
        
        # Soft distance penalty (toggle with debug.distance_cost)
        if self.distance_cost:
            cost += self.distribute_extero_regularizer()
        # HOCBF (toggle with debug.cbf)
        if self.cbf:
            cost += self.distribute_extero_regularizer_cbf()
        self.distributed_ego_problem = cp.Problem(cp.Minimize(cost), constraint)

        assert self.distributed_ego_problem.is_dpp()

        self.distributed_para_list = self.ego_para_list + self.extero_para_list
        self.distributed_indep_list = self.ego_indep_list

        self.distributed_ego_prob_layer = CvxpyLayer(self.distributed_ego_problem, self.distributed_para_list, self.distributed_indep_list)

        return self.distributed_ego_prob_layer, self.distributed_ego_problem

    def distributed_extero_problem_formulation(self):

        if self.shape == 'rectangle':
            self.rect_rect_layer = dual_geometric_problem_formulation("Rpositive", "Rpositive", 4, self.max_neighbor_num*self.T)
            self.rect_norm_layer = dual_geometric_problem_formulation("Rpositive", "norm2", 4, self.max_neighbor_num*self.T)
        else:
            pass


    def distribute_extero_regularizer(self):
        '''
        Soft penalty regularizer for collision avoidance (non-CBF version).

        Formula Reference: Section 3 (Support Function Form)
        ─────────────────────────────────────────────────────
        Distance between robots i and j:
            d = μᵀ(pᵢ - pⱼ) - σ_Kᵢ(-Rᵢᵀμ) - σ_Kⱼ(Rⱼᵀμ)

        This function computes:
            over_distance = μᵀpᵢ - μᵀpⱼ - σ_k1 - σ_k2 - d_safe

        And penalizes negative values (constraint violations) via:
            cost = 0.5 * ρ * ‖neg(over_distance)‖²
        '''
        cost = 0

        temp_list = []
        for i in range(self.neighbor_num):

            ind = slice(i*self.T, (i+1)*self.T)

            mu_i = self.para_mu[:, ind]
            mu_pj = self.para_mu_pj[ind]
            para_sigma_k1_k2 = self.para_sigma_k1_k2[ind]

            temp = cp.diag(mu_i.T @ self.indep_s[:2, 1:]) - mu_pj - para_sigma_k1_k2 - self.para_safety_distance

            temp_list.append(temp)

        over_distance = cp.hstack(temp_list)

        # cost += -cp.sum(cp.minimum(over_distance, 0))
        cost += 0.5 * self.ro_obs * cp.sum_squares(cp.neg(over_distance))

        return cost

    def distribute_extero_regularizer_cbf(self):
        '''
        High-Order CBF (HOCBF) regularizer for collision avoidance.

        Standard CBF (degree 1) only constrains position, which has relative
        degree 2 w.r.t. angular velocity for differential-drive robots:
            ω_t → θ_{t+1} → p_{t+2}
        This makes degree-1 CBF unable to "see" that turning now will improve
        safety later, causing robots to prefer straight/backward motion.

        HOCBF (degree 2) uses a two-level barrier chain:
            ψ₀(t) = h(t)                                    (distance barrier)
            ψ₁(t) = h(t+1) - (1-α₁)·h(t)                   (velocity-level barrier)

        Constraint: ψ₁(t+1) ≥ (1-α₂)·ψ₁(t)

        Expanded:
            h(t+2) - (1-α₁)·h(t+1) ≥ (1-α₂)·[h(t+1) - (1-α₁)·h(t)]

        This involves h at three consecutive timesteps (t, t+1, t+2).
        Since p_{t+2} depends on θ_{t+1} which depends on ω_t, the HOCBF
        naturally accounts for the effect of turning on future safety.

        Parameters α₁, α₂ are derived from γ:
            α₁ = α₂ = γ  (both control convergence rate)
            - γ → 0: more conservative barrier decay
            - γ → 1: allows faster approach to the boundary
        '''
        # Preserve the deployed one-sided violation penalty exactly.
        hocbf_margin = self._hocbf_margin_expression()
        return 0.5 * self.ro_obs * cp.sum_squares(cp.neg(hocbf_margin))

    def _hocbf_margin_expression(self):
        """Build Q2's base-step frozen-geometry surrogate margin vector."""

        temp_list = []
        alpha1 = self.gamma
        alpha2 = self.gamma

        for i in range(self._hocbf_neighbors):
            for j in range(self._hocbf_steps):
                # Positions at t, t+1, t+2 (offset by 1 to match non-CBF indexing)
                indep_pt   = self.indep_s[:2, j+1:j+2]
                indep_pt_1 = self.indep_s[:2, j+2:j+3]
                indep_pt_2 = self.indep_s[:2, j+3:j+4]

                ind = i * self.T + j

                para_mu_ij = self.para_mu[:, ind]
                para_mu_pj = self.para_mu_pj[ind]
                para_sigma_k1_k2 = self.para_sigma_k1_k2[ind]

                ht   = self.h_function(indep_pt,   para_mu_ij, para_mu_pj, para_sigma_k1_k2, self.para_safety_distance)
                ht_1 = self.h_function(indep_pt_1, para_mu_ij, para_mu_pj, para_sigma_k1_k2, self.para_safety_distance)
                ht_2 = self.h_function(indep_pt_2, para_mu_ij, para_mu_pj, para_sigma_k1_k2, self.para_safety_distance)

                # ψ₁(t)   = h(t+1) - (1-α₁)·h(t)
                # ψ₁(t+1) = h(t+2) - (1-α₁)·h(t+1)
                # HOCBF: ψ₁(t+1) - (1-α₂)·ψ₁(t) ≥ 0
                psi1_t   = ht_1 - (1 - alpha1) * ht
                psi1_t_1 = ht_2 - (1 - alpha1) * ht_1

                temp = psi1_t_1 - (1 - alpha2) * psi1_t

                temp_list.append(temp)

        if not temp_list:
            raise ValueError("HOCBF requires T >= 3 and at least one CBF neighbor")
        return cp.hstack(temp_list)

    def h_function(self, pt, mu_ijt, mu_pjt, para_sigma_k1_k2t, para_safety_distance):
        '''
        Barrier function for CBF collision avoidance.

        Formula Reference: Section 4.1 (Barrier Function Definition) & Section 6.2 (Local Barrier Function)
        ──────────────────────────────────────────────────────────────────────────────────────────────────
        h(μ, s) = μᵀ(pᵢ - pⱼ) - σ_Kᵢ(-Rᵢᵀμ) - σ_Kⱼ(Rⱼᵀμ) - d_safe

        Simplified (with precomputed terms):
            h = μᵀpᵢ - μ_pj - σ_k1_k2 - d_safe

        For the represented frozen geometry, h ≥ 0 implies separation by at
        least d_safe; it is not by itself a realized closed-loop clearance.

        Args:
            pt: position of ego robot pᵢ (2, 1)
            mu_ijt: separation direction μ
            mu_pjt: μᵀpⱼ (precomputed)
            para_sigma_k1_k2t: σ_k1 + σ_k2 (precomputed support functions)
            para_safety_distance: safety distance d_safe
        '''
        return mu_ijt.T @ pt - mu_pjt - para_sigma_k1_k2t - para_safety_distance

    def distributed_ego_problem_solve(self):
        ego_para_value = self.generate_ego_para_value()
        extero_para_value = self.generate_extero_para_value()

        total_para_value = ego_para_value + extero_para_value

        solutions = self.distributed_ego_prob_layer(*total_para_value, solver_args= self.solver_args)

        receding_state = solutions[0]
        receding_action = solutions[1]

        if self.arrive:
            receding_action = np.zeros((self.control_dim, self.T))
            self.cur_vel_array = receding_action

        return receding_state, receding_action

    def _pred_to_future(self, pred, other):
        """Convert a KalmanNet prediction to a (3, T) future for ``other``.

        The predictor returns a list of 6-D states ``[x, vx, ax, y, vy, ay]``
        (one per horizon step).  DPLIDAR feeds ax=ay=0, so this is effectively
        a constant-velocity prediction; the yaw is held at the obstacle's
        current heading because the predictor does not estimate orientation.
        """
        if pred is None:
            return np.asarray(other.nom_s[:, 1:], dtype=float)

        if isinstance(pred, (list, tuple)):
            rows = []
            for v in pred:
                if hasattr(v, "detach"):
                    v = v.detach().cpu().numpy()
                rows.append(np.asarray(v, dtype=float).reshape(-1))
            arr = np.stack(rows, axis=1)          # (6, T_pred)
        else:
            arr = np.asarray(pred, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if arr.shape[0] != 6 and arr.shape[1] == 6:
                arr = arr.T

        if arr.shape[0] < 4:
            return np.asarray(other.nom_s[:, 1:], dtype=float)

        x = np.asarray(arr[0], dtype=float).reshape(-1)
        y = np.asarray(arr[3], dtype=float).reshape(-1)

        if x.shape[0] < self.T:
            pad = self.T - x.shape[0]
            x = np.pad(x, (0, pad), mode="edge")
            y = np.pad(y, (0, pad), mode="edge")
        else:
            x = x[: self.T]
            y = y[: self.T]

        heading = float(np.asarray(other.object.state).reshape(-1)[2])
        theta = np.full(self.T, heading, dtype=float)
        return np.vstack([x, y, theta])

    def distributed_extero_problem_solve(self, robot_list, coor_r: bool = True):
        """Compute GSF neighbor signals for this ego robot.

        coor_r=True:
            Other robots and obstacles both use D-KalmanNet predicted futures.
        coor_r=False:
            Only obstacles use D-KalmanNet predictions; other robots keep the
            cooperative nominal trajectory (nom_s).
        """
        shapes = [robot.shape for robot in robot_list]
        external_robots = [
            robot for robot in robot_list if robot.name != self.name
        ]

        # Which peers are sent to DPLIDAR for prediction.
        if coor_r:
            pred_objs = [r.object for r in external_robots]
        else:
            pred_objs = [
                r.object for r in external_robots
                if getattr(r.object, "role", "robot") == "obstacle"
            ]

        pred_by_name = {}
        if (
                self.predictor is not None
                and getattr(self.object, "lidar", None) is not None
                and pred_objs
        ):
            preds = self.predictor.dpkalmannet_pre(
                robot=self.object,
                obstacles_list=pred_objs,
                lidar_msg=self.object.get_lidar_scan(),
            )
            pred_by_name = {
                obj.name: p for obj, p in zip(pred_objs, preds)
            }

        peers, futures = [], []
        for r in external_robots:
            is_obstacle = (
                    getattr(r.object, "role", "robot") == "obstacle"
            )
            # coor_r=True: robots are predicted too.
            # coor_r=False: only obstacles are predicted.
            use_prediction = is_obstacle or coor_r
            p = pred_by_name.get(r.object.name)

            if use_prediction and p is not None:
                peers.append(r)
                futures.append(self._pred_to_future(p, r))
            elif is_obstacle:
                # Obstacle not detected by the lidar: unknown, skip it.
                continue
            else:
                # Cooperative robot, or a robot whose prediction is missing:
                # fall back to its nominal trajectory.
                peers.append(r)
                futures.append(
                    np.asarray(r.nom_s[:, 1:], dtype=float)
                )

        if all(shape == "circle" for shape in shapes):
            self.sort_mu, self.sort_mu_pj, self.sort_sigma_k1, self.sort_sigma_k2, self.sort_distance = self.solve_mu_norm(peers, futures)
        elif all(shape == "rectangle" for shape in shapes):
            self.sort_mu, self.sort_mu_pj, self.sort_sigma_k1, self.sort_sigma_k2, self.sort_distance = self.solve_mu_rect(peers, futures)
        else:
            self.sort_mu, self.sort_mu_pj, self.sort_sigma_k1, self.sort_sigma_k2, self.sort_distance = self.solve_mu_shapely(peers, futures)

    def solve_mu_norm(self, external_robots, futures):

        '''
        Vectorized close-form solution for the mu direction between circles.
        Computes all neighbors at once using batched numpy operations.
        '''
        N = len(external_robots)
        T = self.T

        sort_mu = np.zeros((2, self.neighbor_num * T))
        sort_mu_pj = np.zeros((self.neighbor_num * T))
        sort_sigma_k1 = np.zeros((self.neighbor_num * T))
        sort_sigma_k2 = np.zeros((self.neighbor_num * T))
        sort_distance = np.zeros((self.neighbor_num))
        sort_dist_all = np.zeros((self.neighbor_num * T))  # per-neighbor per-timestep distance

        if N == 0:
            self.min_distance = float('inf')
            self.sort_dist_all = sort_dist_all
            return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance

        nom_pi = self.nom_s[:2, 1:]  # (2, T)

        # Stack all external peers' futures: (N, 2, T)
        all_pj = np.stack(
            [np.asarray(f, dtype=float)[:2, :] for f in futures],
            axis=0,
        )

        # delta_p: (N, 2, T)
        delta_p = nom_pi[np.newaxis, :, :] - all_pj

        # mu: normalized delta_p, (N, 2, T)
        norms = np.maximum(np.linalg.norm(delta_p, axis=1, keepdims=True), 1e-6)  # (N, 1, T)
        mu_all = delta_p / norms

        # mu_pi, mu_pj via einsum instead of diag(mu.T @ p):
        # Obtain the projections of ego and other robots along the direction of their connection lines
        mu_pi_all = np.einsum('njt,jt->nt', mu_all, nom_pi)
        mu_pj_all = np.einsum('njt,njt->nt', mu_all, all_pj)

        # sigma values: (N, T)
        sigma_k1 = self.support_H  # (T,) broadcast
        sigma_k2_all = np.stack([er.support_H for er in external_robots], axis=0)  # (N, T) or (N,)

        distance_all = mu_pi_all - mu_pj_all - sigma_k1 - sigma_k2_all  # (N, T)

        # Obtain the projections of ego and other robots along the direction of their connection lines
        # Min distance per neighbor (using dist_horizon)
        distance_min = np.min(distance_all[:, :self.dist_horizon], axis=1)  # (N,)
        # Sort and pick top neighbors
        index = np.argsort(distance_min)[:self.neighbor_num]
        length = len(index)

        # Gather selected neighbors: reshape (len, 2, T) → (2, len*T)
        sort_mu[:, :length*T] = mu_all[index].reshape(length, 2, T).transpose(1, 0, 2).reshape(2, length*T)
        sort_mu_pj[:length*T] = mu_pj_all[index].reshape(-1)
        sort_sigma_k1[:length*T] = np.broadcast_to(sigma_k1, (length, T)).reshape(-1)
        sort_sigma_k2[:length*T] = sigma_k2_all[index].reshape(-1)
        sort_distance[:length] = distance_min[index]
        sort_dist_all[:length*T] = distance_all[index].reshape(-1)

        self.min_distance = float(distance_min[index[0]]) if length > 0 else float('inf')
        self.sort_dist_all = sort_dist_all

        return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance

    def _support_H_for_peer(self, other, future):
        """Support-function matrix for a peer at its (predicted) future poses."""
        if getattr(other.object, "role", "robot") != "obstacle":
            return other.support_H

        ver = np.asarray(other.object.original_vertices.T, dtype=float)
        blocks = []
        for t in range(self.T):
            theta = float(future[2, t])
            R = np.array([[cos(theta), -sin(theta)],
                          [sin(theta),  cos(theta)]])
            blocks.append(ver @ R.T)
        return np.vstack(blocks).T

    def _sigma_k2_from_future(self, other, t, mu, future):
        """sigma_k2 of an obstacle at its predicted pose for horizon step t."""
        if other.cone_type == "norm2":
            return other.object.radius

        ver = np.asarray(other.object.original_vertices.T, dtype=float)
        theta = float(future[2, t])
        R = np.array([[cos(theta), -sin(theta)],
                      [sin(theta),  cos(theta)]])
        H = (ver @ R.T).T          # (V, 2)
        return np.max(H.T @ mu)


    def solve_mu_rect(self, external_robots, futures):
        
        '''
        solve the mu for the rectangle robots

        input:
            external_robots: list of robots with rectangle shape

        output:
            sort_mu: (2, neighbor_num*T)
            sort_mu_pj: (neighbor_num*T)
            sort_sigma_k1: (neighbor_num*T)
            sort_sigma_k2: (neighbor_num*T)
            sort_distance: (neighbor_num)
        '''
        
        mu_list, mu_pj_list, sigma_k1_list, sigma_k2_list, distance_list = [], [], [], [], []

        sort_mu = np.zeros((2, self.neighbor_num*self.T))
        sort_mu_pj = np.zeros((self.neighbor_num*self.T))
        sort_sigma_k1 = np.zeros((self.neighbor_num*self.T))
        sort_sigma_k2 = np.zeros((self.neighbor_num*self.T))
        sort_distance = np.zeros((self.neighbor_num))

        if len(external_robots) == 0:
            self.min_distance = float('inf')
            return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance

        nom_pj = np.hstack([np.asarray(f, dtype=float)[:2, :] for f in futures])
        delta_p = np.hstack([
            self.nom_s[:2, 1:] - np.asarray(f, dtype=float)[:2, :]
            for f in futures
        ])
        H1 = np.hstack([self.support_H for _ in futures])
        H2_list = [
            self._support_H_for_peer(er, f)
            for er, f in zip(external_robots, futures)
        ]
        H2 = np.hstack(H2_list)

        delta_p_tensor = np_to_tensor(delta_p)
        H1_tensor = np_to_tensor(H1)
        H2_tensor = np_to_tensor(H2)

        solution = self.rect_rect_layer(delta_p_tensor, H1_tensor, H2_tensor)

        mu_tensor = solution[0]

        mu_np = tensor_to_np(mu_tensor)

        for j in range(len(external_robots)):

            ind = slice(j*self.T, (j+1)*self.T)

            mu = mu_np[:, ind]
            mu_pj = np.diag(mu.T @ nom_pj[:, ind])

            sigma_k1_temp_list = []
            sigma_k2_temp_list = []

            n_vertices = external_robots[j].object.original_vertices.shape[1]
            for i in range(self.T):
                ind2 = slice(i * n_vertices, (i + 1) * n_vertices)
                sigma_k1 = np.max(-self.support_H[:, ind2].T @ mu[:, i:i+1], axis=0)
                sigma_k2 = np.max(H2_list[j][:, ind2].T @ mu[:, i:i+1], axis=0)

                sigma_k1_temp_list.append(sigma_k1)
                sigma_k2_temp_list.append(sigma_k2)

            sigma_k1 = np.hstack(sigma_k1_temp_list)
            sigma_k2 = np.hstack(sigma_k2_temp_list)

            distance = np.diag(mu.T @ delta_p[:, ind]) - sigma_k1 - sigma_k2

            mu_list.append(mu)
            mu_pj_list.append(mu_pj)
            sigma_k1_list.append(sigma_k1)
            sigma_k2_list.append(sigma_k2)
            distance_list.append(float(np.min(distance[:self.dist_horizon])))
        index = np.argsort(distance_list)[:self.neighbor_num]
        length = len(index)

        sort_mu[:, :length*self.T] = np.hstack([mu_list[i] for i in index])
        sort_mu_pj[:length*self.T] = np.hstack([mu_pj_list[i] for i in index])
        sort_sigma_k1[:length*self.T] = np.hstack([sigma_k1_list[i] for i in index])
        sort_sigma_k2[:length*self.T] = np.hstack([sigma_k2_list[i] for i in index])
        sort_distance[:length] = np.hstack([distance_list[i] for i in index])

        self.min_distance = float(min(distance_list[i] for i in index)) if length > 0 else float('inf')

        return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance

    def solve_mu_shapely(self, external_robots, futures):

        mu_list, mu_pj_list, sigma_k1_list, sigma_k2_list, distance_list, dist_vec_list = [], [], [], [], [], []
        # if self.predictor is not None:
        #     pre_tra = self.predictor.dpnet_predict(robot=self.object, obstacles_list=external_robots,
        #                                 lidar_msg=self.object.get_lidar_scan())

        sort_mu = np.zeros((2, self.neighbor_num*self.T))
        sort_mu_pj = np.zeros((self.neighbor_num*self.T))
        sort_sigma_k1 = np.zeros((self.neighbor_num*self.T))
        sort_sigma_k2 = np.zeros((self.neighbor_num*self.T))
        sort_distance = np.zeros((self.neighbor_num))
        sort_dist_all = np.zeros((self.neighbor_num*self.T))

        if len(external_robots) == 0:
            self.min_distance = float('inf')
            self.sort_dist_all = sort_dist_all
            return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance

        for j, (other, future) in enumerate(zip(external_robots, futures)):
            if getattr(other.object, "role", "robot") == "obstacle":
                other_geos = [
                    geometry_transform(
                        other.object.original_geometry, future[:, i]
                    )
                    for i in range(self.T)
                ]
                fxy = np.asarray(future, dtype=float)[:2, :]
            else:
                other_geos = other.geometry_list
                fxy = np.asarray(other.nom_s, dtype=float)[:2, 1:]

            lines = shapely.shortest_line(self.geometry_list, other_geos)

            mu_list_T = []
            sigma_k1_list_T = []
            sigma_k2_list_T = []

            for i in range(self.T):
                line_vector = lines[i].coords._coords[0] - lines[i].coords._coords[1]
                line_length = np.linalg.norm(line_vector, 2)

                if line_length > 0:
                    mu = (line_vector / line_length).reshape(2, 1)
                else:
                    mu = np.array([[1.0], [0.0]])

                sigma_k1 = self.get_sigma(i, mu, 'k1')
                if getattr(other.object, "role", "robot") == "obstacle":
                    sigma_k2 = self._sigma_k2_from_future(other, i, mu, future)
                else:
                    sigma_k2 = other.get_sigma(i, mu, 'k2')

                mu_list_T.append(mu)
                sigma_k1_list_T.append(np.asarray(sigma_k1).reshape(1,))
                sigma_k2_list_T.append(np.asarray(sigma_k2).reshape(1,))

            # Aggregate per-neighbor across T
            mu_j = np.hstack(mu_list_T)  # (2, T)
            sigma_k1 = np.hstack(sigma_k1_list_T)  # (T,)
            sigma_k2 = np.hstack(sigma_k2_list_T)  # (T,)

            mu_pj = np.diag(mu_j.T @ fxy)  # (T,)

            distance_vec = (
                np.diag(mu_j.T @ (self.nom_s[:2, 1:] - fxy))
                - sigma_k1 - sigma_k2
            )  # (T,)

            mu_list.append(mu_j)
            mu_pj_list.append(mu_pj)
            sigma_k1_list.append(sigma_k1)
            sigma_k2_list.append(sigma_k2)
            dist_vec_list.append(distance_vec)
            distance_list.append(float(np.min(distance_vec[:self.dist_horizon])))

        index = np.argsort(distance_list)[:self.neighbor_num]
        length = len(index)
        sort_mu[:, :length*self.T] = np.hstack([mu_list[i] for i in index])
        sort_mu_pj[:length*self.T] = np.hstack([mu_pj_list[i] for i in index])
        sort_sigma_k1[:length*self.T] = np.hstack([sigma_k1_list[i] for i in index])
        sort_sigma_k2[:length*self.T] = np.hstack([sigma_k2_list[i] for i in index])
        sort_distance[:length] = np.hstack([distance_list[i] for i in index])
        sort_dist_all[:length*self.T] = np.hstack([dist_vec_list[i] for i in index])

        self.min_distance = float(min(distance_list[i] for i in index)) if length > 0 else float('inf')
        self.sort_dist_all = sort_dist_all
        
        return sort_mu, sort_mu_pj, sort_sigma_k1, sort_sigma_k2, sort_distance





    def set_vel(self, action: np.ndarray):

        """
        Set the velocity of the robot

        Args:
            action: np.ndarray

        Returns:
            None
        """

        self.cur_vel_array = action

    def set_adjust_params(self, **kwargs):
        requested_neighbor_num = kwargs.get('neighbor_num', self.neighbor_num)
        if requested_neighbor_num != self.neighbor_num:
            raise ValueError(
                "neighbor_num is structural and cannot change after the "
                "CVXPY layer has been formulated"
            )
        ws = kwargs.get('ws', None)
        self.ws_pos   = kwargs.get('ws_pos',   ws if ws is not None else self.ws_pos)
        self.ws_theta = kwargs.get('ws_theta', ws if ws is not None else self.ws_theta)
        self.wu = kwargs.get('wu', self.wu)
        self.safety_distance = kwargs.get('safety_distance', self.safety_distance)
        self.ro_obs = kwargs.get('ro_obs', self.ro_obs)
        self.dist_horizon = kwargs.get('dist_horizon', self.dist_horizon)
        if 'desired_speed' in kwargs:
            self.desired_speed = kwargs['desired_speed']
            self.ipath.ref_speed = self.desired_speed

    def check_arrive(self, state):

        # Keep self.state in sync with the live state so any subsequent
        # update_ipath_from_current_state() rebuilds the ref path from the
        # current position (not the stale value left by the previous solver
        # update_nom_state call).
        self.state = state[0:3]

        if not self.arrive:
            self.arrive = self.ipath.check_arrive(state)
            if self.arrive:
                # Zero velocity immediately so other robots read correct neighbor state
                self.cur_vel_array = np.zeros_like(self.cur_vel_array)

        return self.arrive

    def variable_define(self):
        self.ego_variable_define()

    def parameter_define(self):
        self._ego_para_list = self.ego_parameter_define()
        self._extero_para_list = self.extero_parameter_define()
    
    def cost_define(self):
        self._ego_cost = self.ego_cost_define()
        
    def constraint_define(self):
        self._ego_const = self.ego_constraint_define()

    def ego_cost_define(self):
        '''
        Normalized ego cost function for trajectory tracking.

        DPP-safe formulation (see cost_normalization.md):
            a_pos   = sqrt(ws_pos   / pos_norm),  para_ref_pos   stores a_pos * ref_s[:2, :]
            a_theta = sqrt(ws_theta / theta_norm), para_ref_theta stores a_theta * ref_s[2:3, :]
            a_u     = sqrt(wu / u_norm),           para_ref_u     stores a_u * ref_us

            J = ||a_pos * S_pos - a_pos*ref_pos||² + ||a_theta * theta - a_theta*ref_theta||²
              + ||a_u * u - a_u*ref_u||²
              = ws_pos/pos_norm * ||S_pos - ref_pos||² + ws_theta/theta_norm * ||theta - ref_theta||²
              + wu/u_norm * ||u - ref_u||²

        sum_squares(scalar_param * var - matrix_param) is DPP-safe;
        scalar_param * sum_squares(var - matrix_param) is NOT DPP.
        '''
        diff_pos   = self.para_a_pos   * self.indep_s[:2, :] - self.para_ref_pos
        diff_theta = self.para_a_theta * self.indep_s[2:, :]  - self.para_ref_theta
        diff_u     = self.para_a_u * self.indep_u[:self.tracked_control_dim, :] - self.para_ref_u

        return cp.sum_squares(diff_pos) + cp.sum_squares(diff_theta) + cp.sum_squares(diff_u)

    def ego_constraint_define(self):
        kinematic_constraint = self.kinematic_constraint_define()
        bound_su_constraint = self.bound_su_constraints()

        return kinematic_constraint + bound_su_constraint

    def ego_parameter_define(self):

        '''
        ego_parameter for ego problem formulation
        '''

        self.kinematic_para_list = self.kinematic_parameter_define()
        self.weight_para_list = self.weight_parameter_define()
        self.combined_para_list = self.combined_parameter_define()

        return self.kinematic_para_list + self.weight_para_list + self.combined_para_list
    
    def generate_ego_para_value(self):

        nom_s_tensor = np_to_tensor(self.nom_s)
        nom_u_tensor = np_to_tensor(self.nom_u)

        a_pos   = float(np.sqrt(self.ws_pos   / self._pos_norm))
        a_theta = float(np.sqrt(self.ws_theta / self._theta_norm))
        a_u     = float(np.sqrt(self.wu / self._u_norm))

        # weight tensors: scalar scaling factors
        weight_tensor_list = [value_to_tensor(a_pos), value_to_tensor(a_theta), value_to_tensor(a_u)]

        # combined tensors: pre-scaled references (a * ref so that sum_squares(a*var - a*ref) = a²||var-ref||²)
        ref_pos_tensor   = np_to_tensor(a_pos   * self.ref_s[:2, :])
        ref_theta_tensor = np_to_tensor(a_theta * self.ref_s[2:3, :])
        ref_u = np.asarray(self.ref_us).reshape(self.tracked_control_dim, self.T)
        ref_u_tensor = np_to_tensor(a_u * ref_u)
        combined_tensor_list = [ref_pos_tensor, ref_theta_tensor, ref_u_tensor]

        kinematic_tensor_list = self.generate_kinematic_tensor(nom_s_tensor, nom_u_tensor)
        self.ego_tensor_list = kinematic_tensor_list + weight_tensor_list + combined_tensor_list

        return self.ego_tensor_list
    
    def extero_parameter_define(self):

        '''
        extero_parameter for distributed ego problem formulation
        '''

        self.para_mu = cp.Parameter((2, self.neighbor_num*self.T), name=self.name + '_para_mu', value=np.zeros((2, self.neighbor_num*self.T)))
        self.para_mu_pj = cp.Parameter((self.neighbor_num*self.T), name=self.name + '_para_mu_pj', value=np.zeros((self.neighbor_num*self.T)))
        self.para_sigma_k1_k2 = cp.Parameter((self.neighbor_num*self.T), name=self.name + '_para_sigma_k1_k2', value=np.zeros((self.neighbor_num*self.T))) # sigma_k1+sigma_k2
        self.para_safety_distance = cp.Parameter(name=self.name + '_para_safety_distance', value=self.safety_distance)

        return [self.para_mu, self.para_mu_pj, self.para_sigma_k1_k2, self.para_safety_distance]

    def generate_extero_para_value(self):

        mu_tensor = np_to_tensor(self.sort_mu)
        mu_pj_tensor = np_to_tensor(self.sort_mu_pj)
        sigma_k1_k2_tensor = np_to_tensor(self.sort_sigma_k1+self.sort_sigma_k2)
        safety_distance_tensor = value_to_tensor(self.safety_distance)

        return [mu_tensor, mu_pj_tensor, sigma_k1_k2_tensor, safety_distance_tensor]
    
    def kinematic_parameter_define(self):
        self.para_s = cp.Parameter((self.state_dim, self.T + 1), name=self.object.name + "_current_state")
        self.para_A = cp.Parameter((self.state_dim*self.T, self.state_dim), name=self.object.name + '_para_A')
        self.para_B = cp.Parameter((self.state_dim*self.T, self.control_dim), name=self.object.name + '_para_B')
        self.para_C = cp.Parameter((self.state_dim*self.T, 1), name=self.object.name + '_para_C')
        self.para_speed_bound = cp.Parameter((2, 1), name=self.object.name + '_para_speed_bound', value=self.speed_bound)
        self.para_acce_bound = cp.Parameter((2, 1), name=self.object.name + '_para_acce_bound', value=self.acce_bound)

        return [self.para_s, self.para_A, self.para_B, self.para_C, self.para_speed_bound, self.para_acce_bound]

    def weight_parameter_define(self):
        v_max = float(self.speed_bound[0, 0])
        w_max = float(self.speed_bound[1, 0])
        v_d   = self.desired_speed

        scale = self.dt**2 * self.T * (self.T + 1) * (2 * self.T + 1) / 6
        self._pos_norm   = (v_max + v_d)**2 * scale
        self._theta_norm = w_max**2 * scale
        if self.object.kinematics == "omni":
            max_control_error = np.abs(
                self.speed_bound[:self.tracked_control_dim, 0]
            ) + v_d
            self._u_norm = self.T * float(np.sum(max_control_error**2))
        else:
            self._u_norm = self.T * (v_max + v_d)**2

        self.para_a_pos   = cp.Parameter(nonneg=True, value=float(np.sqrt(self.ws_pos   / self._pos_norm)),   name=self.name + '_para_a_pos')
        self.para_a_theta = cp.Parameter(nonneg=True, value=float(np.sqrt(self.ws_theta / self._theta_norm)), name=self.name + '_para_a_theta')
        self.para_a_u     = cp.Parameter(nonneg=True, value=float(np.sqrt(self.wu / self._u_norm)),     name=self.name + '_para_a_u')

        return [self.para_a_pos, self.para_a_theta, self.para_a_u]

    def combined_parameter_define(self):
        self.para_ref_pos   = cp.Parameter((2, self.T + 1), name=self.object.name + '_para_ref_pos')
        self.para_ref_theta = cp.Parameter((1, self.T + 1), name=self.object.name + '_para_ref_theta')
        self.para_ref_u = cp.Parameter(
            (self.tracked_control_dim, self.T),
            name=self.object.name + '_para_ref_u',
            value=np.zeros((self.tracked_control_dim, self.T)),
        )

        return [self.para_ref_pos, self.para_ref_theta, self.para_ref_u]


    def kinematic_constraint_define(self):
        temp_list = []

        for t in range(self.T):
            A_t = self.para_A[t*self.state_dim:(t+1)*self.state_dim, :]
            B_t = self.para_B[t*self.state_dim:(t+1)*self.state_dim, :]
            C_t = self.para_C[t*self.state_dim:(t+1)*self.state_dim, :]
            
            temp_t = A_t @ self.indep_s[:, t:t+1] + B_t @ self.indep_u[:, t:t+1] + C_t
            temp_list.append(temp_t)
        
        temp = cp.hstack(temp_list)
        constraints = [self.indep_s[:, 1:] == temp]

        return constraints

    def bound_su_constraints(self):
        constraints = []

        constraints += [cp.abs(self.indep_u[:, 1:] - self.indep_u[:, :-1]) <= self.para_acce_bound] 
        constraints += [self.indep_u <= self.para_speed_bound]
        constraints += [self.indep_u >= -self.para_speed_bound]
        constraints += [self.indep_s[:, 0:1] == self.para_s[:, 0:1]]

        return constraints

    def ego_variable_define(self):

        '''
        ego_variable for ego problem formulation
        '''

        self.indep_s = cp.Variable((self.state_dim, self.T + 1), name=self.object.name + "_state")  # t0 - T
        self.indep_u = cp.Variable((self.control_dim, self.T), name=self.object.name + "_control")  # t0 - T-1

        return [self.indep_s, self.indep_u]

    def update_nom_state(self, state: np.ndarray):
        self.state = state
        self.nom_s, self.nom_u, self.ref_s, self.ref_us = self.ipath.generate_nom_ref_state(state, self.cur_vel_array, self.desired_speed)

    def generate_kinematic_tensor(self, nom_s_tensor, nom_u_tensor):
        
        '''
        Generate the kinematic tensor values for the ego problem from the agent state and velocity

        input tensor:
            nom_s_tensor: (state_dim, T+1)
            nom_u_tensor: (control_dim, T)
            ref_us_tensor: (1, T)
        
        '''

        kinematic_tensor_list = [nom_s_tensor]

        tensor_A_list = []
        tensor_B_list = []
        tensor_C_list = []

        for t in range(self.T):
            nom_st = nom_s_tensor[:, t:t+1]
            nom_ut = nom_u_tensor[:, t:t+1]

            if self.object.kinematics == 'acker':
                A, B, C = self.linear_ackermann_model(nom_st, nom_ut, self.dt, self.wheelbase)
            elif self.object.kinematics == 'diff':
                A, B, C = self.linear_diff_model(nom_st, nom_ut, self.dt)
            elif self.object.kinematics == 'omni':
                A, B, C = self.linear_omni_model(nom_st, nom_ut, self.dt)
            else:
                raise ValueError('kinematics currently only supports acker, diff, or omni')

            tensor_A_list.append(A)
            tensor_B_list.append(B)
            tensor_C_list.append(C)
        
        tensor_A = torch.vstack(tensor_A_list)
        tensor_B = torch.vstack(tensor_B_list)
        tensor_C = torch.vstack(tensor_C_list)

        kinematic_tensor_list += [tensor_A, tensor_B, tensor_C]

        speed_bound_tensor = np_to_tensor(self.speed_bound)
        acce_bound_tensor = np_to_tensor(self.acce_bound)

        kinematic_tensor_list += [speed_bound_tensor, acce_bound_tensor]

        return kinematic_tensor_list

    def linear_ackermann_model(self, nom_st, nom_ut, dt, L):
        
        phi = nom_st[2, 0]
        v, psi = nom_ut[0, 0], nom_ut[1, 0]

        A = torch.Tensor([ [1, 0, -v * dt * sin(phi)], [0, 1, v * dt * cos(phi)], [0, 0, 1] ])

        B = torch.Tensor([ [cos(phi)*dt, 0], [sin(phi)*dt, 0], 
                        [ tan(psi)*dt / L, v*dt/(L * (cos(psi))**2 ) ] ])

        C = torch.Tensor([ [ phi*v*sin(phi)*dt ], [ -phi*v*cos(phi)*dt ], 
                        [ -psi * v*dt / ( L * (cos(psi))**2) ]])
        

        return to_device(A), to_device(B), to_device(C)   
    

    def linear_diff_model(self, nom_state, nom_u, dt):
        
        phi = nom_state[2, 0]
        v = nom_u[0, 0]

        A = torch.Tensor([ [1, 0, -v * dt * sin(phi)], [0, 1, v * dt * cos(phi)], [0, 0, 1] ])

        B = torch.Tensor([ [cos(phi)*dt, 0], [sin(phi)*dt, 0], 
                        [ 0, dt ] ])

        C = torch.Tensor([ [ phi*v*sin(phi)*dt ], [ -phi*v*cos(phi)*dt ], 
                        [ 0 ]])
                
        return to_device(A), to_device(B), to_device(C)

    def linear_omni_model(self, nom_state, nom_u, dt):

        phi = nom_state[2, 0]
        v_forward, v_lateral = nom_u[0, 0], nom_u[1, 0]

        A = torch.Tensor(
            [
                [1, 0, (-v_forward * sin(phi) - v_lateral * cos(phi)) * dt],
                [0, 1, (v_forward * cos(phi) - v_lateral * sin(phi)) * dt],
                [0, 0, 1],
            ]
        )
        B = torch.Tensor(
            [
                [cos(phi) * dt, -sin(phi) * dt],
                [sin(phi) * dt, cos(phi) * dt],
                [0, 0],
            ]
        )
        C = torch.Tensor(
            [
                [(v_forward * sin(phi) + v_lateral * cos(phi)) * phi * dt],
                [(-v_forward * cos(phi) + v_lateral * sin(phi)) * phi * dt],
                [0],
            ]
        )

        return to_device(A), to_device(B), to_device(C)
    
    def update_ipath_from_current_state(self):
        # Skip regeneration when the robot has arrived. gctl's curve generator
        # divides by inter-waypoint distance and produces NaN when start ≈ goal,
        # which cascades into ref_s → para_ref_pos → CvxpyLayer A matrix and
        # crashes diffcp with "Found a NaN in A". Arrived robots don't need a
        # new path anyway — mpc_solver skips their QP solve entirely.
        if self.arrive:
            return
        self.ipath.update_initial_path_from_goal(self.state[0:3], self.goal_state)

    def reset(self, new_object=None):
        self.ipath.point_index = 0
        self.ipath.curve_index = 0
        self.ipath.arrive_flag = False
        self.cur_vel_array = np.zeros_like(self.cur_vel_array)
        self.arrive = False
        self.min_distance = float('inf')
        if new_object is not None:
            self.object = new_object

        # Resync state from the (possibly new) object so the next ipath rebuild
        # starts at the new episode's start position, not last episode's end.
        self.state = self.object.state[0:3]

    @property
    def cone_type(self):
        '''Resolve cone_type, falling back to shape-based inference if None.'''
        ct = self.object.info.cone_type
        if ct is not None:
            return ct
        if self.object.shape in ('polygon', 'rectangle'):
            return 'Rpositive'
        if self.object.shape == 'circle':
            return 'norm2'
        return ct

    def get_sigma(self, t, mu, k='k1'):

        if self.cone_type == 'Rpositive':
            number_edges = self.object.original_vertices.shape[1]
            H = self.support_H[:, t*number_edges:(t+1)*number_edges]

            if k == 'k1':
                sigma = np.max(-H.T @ mu)
            elif k == 'k2':
                sigma = np.max(H.T @ mu)
        elif self.cone_type == 'norm2':
            sigma = self.support_H[t]

        else:
            raise ValueError(f"Unsupported cone_type: {self.cone_type}")

        return sigma

    def get_sigma_k2(self, mu):
        pass

    
    @property
    def desired_velocity(self):
        return self.object.desired_velocity

    @property
    def state_dim(self):

        if self.object.kinematics == 'acker' or self.object.kinematics == 'diff':
            return 3
        else:
            return self.object.state_dim

    @property
    def tracked_control_dim(self):
        return 2 if self.object.kinematics == 'omni' else 1

    @property
    def goal_state(self):
        goal = np.asarray(self.object.goal).reshape(-1, 1)
        if goal.shape[0] >= 3:
            return goal[:3]
        theta = float(np.asarray(self.object.state).reshape(-1)[2])
        return np.vstack([goal[:2], [[theta]]])
    
    @property
    def control_dim(self):
        return self.object.vel_dim

    @property
    def ego_indep_list(self):
        return [self.indep_s, self.indep_u]

    @property
    def ego_para_list(self):
        return self._ego_para_list
    
    @property
    def extero_para_list(self):
        return self._extero_para_list
    
    @property
    def ego_cost(self):
        return self._ego_cost
    
    @property
    def ego_const(self):
        return self._ego_const

    @property
    def vertices(self):
        return self.object.original_vertices

    @property
    def geometry_H(self):
        '''
        return the support function H for the robot
        '''

        if self.cone_type == 'Rpositive':
            return self.object.original_vertices.T
        elif self.cone_type == 'norm2':
            return self.object.radius

    @property
    def support_H(self):
        
        if self.cone_type == 'Rpositive':
            ver = self.object.original_vertices.T
            ver_list = []

            for i in range(self.T):
                theta = self.nom_s[2, i + 1]
                R = np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]])
                ver_list.append(ver @ R.T)

            return np.vstack(ver_list).T

        elif self.cone_type == 'norm2':
            return self.object.radius * np.ones((self.T,))
        else:
            raise ValueError(f"Unsupported cone_type: {self.cone_type}")

    @property
    def name(self):
        return self.object.name

    @property
    def shape(self):
        return self.object.shape

    @property
    def wheelbase(self):
        return self.object.wheelbase

    @property
    def initial_path(self):
        return self.ipath.initial_path

    @property
    def geometry(self):
        return self.object.geometry

    @property
    def geometry_list(self):

        geometry_list = []

        for i in range(self.T):
            geo_trans = geometry_transform(self.object.original_geometry, self.nom_s[:, i + 1])
            shapely.prepare(geo_trans)
            geometry_list.append(geo_trans)

        return geometry_list
