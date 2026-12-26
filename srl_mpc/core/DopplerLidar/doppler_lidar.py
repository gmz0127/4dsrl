import irsim
from pathlib import Path
import os
import sys
import numpy as np
import threading
import torch
import sys
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d_kalmannet.predictor import KalmanPredictor

# Get the directory of 4DSRL
ROOT_PATH = Path(__file__).resolve().parent.parent.parent

class DPLIDAR:
    def __init__(self, robot, horizon, dt):
        " The element of Enviroment"
        self.robot = robot
        if not getattr(self.robot, "sensors", None):
            raise ValueError(
                "DPLIDAR: robot has no sensor; add an fmcw_lidar2d to its env.yaml"
            )

        self.s2r_offset = self.robot.sensors[0].get_offset()

        " Obstacle infomation "
        self.obstacles_list = []
        self.obstacles_vel = np.empty((0, 6))
        self.last_obstacle_vel = []
        self.valid_obs = []

        " Doppler Lidar "
        self.doppler_points_buffer_raw = None
        # shape:N*3--->(x,y,z)
        self.doppler_points_buffer_world = np.empty((0, 3))
        # shape:N--->(radial_vel)
        self.radial_vel = np.empty((0,))
        # shape:Nx4-->(x,y,z,radial_vel)
        self.dpoint_info = np.empty((0, 4))


        # Process Safety
        self._sensor_lock = threading.Lock()
        self._obstacles_lock = threading.Lock()

        """D-KalmanNet Predictor"""
        self.obs_pre_horizon = horizon
        self.dt = dt
        self.predictor = KalmanPredictor(horizon=self.obs_pre_horizon, dt=self.dt, gpu_id=0)
        self.predicted_tra = []

    def _update_lidar_datas(self, lidar_msg):
        with self._sensor_lock:
            self.doppler_points_buffer_raw = lidar_msg
        self.get_valid_pointcloud()

    def _transform(self, points_xy, x, y, theta):
        points_xy = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        x = float(np.ravel(x)[0])
        y = float(np.ravel(y)[0])
        theta = float(np.ravel(theta)[0])
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        return points_xy @ R.T + np.array([x, y])

    def get_valid_pointcloud(self):
        """Obtain valid point clouds and their coordinates in the world coordinate system"""
        # valid_mask: boolean mask,Only have two element:True or False;So this list's length = beam num
        if self.doppler_points_buffer_raw is None:
            self.doppler_points_buffer_world = np.empty((0, 3))
            self.radial_vel = np.empty((0,))
            self.dpoint_info = np.empty((0, 4))
            return np.empty((0, 3)), np.empty((0,))

        valid_mask = np.asarray(self.doppler_points_buffer_raw["valid"], dtype=bool).ravel()
        if not np.any(valid_mask):
            self.doppler_points_buffer_world = np.empty((0, 3))
            self.radial_vel = np.empty((0,))
            self.dpoint_info = np.empty((0, 4))
            return np.empty((0, 3)), np.empty((0,))

        # Get the range and radical_velocity of each point(valid)
        # shape is (N, 1)
        ranges = np.asarray(self.doppler_points_buffer_raw["ranges"]).ravel()[valid_mask]
        radial_vel = np.asarray(self.doppler_points_buffer_raw["radial_velocity"]).ravel()[valid_mask]

        # Caculate each beam's angle
        all_angles = self.doppler_points_buffer_raw["angle_min"] + np.arange(valid_mask.size) * self.doppler_points_buffer_raw["angle_increment"]
        angles = all_angles[valid_mask]

        # Caculate the coordinates of each point cloud
        p_x_sensor = ranges * np.cos(angles)
        p_y_sensor = ranges * np.sin(angles)
        offset_x, offset_y, offset_theta = self.s2r_offset[0], self.s2r_offset[1], self.s2r_offset[2]

        # Robot body coordinate system
        # robot.state.shape is (3, 1)
        r_x, r_y, r_yaw = self.robot.state[0, 0], self.robot.state[1, 0], self.robot.state[2, 0]

        p_s = np.column_stack((p_x_sensor, p_y_sensor))
        p_r = self._transform(p_s, offset_x, offset_y, offset_theta)

        # World coordinate system
        p_w = self._transform(p_r, r_x, r_y, r_yaw)
        p_z_w = np.zeros_like(p_x_sensor)
        point_world = np.column_stack((p_w, p_z_w))

        self.doppler_points_buffer_world = point_world.reshape(-1, 3)
        self.radial_vel = np.asarray(radial_vel, dtype=float).reshape(-1)
        self.dpoint_info = np.column_stack((point_world, radial_vel)).reshape(-1, 4)

    def _update_obstacles_info(self, obstacles_list):
        with self._obstacles_lock:
            self.obstacles_list = obstacles_list

    def dpkalmannet_pre(self, robot, obstacles_list, lidar_msg):
        #print(f"offset:[{self.s2r_offset[0]},{self.s2r_offset[1]}, {self.s2r_offset[2]}]")
        # Update robot state
        self.robot = robot
        # Update lidar observation
        self._update_lidar_datas(lidar_msg)
        # Update obstacles info
        self._update_obstacles_info(obstacles_list)

        # Get Doppler LiDAR points associated with each detected obstacle
        self.find_points_in_obstacle()

        observation_state = self.obs_state_format_dkalman()
        if len(observation_state) > 0:
            self.dkalmannet_predictor(observation_state)
        else:
            self.predicted_tra = []

        all_obs_tra = [None] * len(obstacles_list)
        k = 0
        for i, ok in enumerate(self.valid_obs):
            if ok and k < len(self.predicted_tra):
                all_obs_tra[i] = self.predicted_tra[k]
                k += 1

        # Clear per-step buffers
        self.obstacles_vel = np.empty((0, 6))
        self.valid_obs = []

        return all_obs_tra

    def dkalmannet_predictor(self, observation_state):
        if len(observation_state) == 0:
            self.predicted_tra = []
            return
        obstacles_state_ts = torch.tensor(observation_state, dtype=torch.float32)
        self.predicted_tra = self.predictor(obstacles_state_ts)

    def obs_state_format_dkalman(self):
        if len(self.obstacles_vel) == 0:
            return np.empty((0, 6))

        pos_x = self.obstacles_vel[:, 0]
        pos_y = self.obstacles_vel[:, 1]
        vx = self.obstacles_vel[:, 3]
        vy = self.obstacles_vel[:, 4]
        zeros = np.zeros_like(pos_x)

        observation_state = np.column_stack((pos_x, vx, zeros, pos_y, vy, zeros))

        return observation_state

    def find_points_in_obstacle(self):
        """Get Doppler LiDAR points associated with each detected obstacle using vectorized operations"""
        with self._obstacles_lock:
            obstacles_list = self.obstacles_list.copy()
        with self._sensor_lock:
            points_pose = np.asarray(self.doppler_points_buffer_world, dtype=float).reshape(-1, 3)
            point_radial_vel = np.asarray(self.radial_vel, dtype=float).reshape(-1)

        #print(f'obstacle num: {len(obstacles_list)}')
        obs_vel = []
        valid_obs = []
        for obs in obstacles_list:
            obs_vx, obs_vy = np.asarray(obs.velocity_xy, dtype=float).reshape(-1)[:2]
            obs_yaw = np.arctan2(obs_vy, obs_vx)
            obs_pos = np.asarray(obs.state, dtype=float).reshape(-1)[:3].copy()
            if obs_pos.shape[0] < 3:
                obs_pos = np.array([obs_pos[0], obs_pos[1], 0.0], dtype=float)

            diff_pos = points_pose - obs_pos

            if obs.shape == "circle":
                result_pose, result_vel = self._radius_masked(
                    obs.radius, diff_pos, points_pose, point_radial_vel
                )
            elif obs.shape == "rectangle":
                result_pose, result_vel = self._rectangle_masked(
                    obs.width, obs.length, diff_pos, obs_yaw,
                    points_pose, point_radial_vel,
                )
            else:
                vertices = np.asarray(obs.vertices.T, dtype=float)
                result_pose, result_vel = self._heterogeneous_maskd(
                    points_pose, point_radial_vel, vertices
                )

            if len(result_pose) == 0:
                valid_obs.append(False)
                continue

            valid_obs.append(True)
            linear_x, linear_y, linear_std = self.radial_to_linear(
                result_pose, result_vel, obs
            )
            obs_vel.append([
                float(obs_pos[0]), float(obs_pos[1]), float(obs_pos[2]),
                float(linear_x), float(linear_y), float(linear_std),
            ])

        self.obstacles_vel = (
            np.asarray(obs_vel, dtype=float).reshape(-1, 6)
            if obs_vel else np.empty((0, 6))
        )
        self.valid_obs = valid_obs

    def _radius_masked(self, radius, diff_pos, point_pose, point_radial_vel):
        point_pose = np.asarray(point_pose, dtype=float).reshape(-1, 3)
        point_radial_vel = np.asarray(point_radial_vel, dtype=float).reshape(-1)
        diff_pos = np.asarray(diff_pos, dtype=float)
        if diff_pos.ndim == 1:
            diff_pos = diff_pos.reshape(-1, 3)
        diff_pos = diff_pos[:, :2]          # keep x/y, drop the z column

        point2obs_dis = np.linalg.norm(diff_pos, axis=1)
        mask = np.asarray(point2obs_dis < radius + 0.01, dtype=bool).reshape(-1)
        return point_pose[mask], point_radial_vel[mask]

    def _rectangle_masked(self, width, length, diff_pos, obs_yaw, point_pose, point_radial_vel):
        point_pose = np.asarray(point_pose, dtype=float).reshape(-1, 3)
        point_radial_vel = np.asarray(point_radial_vel, dtype=float).reshape(-1)
        diff_pos = np.asarray(diff_pos, dtype=float)
        if diff_pos.ndim == 1:
            diff_pos = diff_pos.reshape(-1, 3)
        diff_pos = diff_pos[:, :2]          # keep x/y, drop the z column

        dx = diff_pos[:, 0]
        dy = diff_pos[:, 1]
        c, s = np.cos(obs_yaw), np.sin(obs_yaw)

        local_x = dx * c + dy * s
        local_y = -dx * s + dy * c

        half_length = length / 2.0 + 0.01
        half_width = width / 2.0 + 0.01

        mask = np.asarray(
            (np.abs(local_x) < half_length) & (np.abs(local_y) < half_width),
            dtype=bool,
        ).reshape(-1)

        return point_pose[mask], point_radial_vel[mask]

    def _heterogeneous_maskd(
            self,
            points: list,
            points_vel: list,
            polygons: list,
            include_boundary: bool = True,
            eps: float = 1e-3
    ):
        """ Ray Casting Method:Extract the data located within the multi-shaped area """

        points = np.asarray(points, dtype=float).reshape(-1, 3)
        points_vel = np.asarray(points_vel, dtype=float).reshape(-1)

        if len(points) == 0 or len(polygons) == 0:
            return np.empty((0, 3), dtype=points.dtype), np.empty((0,), dtype=points_vel.dtype)

        xy = points[:, :2]

        inside_any = np.zeros(len(points), dtype=bool)

        polygon = np.asarray(polygons, dtype=float)

        if polygon.ndim != 2 or polygon.shape[1] != 2:
            raise ValueError("polygon must be a maxtrix of K×2 ")

        if np.allclose(polygon[0], polygon[-1]):
            polygon = polygon[:-1]

        x = xy[:, 0]
        y = xy[:, 1]

        inside = np.zeros(len(points), dtype=bool)
        on_boundary = np.zeros(len(points), dtype=bool)

        # Get vertices of polygon
        x1 = polygon[:, 0]
        y1 = polygon[:, 1]

        # Get next vertices
        x2 = np.roll(x1, -1)
        y2 = np.roll(y1, -1)

        for i in range(len(polygon)):
            xi, yi = x1[i], y1[i]
            xj, yj = x2[i], y2[i]

            # The difference in coordinates of the two vertices
            dx = xj - xi
            dy = yj - yi

            # Determine whether the vertex lies on the boundary.
            cross = (x - xi) * dy - (y - yi) * dx
            on_segment = (
                    (np.abs(cross) <= eps * max(1.0, abs(dx), abs(dy)))
                    & (x >= min(xi, xj) - eps)
                    & (x <= max(xi, xj) + eps)
                    & (y >= min(yi, yj) - eps)
                    & (y <= max(yi, yj) + eps)
            )
            on_boundary |= on_segment

            # Determine whether it is within the boundary range of the y-coordinate and the x-coordinate
            intersect_y = ((yi > y) != (yj > y))
            x_intersect = (
                    xi + (y - yi) * (xj - xi) / (yj - yi + 1e-30)
            )
            intersect_x = x < x_intersect

            inside ^= (intersect_y & intersect_x)

        if include_boundary:
            inside |= on_boundary

        inside_any |= inside

        return points[inside_any], points_vel[inside_any]


    def radial_to_linear(self, target_points, target_radial_vel, obs):
        """Doppler velocity rectification"""
        target_points = np.asarray(target_points, dtype=float).reshape(-1, 3)
        target_radial_vel = np.asarray(target_radial_vel, dtype=float).reshape(-1)

        ego_pose = np.array([self.robot.state[0][0], self.robot.state[1][0], 0.0], dtype=float)
        obs_vx, obs_vy = np.asarray(obs.velocity_xy, dtype=float).reshape(-1)[:2]
        speed_obs = np.hypot(obs_vx, obs_vy)
        obs_pose = np.asarray(obs.state, dtype=float).reshape(-1)[:2]

        if speed_obs < 1e-3:
            return 0.0, 0.0, float('inf')

        v_dir = np.array([obs_vx / speed_obs, obs_vy / speed_obs, 0]).ravel()[:3]

        lidar_pose = (ego_pose + np.array(self.s2r_offset)).reshape(-1, 3)

        e2o_vec = ego_pose[:2] - obs_pose
        e2o_norm = np.linalg.norm(e2o_vec)
        if e2o_norm < 1e-3:
            return 0.0, 0.0, float('inf')
        e2o_unit = np.asarray(e2o_vec / e2o_norm, dtype=float).ravel()[:2]

        # Calculate the cosine of the angle between the direction of the car and the obstacle
        cos_varpi = float(np.clip(np.dot(e2o_unit, v_dir[:2]), -1.0, 1.0))
        if abs(cos_varpi) < 1e-3:
            return 0.0, 0.0, float('inf')

        # Calculate the distance between the point cloud and the lidar
        l2p_x = (target_points[:, 0] - float(lidar_pose[0, 0])).reshape(-1)
        l2p_y = (target_points[:, 1] - float(lidar_pose[0, 1])).reshape(-1)
        l2p_z = (target_points[:, 2] - float(lidar_pose[0, 2])).reshape(-1)
        l2p_norms = np.hypot(l2p_x, l2p_y)

        # Filter the near point and outliers
        initial_valid_mask = (
                (l2p_norms >= 1e-3) &
                (np.abs(target_radial_vel) <= 90.0)
        )
        masked = self._apply_mask(initial_valid_mask, l2p_x, l2p_y, l2p_z, l2p_norms, target_radial_vel)
        if masked is None:
            return 0.0, 0.0, float('inf')
        l2p_x, l2p_y, l2p_z, l2p_norms, correct_rvel= masked

        # Radial unit vector of point cloud
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_norm = 1.0 / l2p_norms
            l2p_unit_x = l2p_x * inv_norm
            l2p_unit_y = l2p_y * inv_norm
            l2p_unit_z = l2p_z * inv_norm
        l2p_projected_norms = np.hypot(l2p_unit_x, l2p_unit_y)

        with np.errstate(divide='ignore', invalid='ignore'):
            inv_proj_norm = 1.0 / l2p_projected_norms
            l2p_projected_unit_x = l2p_unit_x * inv_proj_norm
            l2p_projected_unit_y = l2p_unit_y * inv_proj_norm

        # Calculate the cosine between the point cloud radial vector and the obstacle orientation
        cos_iotas = np.clip(
            l2p_projected_unit_x * v_dir[0] + l2p_projected_unit_y * v_dir[1],
            -1.0,
            1.0
        )
        # Filter the point cloud that is perpendicular to the direction of the obstacle's movement along the radial direction
        geometric_valid_mask = (
                (l2p_projected_norms >= 1e-3) &
                np.isfinite(l2p_projected_unit_x) &
                np.isfinite(l2p_projected_unit_y) &
                np.isfinite(l2p_unit_z) &
                (np.abs(cos_iotas) >= 0.01)
        )
        masked = self._apply_mask(geometric_valid_mask, cos_iotas, correct_rvel)
        if masked is None:
            return 0.0, 0.0, float('inf')
        cos_iotas, correct_rvel = masked

        # Calculate the radial velocity when hitting the center of the obstacle
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            radial_estimates = correct_rvel * cos_varpi / cos_iotas

        final_valid_mask = (
                np.isfinite(radial_estimates) &
                (np.abs(radial_estimates) <= 100.0)
        )
        masked = self._apply_mask(final_valid_mask, radial_estimates)
        if masked is None:
            return 0.0, 0.0, float('inf')
        radial_estimates = masked[0]

        # Traslate the radial vel to linear vel of the obstacle
        if len(radial_estimates) >= 3:
            clipped_estimates = np.clip(radial_estimates, -50.0, 50.0)
            with np.errstate(over='ignore', invalid='ignore'):
                estimate_variance = float(np.std(clipped_estimates))
            if not np.isfinite(estimate_variance):
                estimate_variance = float('inf')
        else:
            estimate_variance = float('inf')

        with np.errstate(over='ignore', invalid='ignore'):
            avg_radial_magnitude = float(np.median(radial_estimates))

        max_reasonable_velocity = 50.0
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            linear_estimate_magnitude = avg_radial_magnitude / cos_varpi

        linear_estimate_magnitude = np.clip(linear_estimate_magnitude,
                                            -max_reasonable_velocity,
                                            max_reasonable_velocity)

        with np.errstate(over='ignore', invalid='ignore'):
            v_x = linear_estimate_magnitude * v_dir[0]
            v_y = linear_estimate_magnitude * v_dir[1]

        if not np.all(np.isfinite([avg_radial_magnitude, linear_estimate_magnitude, v_x, v_y])):
            return 0.0, 0.0, float('inf')

        if abs(v_x) > 0.1 or abs(v_y) > 0.1:
            return float(v_x), float(v_y), estimate_variance
        else:
            return 0.0, 0.0, estimate_variance

    def _apply_mask(self, mask, *arrays):
        """Apply a boolean mask to aligned arrays; return None if empty."""
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.size == 0 or not np.any(mask):
            return None

        out = []
        for arr in arrays:
            arr = np.asarray(arr)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if arr.shape[0] != mask.size:
                raise ValueError(
                    f"_apply_mask: mask size {mask.size} != array leading "
                    f"dim {arr.shape[0]} (array shape {arr.shape})"
                )
            out.append(arr[mask])
        return tuple(out)
