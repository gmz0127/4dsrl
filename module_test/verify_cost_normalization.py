"""
Verify that the normalization bounds for MPC ego cost terms are correct.

This script empirically searches for the maximum pos/theta/u errors by
sweeping over many extreme velocity inputs, then checks whether the
theoretical bounds contain all observed values.

Theoretical bounds (derived in comments):
  pos_norm   = 2 * (v_max + desired_speed)^2 * dt^2 * T(T+1)(2T+1) / 6
  theta_norm = (T+1) * pi^2
  u_norm     = T * (v_max + desired_speed)^2

Run:
    python module_test/verify_cost_normalization.py
"""

import numpy as np
from math import pi
from srl_mpc.core.initial_path import InitialPath


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
T             = 10
dt            = 0.1
v_max         = 2.0
w_max         = 3.14
desired_speed = 1.0

start = np.array([[0.0], [0.0], [0.0]])
goal  = np.array([[10.0], [0.0], [0.0]])

# ---------------------------------------------------------------------------
# Theoretical bounds
# ---------------------------------------------------------------------------
# Error at step t grows from 0 (same start) linearly with t:
#   pos error at step t   <=  (v_max + desired_speed) * t * dt
#   theta error at step t <=  w_max * t * dt   (WrapToPi makes it grow from 0)
#   u error per step      <=  v_max + desired_speed
#
# sum_squares over T+1 steps:
#   sum_{t=0}^{T} r^2 * (t*dt)^2  =  r^2 * dt^2 * T(T+1)(2T+1)/6
#
scale      = dt**2 * T * (T + 1) * (2 * T + 1) / 6
pos_norm   = (v_max + desired_speed)**2 * scale
theta_norm = w_max**2 * scale
u_norm     = T * (v_max + desired_speed)**2

print("=" * 60)
print("Theoretical normalization bounds")
print("=" * 60)
print(f"  scale      = dt^2*T(T+1)(2T+1)/6                         = {scale:.4f}")
print(f"  pos_norm   = (v_max+v_d)^2 * scale                       = {pos_norm:.4f}")
print(f"  theta_norm = w_max^2 * scale                              = {theta_norm:.4f}")
print(f"  u_norm     = T*(v_max+v_d)^2                              = {u_norm:.4f}")


# ---------------------------------------------------------------------------
# Mock robot
# ---------------------------------------------------------------------------
class MockRobotDiff:
    kinematics = "diff"
    wheelbase  = 0.3


def make_ipath():
    robot = MockRobotDiff()
    ipath = InitialPath(
        receding=T, step_time=dt, ref_speed=desired_speed,
        robot=robot, waypoints=[goal],
    )
    ipath.set_ipath_with_state(start)
    return ipath


# ---------------------------------------------------------------------------
# Sweep: sample many (v, w) combinations to find empirical maxima
# ---------------------------------------------------------------------------
v_samples = np.linspace(-v_max, v_max, 20)
w_samples = np.linspace(-w_max, w_max, 20)

max_pos_sq   = 0.0
max_theta_sq = 0.0
max_u_sq     = 0.0

worst_vel_pos   = None
worst_vel_theta = None

n_trials = 0

print("\nSweeping velocity combinations ...")

for v in v_samples:
    for w in w_samples:
        ipath = make_ipath()   # fresh ipath each trial

        cur_vel = np.zeros((2, T))
        cur_vel[0, :] = v
        cur_vel[1, :] = w

        nom_s, _, ref_s, _ = ipath.generate_nom_ref_state(start, cur_vel, desired_speed)

        pos_sq   = float(np.sum((nom_s[:2, :] - ref_s[:2, :]) ** 2))
        theta_sq = float(np.sum((nom_s[2,  :] - ref_s[2,  :]) ** 2))
        u_sq     = float(np.sum((cur_vel[0, :] - desired_speed) ** 2))

        if pos_sq > max_pos_sq:
            max_pos_sq = pos_sq
            worst_vel_pos = (v, w)
        if theta_sq > max_theta_sq:
            max_theta_sq = theta_sq
            worst_vel_theta = (v, w)
        if u_sq > max_u_sq:
            max_u_sq = u_sq

        n_trials += 1

print(f"  {n_trials} trials done.")


# ---------------------------------------------------------------------------
# Per-step breakdown for worst-case position
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Worst-case position error — per-step breakdown")
print("=" * 60)
v_wc, w_wc = worst_vel_pos
ipath = make_ipath()
cur_vel_wc = np.zeros((2, T))
cur_vel_wc[0, :] = v_wc
cur_vel_wc[1, :] = w_wc
nom_s, _, ref_s, _ = ipath.generate_nom_ref_state(start, cur_vel_wc, desired_speed)
print(f"  worst-case input: v={v_wc:.2f}  w={w_wc:.2f}")
print(f"  {'step':>4}  {'actual_err':>12}  {'bound':>12}  {'in range':>8}")
for t in range(T + 1):
    actual_t = float(np.linalg.norm(nom_s[:2, t] - ref_s[:2, t]))
    bound_t  = (v_max + desired_speed) * t * dt
    ok = "OK" if actual_t <= bound_t + 1e-6 else "VIOLATED"
    print(f"  {t:>4}  {actual_t:>12.4f}  {bound_t:>12.4f}  {ok:>8}")


# ---------------------------------------------------------------------------
# Per-step breakdown for worst-case heading
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Worst-case heading error — per-step breakdown")
print("=" * 60)
v_wt, w_wt = worst_vel_theta
ipath = make_ipath()
cur_vel_wt = np.zeros((2, T))
cur_vel_wt[0, :] = v_wt
cur_vel_wt[1, :] = w_wt
nom_t, _, ref_t, _ = ipath.generate_nom_ref_state(start, cur_vel_wt, desired_speed)
print(f"  worst-case input: v={v_wt:.2f}  w={w_wt:.2f}")
print(f"  {'step':>4}  {'actual_err':>12}  {'bound':>12}  {'in range':>8}")
for t in range(T + 1):
    actual_t = abs(float(nom_t[2, t] - ref_t[2, t]))
    bound_t  = pi
    ok = "OK" if actual_t <= bound_t + 1e-6 else "VIOLATED"
    print(f"  {t:>4}  {actual_t:>12.4f}  {bound_t:>12.4f}  {ok:>8}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Summary: empirical max vs theoretical bound")
print("=" * 60)
print(f"  {'term':>8}  {'empirical_max':>14}  {'bound':>12}  {'ratio':>8}  {'in [0,1]':>9}")
print(f"  {'pos':>8}  {max_pos_sq:>14.4f}  {pos_norm:>12.4f}  "
      f"{max_pos_sq/pos_norm:>8.4f}  {'YES' if max_pos_sq <= pos_norm + 1e-6 else 'NO':>9}")
print(f"  {'theta':>8}  {max_theta_sq:>14.4f}  {theta_norm:>12.4f}  "
      f"{max_theta_sq/theta_norm:>8.4f}  {'YES' if max_theta_sq <= theta_norm + 1e-6 else 'NO':>9}")
print(f"  {'u':>8}  {max_u_sq:>14.4f}  {u_norm:>12.4f}  "
      f"{max_u_sq/u_norm:>8.4f}  {'YES' if max_u_sq <= u_norm + 1e-6 else 'NO':>9}")

all_ok = (
    max_pos_sq   <= pos_norm   + 1e-6 and
    max_theta_sq <= theta_norm + 1e-6 and
    max_u_sq     <= u_norm     + 1e-6
)
print()
print("  Result:", "PASS — all terms normalizable to [0, 1]" if all_ok
      else "FAIL — bound(s) violated, check derivation")
