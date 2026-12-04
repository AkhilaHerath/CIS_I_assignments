"""
YOUR CODE -- constraints and bias terms for the Step 3 optimization problem.

Every period the controller solves for the joint increment dq (6 unknowns):

    dq = argmin  sum_i w_i || A_i dq - b_i ||^2
         s.t.    G dq <= h          (e.g. virtual fixtures)
                 lb <= dq <= ub     (joint limits)

This module builds the G/h and lb/ub pieces and the centering bias. The
objective terms are put together in approach.py and cooperative.py.
"""

import numpy as np

# TODO: your design parameters (minimum clearances, gains, ...) go here
# Design parameters

import numpy as np
from src.simulation.constants import PHI_MAX

JOINT_MARGIN = 0.999

# Minimum clearance for each structure type (mm)
CLEARANCE = {
    "A": 0.05,
    "B": 0.10,
    "C": 0.10,
    "D": 0.05
}

# Fraction of available clearance used per iteration
GAMMA = 0.5

# Centering force gain (N/mm)
K_CENTER = 0.5

# Maximum bias force as a fraction of phi_max
BIAS_FRACTION = 0.2

K_CENTER = 0.5
BIAS_FRACTION = 0.2
BIAS_MAX = BIAS_FRACTION * PHI_MAX
def joint_motion_bounds(q, qdot, limits, dt):
    """
    Box constraints on the joint increment for one period.

    input:  q, qdot -- current joint positions / velocities (from ReadState)
            limits  -- JointLimits(q_min, q_max, qd_max, qdd_max)
            dt      -- controller period (s)
    output: (lb, ub), each shape (6,), so that lb <= dq <= ub keeps
              q_min <= q + dq <= q_max,
              |dq / dt| <= qd_max,
              |dq / dt - qdot| <= qdd_max dt
    Think about: what if these windows don't overlap? (lb must be <= ub.)
    A little margin below the exact limits avoids round-off tripping the robot's rc flags.
    """
     # Small margin to avoid numerical limit violations
    margin = 0.999

    q_min = limits.q_min
    q_max = limits.q_max
    qd_max = margin * limits.qd_max
    qdd_max = margin * limits.qdd_max

    # Position constraints
    lb_pos = q_min - q
    ub_pos = q_max - q

    # Velocity constraints
    lb_vel = -qd_max * dt
    ub_vel = qd_max * dt

    # Acceleration constraints
    lb_acc = (qdot - qdd_max * dt) * dt
    ub_acc = (qdot + qdd_max * dt) * dt

    # Intersection of constraints
    lb = np.maximum.reduce([
        lb_pos, lb_vel, lb_acc
    ])

    ub = np.minimum.reduce([
        ub_pos, ub_vel, ub_acc
    ])

    if np.any(lb > ub):
        raise ValueError("Joint motion bounds are infeasible")

    return lb, ub

    #raise NotImplementedError("TODO: joint_motion_bounds")


def structure_constraints(scene, p_R, J_p):
    """
    Linearized SDF virtual fixtures.

    input:  scene -- Scene (iterate scene.structures; each has distance_at(p_R),
                     gradient_at(p_R) in robot coordinates, d_range, type, ...)
            p_R   -- tool tip position, robot coordinates (3,)
            J_p   -- 3x6 matrix, tip displacement in robot coordinates per dq
    output: (G, h) with G of shape (m, 6) so that G dq <= h keeps the tip out of
            every structure within d_range. To first order
                D_S(p + dp) ~= D_S(p) + grad D_S . dp
            Decide how much clearance to keep from each structure type, and how
            fast the tip may use up the clearance it has.
            Return np.zeros((0, 6)), np.zeros(0) if no structure is in range.
    """
    G = []
    h = []

    for s in scene.structures:

        d = float(s.distance_at(p_R))

        # Ignore distant structures
        if d > s.d_range:
            continue

        grad = np.asarray(
            s.gradient_at(p_R)
        ).reshape(3)

        d_min = CLEARANCE[s.type]

        # Construct inequality constraint
        G_s = -grad @ J_p
        h_s = GAMMA * (d - d_min)

        G.append(G_s)
        h.append(h_s)

    if len(G) == 0:
        return np.zeros((0, 6)), np.zeros(0)

    return np.vstack(G), np.asarray(h)
    #raise NotImplementedError("TODO: structure_constraints")


def centering_bias(scene, p_R) -> np.ndarray:
    """
    input:  scene, p_R -- as above
    output: a bias "force" (N, robot coordinates, shape (3,)) that pulls the tip
            toward the tube's centerline (scene.to_tube(p_R) gives tube coordinates;
            the tube axis is the tube z axis). It is added to the hand force in
            the admittance law, so keep it well below phi_max or it will fight the user.
    """
    p_tube = np.asarray(scene.to_tube(p_R)).reshape(3)

    #radial distance from the tube centerline
    error = np.array([p_tube[0],p_tube[1], 0.0]) 

    # proportional restoring force
    phi_bias = -K_CENTER * error
    magnitude = np.linalg.norm(phi_bias)

    if magnitude > BIAS_MAX:
        phi_bias *= BIAS_MAX / magnitude

    #rotate to robot coordinates
    R_Rtube = scene.F_tube.R.matrix

    return R_Rtube @ phi_bias

    #raise NotImplementedError("TODO: centering_bias")
