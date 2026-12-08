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
#design paramters

#import phi from constants
import numpy as np
from src.simulation.constants import PHI_MAX

#define joint margin
JOINT_MARGIN = 0.999

#define min clearance for each structure type
CLEARANCE = {
    "A": 0.05,
    "B": 0.10,
    "C": 0.10,
    "D": 0.05
}

#define fraction of phi_max for centering bias
GAMMA = 0.5

#define centering gain
K_CENTER = 0.5

#define maximum bias fraction
#this is the maximum fraction of phi_max that the centering bias can contribute to the effective force. It is set to 0.2, meaning that the centering bias can contribute up to 20% of the maximum allowable force (phi_max) in the robot coordinates.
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
    #define a small margin to avoid hitting the limits exactly, which can cause issues with the robot's control system. The margin is set to 0.999, meaning that the joint limits will be slightly reduced to 99.9% of their original values.
    margin = 0.999

    q_min = limits.q_min
    q_max = limits.q_max
    qd_max = margin * limits.qd_max
    qdd_max = margin * limits.qdd_max

    #define position, velocity, and acceleration constraints
    lb_pos = q_min - q
    ub_pos = q_max - q
    lb_vel = -qd_max * dt
    ub_vel = qd_max * dt
    lb_acc = (qdot - qdd_max * dt) * dt
    ub_acc = (qdot + qdd_max * dt) * dt

    #near a travel limit, slow down so the joint can always stop before it
    v_stop_up = np.sqrt(2 * qdd_max * np.maximum(ub_pos, 0.0))
    v_stop_dn = np.sqrt(2 * qdd_max * np.maximum(-lb_pos, 0.0))
    ub_vel = np.minimum(ub_vel, np.maximum(v_stop_up - qdd_max * dt, 0.0) * dt)
    lb_vel = np.maximum(lb_vel, -np.maximum(v_stop_dn - qdd_max * dt, 0.0) * dt)

    #fiind the overall lower and upper bounds by taking the maximum of the lower bounds and the minimum of the upper bounds across all three types of constraints (position, velocity, and acceleration). 
    # This ensures that the joint increment dq satisfies all constraints simultaneously.
    lb = np.maximum.reduce([
        lb_pos, lb_vel, lb_acc
    ])

    ub = np.minimum.reduce([
        ub_pos, ub_vel, ub_acc
    ])

    #if the ranges still don't overlap, brake as hard as the acceleration limit allows
    bad = lb > ub
    if np.any(bad):
        dq = np.clip(np.where(ub < lb_acc, ub, lb), lb_acc, ub_acc)
        lb = np.where(bad, dq, lb)
        ub = np.where(bad, dq, ub)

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
    #initialize empty lists for the inequality constraints
    G = []
    h = []

    #iterate over each structure in the scene and compute the distance from the tool tip position p_R to the structure. If the distance is greater than the structure's d_range, we ignore it. 
    # Otherwise, we compute the gradient of the distance function at p_R and construct an inequality constraint that keeps the tool tip out of the structure. The constraint is of the form G_s dq <= h_s, where G_s is the negative gradient projected onto the 
    # Jacobian J_p, and h_s is a scaled version of the distance minus a minimum clearance based on the structure type. Finally, we return the stacked G and h arrays, or empty arrays if no structures are in range.
    for s in scene.structures:

        d = float(s.distance_at(p_R))

        #ignore structures that are out of range
        if d > s.d_range:
            continue

        grad = np.asarray(
            s.gradient_at(p_R)
        ).reshape(3)

        d_min = CLEARANCE[s.type]

        # construct the inequality constraint for this structure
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
