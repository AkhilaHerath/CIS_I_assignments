"""
YOUR CODE -- admittance control through the tube with SDF
virtual fixtures (assignment's "Cooperative control").

Goal: the surgeon's hand pushes the tool (the simulated force is mostly
downward with a slowly wobbling sideways part). The tip should move through
the tube quickly, stay as close as possible to the centerline, keep the tool
axis as close to vertical as possible, never enter a structure, obey v_safe
near each structure, and halt within 0.2 mm of the type-D stopper.

Per the assignment's "Cooperative control", the compliance law ignores tau and only uses the force, so
you formulate the problem in terms of the tip displacement dp_RT. The tool
may tilt slightly if the optimizer finds that helps.

Structure: desired_tip_motion() is the admittance law (gains.py + bias),
cooperative_step() solves one period's optimization problem with the
virtual fixtures. cooperative_control_mode() at the bottom (provided) is the
handout's CooperativeControlMode loop that calls them.
"""

import numpy as np

from data_types.nominal_types import Frame
from src.simulation.constants import PHI_MAX, STOP_DISTANCE
from src.tools.frames import frame_Rp, rot_log
from src.tools.solver import LsqProblem

from .gains import kappa_combined
from .jacobian import jacobian_RT
from .wrench import resolve_wrench_to_tool, wrench_in_robot_frame
from .virtual_fixtures import joint_motion_bounds, structure_constraints, centering_bias


def desired_tip_motion(phi_R, p_R, scene, dt, phi_max: float = PHI_MAX) -> np.ndarray:
    """
    The admittance law, robot coordinates.

    input:  phi_R -- hand force resolved at the tip, robot coordinates (N)
            p_R   -- tip position, robot coordinates;  scene -- the anatomy
            dt    -- controller period
    output: dp_desired (3,) -- the tip displacement you would like this period,
            before the virtual fixtures are applied: kappa(x) times (force + your
            centering bias), times dt. Make sure the bias can't push the speed
            over the limit your gains impose.
    """

    phi_R = np.asarray(phi_R).reshape(3)

    # Distances to anatomical structures
    distances = scene.distances(p_R)

    # Gain from Step 4
    kappa = kappa_combined(
        scene.structures,
        distances,
        phi_max
    )

    # Combine hand force and centering bias
    phi_bias = centering_bias(scene, p_R)

    phi_eff = phi_R + phi_bias

    # Saturate the effective force
    magnitude = np.linalg.norm(phi_eff)

    if magnitude > phi_max:
        phi_eff *= phi_max / magnitude

    # Desired displacement
    dp_desired = kappa * phi_eff * dt

    return dp_desired
    #raise NotImplementedError("TODO: desired_tip_motion")


def cooperative_step(state, F_RT: Frame, J_RT, scene, dp_desired, limits, dt) -> np.ndarray:
    """
    One period of Step 3 for cooperative control.

    input:  state -- RobotState;  F_RT, J_RT -- tool pose and body Jacobian
            scene -- anatomy;  dp_desired -- from desired_tip_motion (robot coordinates)
            limits, dt
    output: dq (6,)

    Things to put in the problem:
    * tip motion should match dp_desired -- note J_RT gives epsilon in TOOL
      coordinates; rotate by R_RT to get robot coordinates,
    * the tool axis should stay vertical (the angle between R_RT z and z small),
    * structure_constraints() and joint_motion_bounds(),
    * a fallback if the solver reports failure (what is a safe command then?).
    """
    R_RT, p_R = frame_Rp(F_RT)

    #transform the jacobian to tool coordinates
    J_p = R_RT @ J_RT[3:,:] 
    J_w =  R_RT @ J_RT[:3,:]  

    #orientation correction
    z_tool = R_RT[:, 2]
    z_desired = np.array([0., 0., 1.])

    e_alpha = np.cross(z_tool, z_desired)

    P = np.eye(3) - np.outer(z_tool, z_tool)

    k_alpha = 2.0
    w_alpha = 100.0
    w_reg = 1e-4

    d_alpha = k_alpha * e_alpha * dt

     # Mechanical constraints
    lb, ub = joint_motion_bounds(state.q,state.qdot,limits, dt)

    # Anatomical constraints
    G, h = structure_constraints(scene, p_R, J_p)

    # Initialize optimization
    prob = LsqProblem(6)

    # Objective 1: follow desired tip motion
    prob.add_objective(
        J_p,
        dp_desired,
        weight=1.0,
        name="Tip motion"
    )

    # Objective 2: maintain vertical orientation
    prob.add_objective(
        P @ J_w,
        d_alpha,
        weight=w_alpha,
        name="Orientation"
    )

    # Objective 3: regularization
    prob.add_objective(
        np.eye(6),
        np.zeros(6),
        weight=w_reg,
        name="Regularization"
    )

    # Apply constraints
    if G.shape[0] > 0:
        prob.add_inequality(G, h)

    prob.set_bounds(lb, ub)

    # Solve
    result = prob.solve()

    if result.success:
        return result.x

    # Attempt minimum-motion feasible fallback
    fallback = LsqProblem(6)

    fallback.add_objective(
        np.eye(6),
        np.zeros(6)
    )

    fallback.set_bounds(lb, ub)

    if G.shape[0] > 0:
        fallback.add_inequality(G, h)

    result = fallback.solve()

    if result.success:
        return result.x

    raise RuntimeError(
        "No feasible cooperative motion"
    )


   # raise NotImplementedError("TODO: cooperative_step")


# =====================================================================
# PROVIDED -- the CooperativeControlMode loop from the handout. You should
# not need to change it; it calls the functions above.
# =====================================================================

def cooperative_control_mode(robot, scene, log=None, stop_distance: float = STOP_DISTANCE,
                             max_time: float = 300.0) -> float:
    """
    CooperativeControlMode(F_WT): compliant motion of the tool tip under the
    hand force, subject to the SDF virtual fixtures, until the tip is within
    stop_distance of the type-D stopper. Returns the final stopper distance.
    """
    dt, limits = robot.dt, robot.limits
    k_stop = scene.stopper_index
    t0 = robot.read_state().t

    def record(state):
        F_RT = robot.tool_pose(state.q)
        d = scene.distances(F_RT.p.vec.ravel())
        if log is not None:
            log.record(state.t, state.q, state.qdot, F_RT, distances=d, phase="cooperative", rc=robot.last_rc)
        return F_RT, d

    while True:
        state = robot.read_state()
        F_RT, d = record(state)
        R_RT, p_RT = frame_Rp(F_RT)
        if d[k_stop] <= stop_distance:
            robot.halt(on_step=lambda: record(robot.read_state()))
            return float(scene.distances(robot.tool_pose(robot.read_state().q).p.vec.ravel())[k_stop])
        if state.t - t0 > max_time:
            raise RuntimeError(f"cooperative_control_mode: stopper not reached after {max_time} s "
                               f"(distance {d[k_stop]:.3f} mm)")
        J_RT = jacobian_RT(state.q, robot.F_WT)
        zeta_T = resolve_wrench_to_tool(state.zeta_W, robot.F_WT)
        zeta_RT = wrench_in_robot_frame(zeta_T, R_RT)
        dp_desired = desired_tip_motion(zeta_RT[3:], p_RT, scene, dt)
        dq = cooperative_step(state, F_RT, J_RT, scene, dp_desired, limits, dt)
        robot.send_command(dq / dt)
