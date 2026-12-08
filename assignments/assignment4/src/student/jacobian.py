"""
YOUR CODE -- robot Jacobians.

Handout convention:
    F(q + dq) = F(q) dF,   dF ~= [I + sk(alpha), epsilon],   eta = [alpha; epsilon] = J(q) dq

so J is the *body* Jacobian: alpha and epsilon are expressed in the coordinates
of the moving frame itself (F_RW for J_RW, F_RT for J_RT). Rows 0-2 are alpha,
rows 3-5 are epsilon; column k is joint k+1.

Robot (handout "Robot Kinematics"):
    F_RW(q) = F_c(q1, q2, q3) F_cw F_w(q4, q5, q6) F_we
    F_c = translation q1 x + q2 y + q3 z,   F_cw = [I, (500, 0, 0)]
    F_w = Rx(q4) Ry(q5) Rz(q6),             F_we = [I, (100, 0, 0)]

Hints:
* For a prismatic joint the tip moves along d_k (robot coordinates) and does not rotate.
* For a revolute joint with axis omega_k (robot coordinates) through the wrist
  center, the origin of F_RW moves by omega_k x (lever arm). Remember the
  intermediate rotations when expressing omega_5 and omega_6 in robot coordinates.
* Convert the robot-coordinate motions to body coordinates with R_RW^T.
* Check your answer numerically: tools.pose_error_body(F(q), F(q + h e_k)) / h
  should match column k for small h (tests/test_student.py does exactly this).

You may ask an AI system to help write these, provided you cite the prompt you
used and check the result (handout).
"""

import numpy as np

from src.tools.frames import skew, frame_Rp

import numpy as np


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)

    return np.array([
        [1, 0,  0],
        [0, c, -s],
        [0, s,  c]
    ])


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)

    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c]
    ])


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)

    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])

def forward_kinematics(q):

    F_c = np.eye(4)
    F_c[:3, 3] = q[:3]

    F_cw = np.eye(4)
    F_cw[:3, 3] = [500, 0, 0]

    F_w = np.eye(4)
    F_w[:3, :3] = (
        rot_x(q[3]) @
        rot_y(q[4]) @
        rot_z(q[5])
    )

    F_we = np.eye(4)
    F_we[:3, 3] = [100, 0, 0]

    return F_c @ F_cw @ F_w @ F_we

def derivative_fk(q, i, h=1e-6):

    q = np.asarray(q, dtype=float)

    e = np.zeros(6)
    e[i] = 1

    F_plus = forward_kinematics(q + h * e)
    F_minus = forward_kinematics(q - h * e)

    dF = (F_plus - F_minus) / (2 * h)

    return dF

def jacobian_RW(q) -> np.ndarray:
    """
    input:  q -- 6 joint values (mm, mm, mm, rad, rad, rad)
    output: 6x6 body Jacobian of F_RW(q), rows [alpha; epsilon]
    """
    J_RW = np.zeros((6, 6))

    F_RW = forward_kinematics(q)
    F_inv = np.linalg.inv(F_RW)

    for i in range(6):

        # take the derivative of the forward kinematics with respect to joint i
        dF = derivative_fk(q, i)

        #represent the derivative in the body frame
        J_hat = F_inv @ dF

        #extract the angular component
        J_RW[:3, i] = [
            J_hat[2, 1],
            J_hat[0, 2],
            J_hat[1, 0]
        ]

        #extract the translational component
        J_RW[3:, i] = J_hat[:3, 3]

    return J_RW
    #raise NotImplementedError("TODO: jacobian_RW")


def jacobian_RT(q, F_WT) -> np.ndarray:
    """
    input:  q -- joint values; F_WT -- tool tip relative to the wrist (Frame)
    output: 6x6 body Jacobian of F_RT(q) = F_RW(q) F_WT, rows [alpha_T; epsilon_T]

    Hint: dF_T = F_WT^-1 dF_W F_WT. Work out what that does to alpha and epsilon.
    """
    J_RW = jacobian_RW(q)

    R_WT, p_WT = frame_Rp(F_WT)

    A = np.zeros((6, 6))
    A[:3, :3] = R_WT.T
    A[3:, :3] = -R_WT.T @ skew(p_WT)
    A[3:, 3:] = R_WT.T 

    J_RT = A @ J_RW

    return J_RT
    #raise NotImplementedError("TODO: jacobian_RT")
