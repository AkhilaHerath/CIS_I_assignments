"""
YOUR CODE -- admittance gain functions kappa_S (handout "Cooperative control").

Free-space admittance law:  dp_RT = kappa_A(x) phi_T  (per unit time), with
kappa_A(free space) * phi_max ~= 25 mm/s.

You design one gain curve per structure S as a function of the distance
d = D_S(x_S). It is usually easiest to think in speeds: since ||phi|| <= phi_max,
    kappa_S(d) = v_S(d) / phi_max
bounds the tip speed by v_S(d). Write v_S(d) in speed_limit(); the other
functions follow from it.

Your curves must
* enforce speed <= v_safe whenever d <= d_safe (the graders measure the actual
  tip speed from your log, so leave yourself some margin),
* be followable by the robot: slowing down from speed v to v_safe takes
  distance (v^2 - v_safe^2) / (2 a), and a is limited by the 25 mm/s^2 joint
  acceleration limit -- this may force a top speed inside the tube below 25 mm/s,
* not make the tool stall (if the gain reaches 0 the tool can never move again).

Figure 2 in the handout shows piecewise-linear examples; you may use curves.
Explain and justify your choices in the notebook (this is graded).

Structure fields you may use: s.type ('A'/'B'/'C'/'D'), s.v_safe (inf for the
tube), s.d_safe, s.d_range.
"""

import numpy as np

from src.simulation.constants import PHI_MAX, V_FREE

# TODO: your design parameters go here (and get explained in the notebook)
V_TUBE = 8.0
A_BRAKE = 8.0
SAFE_MARGIN = 0.8

def kappa_free_space(phi_max: float = PHI_MAX) -> float:
    """kappa_A in free space, mm / (s N), so that kappa_A phi_max ~= V_FREE."""

    return V_FREE / phi_max
    #raise NotImplementedError("TODO: kappa_free_space")


def speed_limit(structure, d: float) -> float:
    """
    input:  structure -- a src.simulation.anatomy.Structure; d -- distance D_S of the tip from it (mm)
    output: v_S(d), the maximum tool-tip speed (mm/s) that structure allows at that distance
    """
     #handle the tube case
    if structure.type == "A":
        return V_TUBE

    #extract the structure's safe speed and distances
    v_safe = structure.v_safe
    d_safe = structure.d_safe
    d_range = structure.d_range

    #calculate the target speed with a safety margin
    v_target = SAFE_MARGIN * v_safe

    #if the tip is outside the range of influence, return the tube speed
    if d >= d_range:
        return V_TUBE

    #if the tip is within the safe distance, return the safe speed
    if d <= d_safe:
        return min(V_TUBE, v_target)

    #determine the braking distance needed to slow down to the safe speed
    delta_d = d - d_safe

    #determine the maximum speed that allows braking to the safe speed within the distance
    v_brake = np.sqrt( v_target**2 + 2 * A_BRAKE * delta_d)

    return min(V_TUBE, v_brake)

    #raise NotImplementedError("TODO: speed_limit")


def kappa_structure(structure, d: float, phi_max: float = PHI_MAX) -> float:
    """kappa_S(d) = v_S(d) / phi_max"""

    v = speed_limit(structure, d)

    return v / phi_max
    #raise NotImplementedError("TODO: kappa_structure")


def kappa_combined(structures, distances, phi_max: float = PHI_MAX) -> float:
    """
    input:  structures -- list of Structure; distances -- matching list of D_S values
    output: the single gain the admittance law uses at this tip position
            (hint: which structure should win?)
    """

     #start with the free-space gain
    kappa = kappa_free_space(phi_max)

    #evaluate the gain for each structure and take the minimum
    for structure, d in zip(structures, distances):

        kappa_S = kappa_structure(structure, d, phi_max)
        kappa = min(kappa, kappa_S)

    return kappa
    #raise NotImplementedError("TODO: kappa_combined")
